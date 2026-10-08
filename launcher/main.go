// SkyVision launcher: a single executable that carries the whole SkyVision
// application (embedded zip) and runs it with a Python interpreter.
//
// First run:
//  1. extracts the embedded app to a per-version cache folder
//     (Windows: %LOCALAPPDATA%\SkyVision, Linux/macOS: ~/.cache/skyvision);
//  2. finds Python >= 3.10 (SKYVISION_PYTHON, then `py -3.x`, `python`, `python3`);
//  3. if that Python lacks the dependencies, asks once and creates a private
//     virtual environment next to the cache, installing numpy, scipy, pyyaml,
//     matplotlib and pymavlink from PyPI;
//  4. runs `python -m skyvision.cli <your arguments>` and returns its exit code.
//
// Later runs skip straight to step 4.
//
// Launcher options (removed before the arguments reach SkyVision):
//
//	--sv-yes        do not ask before installing dependencies (also SKYVISION_ASSUME_YES=1)
//	--sv-reinstall  delete the cached app and private environment, then set up again
//	--sv-info       print what the launcher would use and exit
//	--sv-python P   use interpreter P (also SKYVISION_PYTHON)
//	--sv-private    always use the private environment, even if a system Python has the deps
package main

import (
	"archive/zip"
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

//go:embed payload.zip
var payload []byte

//go:embed payload.version
var payloadVersion string

var version = "dev" // set with -ldflags "-X main.version=..."

const minMinor = 10 // Python 3.10+

var coreDeps = []string{"numpy", "scipy", "yaml", "matplotlib"}

const probeScript = `import sys, json, importlib.util as u
deps = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else []
print(json.dumps({"v": list(sys.version_info[:2]), "exe": sys.executable,
                  "missing": [d for d in deps if u.find_spec(d) is None]}))`

type options struct {
	yes, reinstall, info, private bool
	python                        string
}

type interp struct {
	argv    []string // command prefix, e.g. ["py", "-3.12"] or ["C:\\...\\python.exe"]
	exe     string   // resolved sys.executable
	major   int
	minor   int
	missing []string
}

func main() {
	stopSignals()
	code := run()
	pauseIfOwnConsole(code)
	os.Exit(code)
}

func run() int {
	opts, args := parseLauncherArgs(os.Args[1:])
	if opts.python == "" {
		opts.python = os.Getenv("SKYVISION_PYTHON")
	}
	if os.Getenv("SKYVISION_ASSUME_YES") == "1" {
		opts.yes = true
	}

	base, err := baseDir()
	if err != nil {
		return fail("cannot determine a cache folder: %v", err)
	}
	ver := strings.TrimSpace(payloadVersion)
	appDir := filepath.Join(base, "app-"+ver)
	venvDir := filepath.Join(base, "env")

	if opts.reinstall {
		fmt.Fprintf(os.Stderr, "skyvision: removing %s and %s\n", appDir, venvDir)
		_ = os.RemoveAll(appDir)
		_ = os.RemoveAll(venvDir)
	}
	if err := ensureExtracted(appDir); err != nil {
		return fail("could not unpack the application to %s: %v", appDir, err)
	}
	pruneOldVersions(base, filepath.Base(appDir))

	needed := append([]string{}, coreDeps...)
	if len(args) > 0 && args[0] == "px4" {
		needed = append(needed, "pymavlink")
	}

	py, err := choosePython(opts, venvDir, appDir, needed)
	if err != nil {
		return fail("%v", err)
	}
	if opts.info {
		fmt.Printf("SkyVision launcher %s\npayload    %s\napp folder %s\nprivate env %s\npython     %s (%d.%d)\n",
			version, ver, appDir, venvDir, py.exe, py.major, py.minor)
		return 0
	}
	return runApp(py, appDir, args)
}

func parseLauncherArgs(in []string) (options, []string) {
	var o options
	var out []string
	for i := 0; i < len(in); i++ {
		switch a := in[i]; {
		case a == "--sv-yes":
			o.yes = true
		case a == "--sv-reinstall":
			o.reinstall = true
		case a == "--sv-info":
			o.info = true
		case a == "--sv-private":
			o.private = true
		case a == "--sv-python" && i+1 < len(in):
			o.python = in[i+1]
			i++
		case strings.HasPrefix(a, "--sv-python="):
			o.python = strings.TrimPrefix(a, "--sv-python=")
		default:
			out = append(out, a)
		}
	}
	return o, out
}

func baseDir() (string, error) {
	if d := os.Getenv("SKYVISION_HOME"); d != "" {
		return d, nil
	}
	if runtime.GOOS == "windows" {
		if d := os.Getenv("LOCALAPPDATA"); d != "" {
			return filepath.Join(d, "SkyVision"), nil
		}
	}
	d, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(d, "skyvision"), nil
}

// ---------------------------------------------------------------- extraction

func ensureExtracted(appDir string) error {
	if _, err := os.Stat(filepath.Join(appDir, ".complete")); err == nil {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(appDir), 0o755); err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.tmp-%d", appDir, os.Getpid())
	_ = os.RemoveAll(tmp)
	if err := unzip(payload, tmp); err != nil {
		_ = os.RemoveAll(tmp)
		return err
	}
	if err := os.WriteFile(filepath.Join(tmp, ".complete"), []byte(time.Now().UTC().Format(time.RFC3339)), 0o644); err != nil {
		return err
	}
	_ = os.RemoveAll(appDir)
	if err := os.Rename(tmp, appDir); err != nil {
		// another launcher instance may have finished first
		if _, statErr := os.Stat(filepath.Join(appDir, ".complete")); statErr == nil {
			_ = os.RemoveAll(tmp)
			return nil
		}
		return err
	}
	return nil
}

// Remove app folders left by older builds (keeps the private environment).
func pruneOldVersions(base, keep string) {
	entries, err := os.ReadDir(base)
	if err != nil {
		return
	}
	for _, e := range entries {
		n := e.Name()
		if e.IsDir() && strings.HasPrefix(n, "app-") && n != keep {
			_ = os.RemoveAll(filepath.Join(base, n))
		}
	}
}

func unzip(data []byte, dest string) error {
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return err
	}
	destAbs, err := filepath.Abs(dest)
	if err != nil {
		return err
	}
	for _, f := range zr.File {
		name := filepath.FromSlash(f.Name)
		target := filepath.Join(destAbs, name)
		// zip-slip guard
		if !strings.HasPrefix(target, destAbs+string(os.PathSeparator)) {
			return fmt.Errorf("unsafe path in payload: %q", f.Name)
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		mode := os.FileMode(0o644)
		if strings.HasSuffix(f.Name, ".sh") {
			mode = 0o755
		}
		w, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
		if err != nil {
			rc.Close()
			return err
		}
		_, err = io.Copy(w, rc)
		rc.Close()
		if cerr := w.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// ------------------------------------------------------------ python discovery

func probe(argv []string, deps []string) (*interp, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	// same environment as the real run (PYTHONPATH etc. honoured), so the
	// probe's verdict matches what the application will see
	full := append(append([]string{}, argv[1:]...), "-c", probeScript, strings.Join(deps, ","))
	cmd := exec.CommandContext(ctx, argv[0], full...)
	hideWindow(cmd)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = io.Discard
	if err := cmd.Run(); err != nil {
		return nil, err
	}
	var r struct {
		V       []int    `json:"v"`
		Exe     string   `json:"exe"`
		Missing []string `json:"missing"`
	}
	// take the last JSON line (some shims print banners)
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if err := json.Unmarshal([]byte(strings.TrimSpace(lines[len(lines)-1])), &r); err != nil {
		return nil, fmt.Errorf("unexpected probe output: %q", out.String())
	}
	if len(r.V) != 2 {
		return nil, errors.New("bad version")
	}
	return &interp{argv: []string{r.Exe}, exe: r.Exe, major: r.V[0], minor: r.V[1], missing: r.Missing}, nil
}

func supported(p *interp) bool { return p.major == 3 && p.minor >= minMinor }

func venvPython(venvDir string) string {
	if runtime.GOOS == "windows" {
		return filepath.Join(venvDir, "Scripts", "python.exe")
	}
	return filepath.Join(venvDir, "bin", "python")
}

func candidates() [][]string {
	var c [][]string
	if runtime.GOOS == "windows" {
		for _, v := range []string{"3.13", "3.12", "3.11", "3.10", "3"} {
			c = append(c, []string{"py", "-" + v})
		}
		c = append(c, []string{"python"}, []string{"python3"})
	} else {
		c = append(c, []string{"python3"}, []string{"python3.13"}, []string{"python3.12"},
			[]string{"python3.11"}, []string{"python3.10"}, []string{"python"})
	}
	return c
}

func choosePython(o options, venvDir, appDir string, needed []string) (*interp, error) {
	// 1. explicit interpreter
	if o.python != "" {
		p, err := probe([]string{o.python}, needed)
		if err != nil || !supported(p) {
			return nil, fmt.Errorf("the interpreter %q is not a working Python 3.%d+", o.python, minMinor)
		}
		if len(p.missing) > 0 {
			return nil, fmt.Errorf("%s is missing %s; install them with:\n  %q -m pip install -r %q",
				p.exe, strings.Join(p.missing, ", "), p.exe, filepath.Join(appDir, "requirements-runtime.txt"))
		}
		return p, nil
	}
	// 2. existing private environment
	reqHash := requirementsHash(appDir)
	if vp := venvPython(venvDir); fileExists(vp) {
		if p, err := probe([]string{vp}, needed); err == nil && supported(p) && len(p.missing) == 0 &&
			readFile(filepath.Join(venvDir, ".skyvision-deps")) == reqHash {
			return p, nil
		}
	}
	// 3. a system Python that already has everything
	var first *interp
	seen := map[string]bool{}
	for _, c := range candidates() {
		if _, err := exec.LookPath(c[0]); err != nil {
			continue
		}
		p, err := probe(c, needed)
		if err != nil || !supported(p) || seen[p.exe] {
			continue
		}
		seen[p.exe] = true
		if first == nil {
			first = p
		}
		if len(p.missing) == 0 && !o.private {
			return p, nil
		}
	}
	if first == nil {
		return nil, errors.New(noPythonHelp())
	}
	// 4. build the private environment from the newest Python found
	return createVenv(o, first, venvDir, appDir, needed, reqHash)
}

func createVenv(o options, base *interp, venvDir, appDir string, needed []string, reqHash string) (*interp, error) {
	req := filepath.Join(appDir, "requirements-runtime.txt")
	fmt.Fprintf(os.Stderr, "\nSkyVision needs a few Python packages (numpy, scipy, pyyaml, matplotlib, pymavlink).\n"+
		"They will be downloaded from PyPI into a private environment:\n  %s\n"+
		"using %s (Python %d.%d). This happens once and needs internet access.\n",
		venvDir, base.exe, base.major, base.minor)
	if !o.yes && !confirm("Continue? [Y/n] ") {
		return nil, errors.New("setup cancelled; nothing was installed")
	}
	_ = os.RemoveAll(venvDir)
	if err := stream(base.exe, "-m", "venv", venvDir); err != nil {
		return nil, fmt.Errorf("could not create the environment (%v). On Debian/Ubuntu install python3-venv", err)
	}
	vp := venvPython(venvDir)
	_ = stream(vp, "-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "pip")
	if err := stream(vp, "-m", "pip", "install", "--disable-pip-version-check", "-r", req); err != nil {
		return nil, fmt.Errorf("installing dependencies failed (%v).\n"+
			"Check the internet connection / proxy, then run again with --sv-reinstall", err)
	}
	p, err := probe([]string{vp}, needed)
	if err != nil {
		return nil, fmt.Errorf("the private environment does not start: %v", err)
	}
	if len(p.missing) > 0 {
		return nil, fmt.Errorf("the private environment is still missing: %s", strings.Join(p.missing, ", "))
	}
	_ = os.WriteFile(filepath.Join(venvDir, ".skyvision-deps"), []byte(reqHash), 0o644)
	fmt.Fprintln(os.Stderr, "skyvision: setup complete")
	return p, nil
}

func requirementsHash(appDir string) string {
	b, err := os.ReadFile(filepath.Join(appDir, "requirements-runtime.txt"))
	if err != nil {
		return ""
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:8])
}

func noPythonHelp() string {
	if runtime.GOOS == "windows" {
		return "no Python 3.10 or newer was found.\n" +
			"Install it, then run skyvision again:\n" +
			"  winget install Python.Python.3.12\n" +
			"or download it from https://www.python.org/downloads/ (tick \"Add python.exe to PATH\").\n" +
			"A fully standalone build that needs no Python can be made with packaging\\windows\\build_standalone.bat"
	}
	return "no Python 3.10 or newer was found. Install python3 (and python3-venv), then run again."
}

// --------------------------------------------------------------------- run

func runApp(p *interp, appDir string, args []string) int {
	full := append(append([]string{}, p.argv[1:]...), "-m", "skyvision.cli")
	full = append(full, args...)
	cmd := exec.Command(p.argv[0], full...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	env := os.Environ()
	pp := appDir
	if old := os.Getenv("PYTHONPATH"); old != "" {
		pp = appDir + string(os.PathListSeparator) + old
	}
	env = setEnv(env, "PYTHONPATH", pp)
	env = setEnv(env, "PYTHONIOENCODING", "utf-8")
	env = setEnv(env, "SKYVISION_LAUNCHER", version)
	cmd.Env = env
	if err := cmd.Run(); err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return ee.ExitCode()
		}
		return fail("could not start Python: %v", err)
	}
	return 0
}

// ------------------------------------------------------------------ helpers

func setEnv(env []string, k, v string) []string {
	prefix := k + "="
	out := env[:0:0]
	for _, e := range env {
		if !(strings.HasPrefix(e, prefix) || (runtime.GOOS == "windows" && strings.HasPrefix(strings.ToUpper(e), strings.ToUpper(prefix)))) {
			out = append(out, e)
		}
	}
	return append(out, prefix+v)
}

func stream(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
	return cmd.Run()
}

func confirm(prompt string) bool {
	if !isTerminal(os.Stdin) {
		fmt.Fprintln(os.Stderr, "(no interactive console: pass --sv-yes or set SKYVISION_ASSUME_YES=1 to allow the install)")
		return false
	}
	fmt.Fprint(os.Stderr, prompt)
	line, err := bufio.NewReader(os.Stdin).ReadString('\n')
	if err != nil { // end of input (e.g. stdin from NUL or /dev/null) is never consent
		fmt.Fprintln(os.Stderr, "\n(no answer: pass --sv-yes or set SKYVISION_ASSUME_YES=1 to allow the install)")
		return false
	}
	line = strings.ToLower(strings.TrimSpace(line))
	return line == "" || line == "y" || line == "yes"
}

func isTerminal(f *os.File) bool {
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}

func fileExists(p string) bool { _, err := os.Stat(p); return err == nil }

func readFile(p string) string { b, _ := os.ReadFile(p); return strings.TrimSpace(string(b)) }

func fail(format string, a ...any) int {
	fmt.Fprintf(os.Stderr, "skyvision: "+format+"\n", a...)
	return 3
}

// The child Python handles Ctrl-C itself; the launcher just waits for it.
func stopSignals() {
	c := make(chan os.Signal, 1)
	signal.Notify(c, os.Interrupt)
	go func() {
		for range c {
		}
	}()
}
