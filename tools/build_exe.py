"""Build skyvision.exe (Windows x64 / ARM64) and a Linux twin from this repo.

    python tools/build_exe.py                 # -> dist/skyvision.exe, dist/skyvision-windows-arm64.exe,
                                              #    dist/skyvision-linux-amd64, dist/SHA256SUMS.txt
Needs Go 1.22+ (cross-compiles; no Windows machine required).

The executables embed the application (Python sources, tests, configs) as a
deterministic zip; see launcher/main.go for what happens on first run.
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "launcher"
DIST = ROOT / "dist"

INCLUDE = [
    ("skyvision", ("*.py",)),
    ("sim", ("*.py", "*.sh", "*.txt")),
    ("tests", ("*.py",)),
    ("configs", ("*.yaml",)),
    ("tools", ("*.py",)),
]
TOP_FILES = ["requirements-runtime.txt", "README.md", "pyproject.toml"]
TARGETS = [
    ("windows", "amd64", "skyvision.exe"),
    ("windows", "arm64", "skyvision-windows-arm64.exe"),
    ("linux", "amd64", "skyvision-linux-amd64"),
]
FIXED_TIME = (2026, 1, 1, 0, 0, 0)


def collect() -> list[Path]:
    files: list[Path] = []
    for folder, patterns in INCLUDE:
        for pat in patterns:
            files += [p for p in (ROOT / folder).rglob(pat) if "__pycache__" not in p.parts]
    files += [ROOT / f for f in TOP_FILES if (ROOT / f).exists()]
    return sorted(set(files))


def build_payload() -> tuple[bytes, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in collect():
            info = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, p.read_bytes())
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()[:12]


def version() -> str:
    sys.path.insert(0, str(ROOT))
    from skyvision import __version__
    return __version__


def main() -> int:
    if shutil.which("go") is None:
        print("Go 1.22+ is required: https://go.dev/dl/", file=sys.stderr)
        return 1
    data, digest = build_payload()
    (LAUNCHER / "payload.zip").write_bytes(data)
    (LAUNCHER / "payload.version").write_text(digest + "\n")
    print(f"payload: {len(data) / 1024:.0f} KiB, {len(zipfile.ZipFile(io.BytesIO(data)).namelist())} files, id {digest}")
    DIST.mkdir(exist_ok=True)
    ver = version()
    sums = []
    for goos, arch, name in TARGETS:
        env = dict(os.environ, GOOS=goos, GOARCH=arch, CGO_ENABLED="0")
        out = DIST / name
        cmd = ["go", "build", "-trimpath", "-ldflags", f"-s -w -X main.version={ver}+{digest}", "-o", str(out), "."]
        subprocess.run(cmd, cwd=LAUNCHER, env=env, check=True)
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        sums.append(f"{h}  {name}")
        print(f"built {out.relative_to(ROOT)}  ({out.stat().st_size / 1e6:.1f} MB)")
    (DIST / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
