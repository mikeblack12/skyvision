//go:build windows

package main

import (
	"fmt"
	"os"
	"os/exec"
	"syscall"
	"unsafe"
)

var (
	kernel32                  = syscall.NewLazyDLL("kernel32.dll")
	procGetConsoleProcessList = kernel32.NewProc("GetConsoleProcessList")
)

// When the exe is double-clicked in Explorer it owns a fresh console window
// that would close the moment we exit; keep it open so the output can be read.
func pauseIfOwnConsole(code int) {
	var pids [4]uint32
	n, _, _ := procGetConsoleProcessList.Call(uintptr(unsafe.Pointer(&pids[0])), uintptr(len(pids)))
	if n == 1 {
		if code != 0 {
			fmt.Fprintf(os.Stderr, "\n(exit code %d)", code)
		}
		fmt.Fprint(os.Stderr, "\nPress Enter to close this window...")
		var b [1]byte
		_, _ = os.Stdin.Read(b[:])
	}
}

// Probing interpreters should not flash extra console windows.
func hideWindow(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
}
