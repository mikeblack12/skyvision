//go:build !windows

package main

import "os/exec"

func pauseIfOwnConsole(code int) {}

func hideWindow(cmd *exec.Cmd) {}
