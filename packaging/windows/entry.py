"""PyInstaller entry point for the standalone SkyVision executable."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()      # sar sweeps may use worker processes
    from skyvision.cli import main
    sys.exit(main())
