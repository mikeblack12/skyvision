"""SkyVision command line: one entry point for the packaged executable.

    skyvision selftest [--full]          built-in test suite (--full adds the end-to-end SIL tests)
    skyvision sil [options]              forest obstacle-avoidance mission in the built-in simulator
    skyvision sar [options]              search-and-rescue scenario suite (plots + summary.json)
    skyvision px4 [options]              fly against a PX4 SITL / vehicle over MAVLink (udp 14540)
    skyvision export-world FILE [opts]   write the virtual forest as a Gazebo world
    skyvision survey FILE.las [opts]     turn a survey LiDAR map (LAS/LAZ) into a route memory
    skyvision info                       versions and install paths

Run `skyvision <command> --help` for the options of each command.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from . import __version__

COMMANDS = ("selftest", "sil", "sar", "px4", "export-world", "survey", "info")


def app_root() -> Path:
    """Folder holding skyvision/, sim/, tests/, configs/ (source tree, the
    launcher's extraction folder, or PyInstaller's bundle folder)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[1]


def _ensure_path() -> None:
    root = str(app_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def cmd_selftest(argv: list[str]) -> int:
    import argparse
    import unittest
    ap = argparse.ArgumentParser(prog="skyvision selftest",
                                 description="Run the built-in test suite.")
    ap.add_argument("--full", action="store_true", help="include the end-to-end SIL missions (~1-2 min)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    root = app_root()
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        print(f"tests not found in {root}", file=sys.stderr)
        return 2
    loader = unittest.TestLoader()
    suite = loader.discover(str(tests_dir), pattern="test_*.py", top_level_dir=str(root))
    if not a.full:
        def strip(s):
            out = unittest.TestSuite()
            for t in s:
                if isinstance(t, unittest.TestSuite):
                    out.addTests(strip(t))
                elif "test_integration" not in t.id():
                    out.addTest(t)
            return out
        suite = strip(suite)
    res = unittest.TextTestRunner(verbosity=1 if a.quiet else 2).run(suite)
    return 0 if res.wasSuccessful() else 1


def cmd_sil(argv: list[str]) -> int:
    from sim import run_sil
    run_sil.main(argv)
    return 0


def cmd_sar(argv: list[str]) -> int:
    from sim import sar_scenarios
    sar_scenarios.main(argv)
    return 0


def cmd_px4(argv: list[str]) -> int:
    # PX4 speaks MAVLink 2; the common dialect has every message used here
    os.environ.setdefault("MAVLINK20", "1")
    os.environ.setdefault("MAVLINK_DIALECT", "common")
    try:
        import pymavlink  # noqa: F401
    except ImportError:
        print("The px4 command needs pymavlink:  python -m pip install pymavlink", file=sys.stderr)
        return 2
    from sim import px4_sitl_mission
    px4_sitl_mission.main(argv)
    return 0


def cmd_export_world(argv: list[str]) -> int:
    from sim import px4_sitl_mission
    if not argv or argv[0].startswith("-"):
        print("usage: skyvision export-world FILE.sdf [--trees N] [--seed S] [--goal-x X]", file=sys.stderr)
        return 2
    px4_sitl_mission.main(["--export-sdf", argv[0], *argv[1:]])
    return 0


def cmd_survey(argv: list[str]) -> int:
    import argparse
    import numpy as np
    ap = argparse.ArgumentParser(prog="skyvision survey",
                                 description="Import a classified survey point cloud (e.g. Phoenix LiDAR "
                                             "LAS/LAZ export) as a route memory for the first flight.")
    ap.add_argument("las")
    ap.add_argument("--home", nargs=3, type=float, required=True, metavar=("E", "N", "H"),
                    help="the drone's local-frame origin (home / EKF origin) in the survey's coordinates")
    ap.add_argument("--yaw", type=float, default=0.0, help="deg, survey grid north -> local frame (grid convergence)")
    ap.add_argument("--start", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="local ENU, m")
    ap.add_argument("--goal", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="local ENU, m")
    ap.add_argument("--config", help="SkyVision config YAML (map size/resolution must match the flight)")
    ap.add_argument("--resolution", type=float, help="map voxel size, m (must equal the flight map's; default: config)")
    ap.add_argument("--out", default="survey_route.npz")
    a = ap.parse_args(argv)
    from .core.config import load_config
    from .mapping.survey_import import memory_from_survey, read_las, survey_snapshot, to_local
    from .mapping.voxel_map import VoxelMap
    cfg = load_config(a.config)
    if a.resolution:
        cfg.map.resolution = a.resolution
    # a grid that covers start and goal with margin, voxel-aligned with the flight map
    # (whose corners sit on multiples of the resolution) so the memory lines up in flight
    res = cfg.map.resolution
    lo = np.minimum(a.start[:2], a.goal[:2]) - 25.0
    hi = np.maximum(a.start[:2], a.goal[:2]) + 25.0
    size = float(np.ceil(max(hi - lo) / res) * res)
    cfg.map.size_xy = size
    origin = np.r_[np.floor(lo / res) * res, 0.0]
    vm = VoxelMap(cfg.map, origin=origin)
    xyz, cls = read_las(a.las)
    local = to_local(xyz, a.home, a.yaw)
    snap, hz = survey_snapshot(local, cls, vm)
    mem = memory_from_survey(snap, a.start, a.goal, vm, hz, anchor={"source": "survey", "las": str(a.las),
                                                                     "home": a.home, "yaw_deg": a.yaw})
    out = mem.save(a.out)
    np.save(str(out) + ".hazards.npy", hz)
    print(f"{len(xyz)} points, {len(hz)} wire/tower hazard points; route {len(mem.path)} waypoints -> {out}")
    return 0


def cmd_info(argv: list[str]) -> int:
    import platform
    print(f"SkyVision {__version__}")
    print(f"Python    {platform.python_version()} ({sys.executable})")
    print(f"Platform  {platform.platform()}")
    print(f"App root  {app_root()}")
    for mod in ("numpy", "scipy", "yaml", "matplotlib", "pymavlink", "torch"):
        try:
            m = __import__(mod)
            print(f"  {mod:<11} {getattr(m, '__version__', 'installed')}")
        except Exception:
            print(f"  {mod:<11} not installed" + ("  (needed for: px4)" if mod == "pymavlink" else
                                                  "  (optional: training/export only)" if mod == "torch" else ""))
    return 0


DISPATCH = {"selftest": cmd_selftest, "sil": cmd_sil, "sar": cmd_sar, "px4": cmd_px4,
            "export-world": cmd_export_world, "survey": cmd_survey, "info": cmd_info}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("MPLBACKEND", "Agg")      # plots are written to files
    _ensure_path()
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if argv[0] in ("-V", "--version", "version"):
        print(__version__)
        return 0
    cmd = argv.pop(0)
    if cmd not in DISPATCH:
        print(f"unknown command '{cmd}'. Commands: {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    sys.argv[0] = f"skyvision {cmd}"       # argparse usage lines show the real command
    try:
        return int(DISPATCH[cmd](argv) or 0)
    except SystemExit as e:          # argparse --help / errors inside sub-commands
        return int(e.code) if isinstance(e.code, int) else (0 if e.code is None else 1)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:          # output piped into e.g. `head`
        try:
            sys.stdout = open(os.devnull, "w")
        except OSError:
            pass
        return 0


if __name__ == "__main__":
    sys.exit(main())
