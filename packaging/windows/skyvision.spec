# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec: fully standalone SkyVision executable (no Python needed on the target).
# Build on Windows with packaging\windows\build_standalone.bat (or the GitHub workflow).
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# PyTorch / TensorRT / ROS parts are for training and the aircraft computer, not this tool.
SKIP = ("skyvision.models", "skyvision.runtime.trt_engine")
hidden = [m for m in collect_submodules("skyvision") if not m.startswith(SKIP)]
hidden += collect_submodules("sim") + collect_submodules("tests")
hidden += [
    "scipy.ndimage", "scipy.optimize", "scipy.stats", "scipy.sparse.csgraph", "scipy.spatial",
    "matplotlib.backends.backend_agg", "matplotlib.path", "yaml",
    "pymavlink.mavutil", "pymavlink.dialects.v20.common", "pymavlink.dialects.v20.ardupilotmega",
    "pymavlink.dialects.v10.ardupilotmega", "unittest", "multiprocessing", "csv", "hmac",
]

# Sources as data too: `selftest` discovers tests on disk, and sim/tests import by path.
datas = []
for folder in ("sim", "tests", "tools", "configs"):
    for p in (ROOT / folder).rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".yaml", ".sh", ".txt"):
            datas.append((str(p), str(p.parent.relative_to(ROOT))))
datas.append((str(ROOT / "requirements-runtime.txt"), "."))

a = Analysis(
    [str(ROOT / "packaging" / "windows" / "entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    excludes=["torch", "torchvision", "tensorrt", "rclpy", "tkinter", "IPython", "jupyter", "PyQt5", "PySide6"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="skyvision-standalone",
    console=True,
    upx=False,
    icon=None,
    version=None,
)
