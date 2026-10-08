"""Train the thermal-only redundancy detector (runs INT8 on DLA 0).

Uses Ultralytics YOLOv8n. NOTE: Ultralytics is AGPL-3.0. For a closed
commercial product either buy their enterprise licence or swap in an
Apache-2.0 detector (D-FINE-N, YOLOX-Nano); the export path is the same.

    python tools/train_thermal_detector.py --data configs/thermal_det.yaml --epochs 150
"""
from __future__ import annotations

import argparse


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="configs/thermal_det.yaml")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args(argv)
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:
        raise SystemExit("pip install ultralytics (AGPL-3.0, see module docstring)") from e
    model = YOLO(a.model)
    # Thermal-specific augmentation: no hue/saturation (single channel),
    # strong scale jitter for aerial altitudes, vertical flips allowed.
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, scale=0.7, flipud=0.3, fliplr=0.5,
                mosaic=1.0, close_mosaic=15, project="runs/thermal_det", name="yolov8n_thermal")
    # Export ONNX for DLA (static shape, opset 17); build with trtexec --int8 --useDLACore=0
    model.export(format="onnx", imgsz=(512, 640), opset=17, simplify=True, dynamic=False)


if __name__ == "__main__":
    main()
