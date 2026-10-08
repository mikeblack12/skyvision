"""Export trained PyTorch checkpoints to ONNX for engine building.

    python deploy/export_models.py --ckpt runs/v1/last.pt --out models/fusion.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from skyvision.models.export import export_onnx, trtexec_command  # noqa: E402
from skyvision.models.fusion_net import FusionNetConfig, MultiSpectralNet  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="models/fusion.onnx")
    p.add_argument("--backbone", default="conv")
    p.add_argument("--rgb-hw", default="288,512")
    p.add_argument("--th-hw", default="256,320")
    a = p.parse_args(argv)
    net = MultiSpectralNet(FusionNetConfig(rgb_backbone=a.backbone))
    sd = torch.load(a.ckpt, map_location="cpu")
    net.load_state_dict(sd, strict=False)
    rgb_hw = tuple(int(x) for x in a.rgb_hw.split(","))
    th_hw = tuple(int(x) for x in a.th_hw.split(","))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    path = export_onnx(net, a.out, rgb_hw, th_hw)
    print(f"wrote {path}")
    print("build on the Jetson with:")
    print(trtexec_command(str(path), "engines/fusion_fp16.engine", "fp16"))


if __name__ == "__main__":
    main()
