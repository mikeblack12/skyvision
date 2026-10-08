"""Export to ONNX and build TensorRT engines on the target Jetson.

Engines are always built on the device, for the exact JetPack/TensorRT
version in production; they are never copied across versions.
"""
from __future__ import annotations

import shlex
from pathlib import Path

import torch
import torch.nn as nn

from .fusion_net import MultiSpectralNet, QUALITY_DIM


class ExportWrapper(nn.Module):
    """Flatten the dict output into a fixed tuple for ONNX/TensorRT."""

    def __init__(self, net: MultiSpectralNet):
        super().__init__()
        self.net = net

    def forward(self, rgb, thermal, quality, rgb_valid, th_valid):
        out = self.net(rgb, thermal, quality, rgb_valid > 0.5, th_valid > 0.5)
        flat = [out["inv_depth"], out["depth_logvar"], out["seg"]]
        for o in out["det"]:
            flat += [o["cls"], o["box"], o["ctr"]]
        flat += [out["gates"][16]]
        return tuple(flat)


OUTPUT_NAMES = ["inv_depth", "depth_logvar", "seg",
                "cls_s8", "box_s8", "ctr_s8", "cls_s16", "box_s16", "ctr_s16",
                "cls_s32", "box_s32", "ctr_s32", "gate_s16"]


def export_onnx(net: MultiSpectralNet, path: str | Path, rgb_hw=(288, 512), th_hw=(256, 320),
                opset: int = 17) -> Path:
    net = net.eval()
    net.merge_lora()
    wrapper = ExportWrapper(net)
    dummy = (torch.zeros(1, 3, *rgb_hw), torch.zeros(1, 1, *th_hw),
             torch.zeros(1, 2, QUALITY_DIM), torch.ones(1), torch.ones(1))
    path = Path(path)
    torch.onnx.export(wrapper, dummy, str(path), opset_version=opset,
                      input_names=["rgb", "thermal", "quality", "rgb_valid", "th_valid"],
                      output_names=OUTPUT_NAMES, do_constant_folding=True)
    return path


def trtexec_command(onnx_path: str, engine_path: str, precision: str = "fp16",
                    dla_core: int | None = None, calib_cache: str | None = None,
                    workspace_mb: int = 2048) -> str:
    """Command line for building an engine on the Jetson.

    precision: "fp16" | "int8" | "best". For the ViT fusion net keep fp16
    (attention softmax / LayerNorm are sensitive); INT8 is for the thermal
    CNN detector on DLA. A DLA build allows GPU fallback but you should check
    the layer report to confirm everything landed on DLA.
    """
    args = ["/usr/src/tensorrt/bin/trtexec", f"--onnx={onnx_path}", f"--saveEngine={engine_path}",
            f"--memPoolSize=workspace:{workspace_mb}M", "--useCudaGraph",
            "--profilingVerbosity=detailed", "--dumpLayerInfo"]
    if precision == "fp16":
        args.append("--fp16")
    elif precision == "int8":
        args += ["--int8", "--fp16"]
        if calib_cache:
            args.append(f"--calib={calib_cache}")
    elif precision == "best":
        args.append("--best")
    if dla_core is not None:
        args += [f"--useDLACore={dla_core}", "--allowGPUFallback"]
    return " ".join(shlex.quote(a) for a in args)
