"""Minimal TensorRT 10 engine runner for Jetson (zero-copy via PyTorch CUDA
tensors). Only importable on a machine with TensorRT and CUDA PyTorch.

Usage:
    eng = TrtEngine("fusion_fp16.engine")
    outputs = eng({"rgb": rgb, "thermal": th, "quality": q,
                   "rgb_valid": rv, "th_valid": tv})
"""
from __future__ import annotations

import torch

try:
    import tensorrt as trt  # type: ignore
except Exception as exc:  # pragma: no cover - Jetson only
    raise ImportError("tensorrt is required for TrtEngine (install via JetPack)") from exc

_DTYPES = {
    trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
    trt.int8: torch.int8, trt.bool: torch.bool,
}


class TrtEngine:
    def __init__(self, engine_path: str, device: int = 0, use_cuda_graph: bool = True):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.device = torch.device("cuda", device)
        self.stream = torch.cuda.Stream(self.device)
        self.inputs, self.outputs = [], []
        self.buffers: dict[str, torch.Tensor] = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = _DTYPES[self.engine.get_tensor_dtype(name)]
            buf = torch.empty(shape, dtype=dtype, device=self.device)
            self.buffers[name] = buf
            self.ctx.set_tensor_address(name, buf.data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs.append(name)
        self.graph = None
        self.use_cuda_graph = use_cuda_graph

    def __call__(self, feeds: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        with torch.cuda.stream(self.stream):
            for name in self.inputs:
                self.buffers[name].copy_(feeds[name], non_blocking=True)
            if self.use_cuda_graph and self.graph is None:
                # warm-up then capture: removes per-launch CPU overhead
                self.ctx.execute_async_v3(self.stream.cuda_stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.ctx.execute_async_v3(self.stream.cuda_stream)
            if self.graph is not None:
                self.graph.replay()
            else:
                self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return {n: self.buffers[n] for n in self.outputs}
