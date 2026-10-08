"""Building blocks: conv units, attention with plain Linear projections
(LoRA- and ONNX-friendly), positional encodings, LoRA adapters."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, groups: int = 1):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        )


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(ConvBNAct(c, c, 3), ConvBNAct(c, c, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class LoRALinear(nn.Module):
    """y = W x + (alpha/r) * B A x, with W frozen when adapters are enabled.

    Continual-learning updates train only A and B so the base model is not
    overwritten (see learning/continual.py). merge() folds the adapter into W
    before export so TensorRT sees a plain Linear.
    """

    def __init__(self, cin: int, cout: int, bias: bool = True, r: int = 0, alpha: float = 8.0):
        super().__init__()
        self.base = nn.Linear(cin, cout, bias=bias)
        self.r = r
        if r > 0:
            self.A = nn.Parameter(torch.zeros(r, cin))
            self.B = nn.Parameter(torch.zeros(cout, r))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.r > 0:
            y = y + (x @ self.A.t() @ self.B.t()) * self.scale
        return y

    def enable_lora(self, r: int = 8, alpha: float = 8.0) -> None:
        if self.r > 0:
            return
        dev = self.base.weight.device
        self.r = r
        self.A = nn.Parameter(torch.zeros(r, self.base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(self.base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    @torch.no_grad()
    def merge(self) -> None:
        if self.r > 0:
            self.base.weight += (self.B @ self.A) * self.scale
            del self.A, self.B
            self.r = 0


class Attention(nn.Module):
    """Multi-head attention with separate q/k/v Linear layers.

    Optional spatial reduction (`sr`) downsamples keys/values with a strided
    conv (SegFormer-style efficient attention) to bound cost at high
    resolution while keeping full-resolution queries.
    """

    def __init__(self, dim: int, heads: int = 4, sr: int = 1, lora_r: int = 0):
        super().__init__()
        assert dim % heads == 0
        self.h, self.d = heads, dim // heads
        self.q = LoRALinear(dim, dim, r=lora_r)
        self.k = LoRALinear(dim, dim, r=lora_r)
        self.v = LoRALinear(dim, dim, r=lora_r)
        self.o = nn.Linear(dim, dim)
        self.sr = sr
        if sr > 1:
            self.reduce = nn.Conv2d(dim, dim, sr, sr)
            self.norm_kv = nn.LayerNorm(dim)

    def forward(self, q_tokens: torch.Tensor, kv_map: torch.Tensor,
                q_pos: torch.Tensor, kv_pos_fn) -> torch.Tensor:
        """q_tokens (B,Nq,C); kv_map (B,C,H,W); q_pos (Nq,C);
        kv_pos_fn(h,w)->(h*w,C) positional encoding for the reduced kv grid."""
        B, Nq, C = q_tokens.shape
        if self.sr > 1:
            kv_map = self.reduce(kv_map)
        h, w = kv_map.shape[-2:]
        kv = kv_map.flatten(2).transpose(1, 2)
        if self.sr > 1:
            kv = self.norm_kv(kv)
        kv_pos = kv_pos_fn(h, w)
        q = self.q(q_tokens + q_pos).view(B, Nq, self.h, self.d).transpose(1, 2)
        k = self.k(kv + kv_pos).view(B, h * w, self.h, self.d).transpose(1, 2)
        v = self.v(kv).view(B, h * w, self.h, self.d).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * (self.d ** -0.5)
        out = attn.softmax(-1) @ v
        return self.o(out.transpose(1, 2).reshape(B, Nq, C))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 2.0, lora_r: int = 0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, lora_r=lora_r)
        self.n2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x_map: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x_map.shape
        tok = x_map.flatten(2).transpose(1, 2)
        pos = sine_pos_2d(grid_coords(H, W, x_map.device), C).to(x_map.dtype)
        n = self.n1(tok)
        tok = tok + self.attn(n, n.transpose(1, 2).reshape(B, C, H, W), pos,
                              lambda h, w: pos)
        tok = tok + self.mlp(self.n2(tok))
        return tok.transpose(1, 2).reshape(B, C, H, W)


def grid_coords(h: int, w: int, device=None) -> torch.Tensor:
    """(h*w, 2) normalised pixel-centre coordinates in [0,1], (x, y) order."""
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)


def sine_pos_2d(coords: torch.Tensor, dim: int, temperature: float = 10000.0) -> torch.Tensor:
    """Sine/cosine encoding of (N,2) coordinates in [0,1] -> (N,dim)."""
    assert dim % 4 == 0, "dim must be divisible by 4"
    q = dim // 4
    omega = 1.0 / temperature ** (torch.arange(q, device=coords.device, dtype=torch.float32) / q)
    x = coords[:, :1] * 2 * math.pi * omega[None]
    y = coords[:, 1:2] * 2 * math.pi * omega[None]
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1)


def apply_affine(coords: torch.Tensor, A: torch.Tensor | None) -> torch.Tensor:
    """Map (N,2) normalised coords with a 2x3 affine (thermal -> RGB frame).
    Derived from calibration (homography at infinity, linearised) so that
    positional encodings of both modalities refer to the same viewing rays."""
    if A is None:
        return coords
    return coords @ A[:, :2].t() + A[:, 2]


def upsample_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
