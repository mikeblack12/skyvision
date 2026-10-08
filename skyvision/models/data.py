"""Datasets for multi-spectral training.

Sample format on disk (one .npz per synchronised frame, produced by
tools/make_pairs.py from flight logs):
    rgb:      uint8  (H,W,3)
    thermal:  uint16 (Ht,Wt)   raw 14-bit radiometric counts
    depth:    float32 (H,W)    metric depth target (stereo / LiDAR), NaN = none
    seg:      uint8  (H,W)     12-class labels, 255 = ignore (optional)
    boxes:    float32 (M,4)    xyxy in RGB pixels (optional)
    labels:   int64  (M,)      ObjectClass ids (optional)
    quality:  float32 (2,6)    QualityFeatures vectors [rgb, thermal]
    domain:   str              e.g. "forest_night" (for stratified replay)
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..perception.thermal import ThermalNormalizer

RGB_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
RGB_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class Degrader:
    """Synthetic sensor degradations used during training so the gate and
    heads learn every failure mode (fog, darkness, droplets, overexposure,
    thermal crossover, FFC freeze)."""

    def __init__(self, p: float = 0.5, seed: int | None = None):
        self.p = p
        self.rng = random.Random(seed)

    def rgb(self, x: torch.Tensor) -> torch.Tensor:
        if self.rng.random() > self.p:
            return x
        kind = self.rng.choice(["fog", "dark", "overexpose", "droplets", "blur"])
        if kind == "fog":
            a = self.rng.uniform(0.3, 0.8)
            return x * (1 - a) + a * 0.8
        if kind == "dark":
            return (x * self.rng.uniform(0.02, 0.15) + torch.randn_like(x) * 0.02).clamp(0, 1)
        if kind == "overexpose":
            return (x * self.rng.uniform(2.0, 4.0)).clamp(0, 1)
        if kind == "droplets":
            y = x.clone()
            H, W = x.shape[-2:]
            for _ in range(self.rng.randint(5, 30)):
                r = self.rng.randint(3, 12)
                cy, cx = self.rng.randrange(H), self.rng.randrange(W)
                y[:, max(0, cy - r):cy + r, max(0, cx - r):cx + r] = \
                    F.avg_pool2d(y[:, max(0, cy - r):cy + r, max(0, cx - r):cx + r][None], 3, 1, 1)[0]
            return y
        k = self.rng.choice([5, 9, 13])
        kernel = torch.zeros(1, 1, 1, k)
        kernel[..., :] = 1.0 / k
        return F.conv2d(x[:, None], kernel, padding=(0, k // 2))[:, 0]

    def thermal(self, x: torch.Tensor) -> torch.Tensor:
        if self.rng.random() > self.p:
            return x
        kind = self.rng.choice(["crossover", "rain", "noise"])
        if kind == "crossover":       # objects near ambient: contrast collapses
            m = x.mean()
            return m + (x - m) * self.rng.uniform(0.05, 0.3)
        if kind == "rain":
            return (x * 0.3 + x.mean() * 0.7 + torch.randn_like(x) * 0.01).clamp(0, 1)
        return (x + torch.randn_like(x) * self.rng.uniform(0.01, 0.04)).clamp(0, 1)


class PairedMultiSpectralDataset(Dataset):
    def __init__(self, root: str | Path, rgb_hw=(288, 512), th_hw=(256, 320), train: bool = True,
                 degrade_p: float = 0.5):
        self.files = sorted(Path(root).rglob("*.npz"))
        self.rgb_hw, self.th_hw = rgb_hw, th_hw
        self.train = train
        self.norm = ThermalNormalizer()
        self.degrader = Degrader(degrade_p) if train else None

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> dict:
        d = np.load(self.files[i], allow_pickle=True)
        rgb = torch.from_numpy(d["rgb"]).permute(2, 0, 1).float() / 255.0
        H0, W0 = rgb.shape[-2:]
        rgb = F.interpolate(rgb[None], size=self.rgb_hw, mode="bilinear", align_corners=False)[0]
        th = torch.from_numpy(self.norm(d["thermal"]))[None]
        th = F.interpolate(th[None], size=self.th_hw, mode="bilinear", align_corners=False)[0]
        if self.degrader:
            rgb = self.degrader.rgb(rgb)
            th = self.degrader.thermal(th)
        rgb = (rgb - RGB_MEAN) / RGB_STD
        sy, sx = self.rgb_hw[0] / H0, self.rgb_hw[1] / W0
        depth = torch.from_numpy(d["depth"].astype(np.float32))[None, None]
        depth = F.interpolate(depth, size=self.rgb_hw, mode="nearest")[0]
        sample = {"rgb": rgb, "thermal": th, "depth": depth,
                  "quality": torch.from_numpy(d["quality"].astype(np.float32)),
                  "domain": str(d["domain"]) if "domain" in d else "unknown"}
        if "seg" in d:
            seg = torch.from_numpy(d["seg"].astype(np.int64))[None, None].float()
            sample["seg"] = F.interpolate(seg, size=self.rgb_hw, mode="nearest")[0, 0].long()
        boxes = torch.from_numpy(d["boxes"].astype(np.float32)) if "boxes" in d else torch.zeros(0, 4)
        if boxes.numel():
            boxes = boxes * torch.tensor([sx, sy, sx, sy])
        sample["boxes"] = boxes
        sample["labels"] = torch.from_numpy(d["labels"].astype(np.int64)) if "labels" in d else torch.zeros(0, dtype=torch.long)
        return sample


def collate(batch: list[dict]) -> dict:
    out = {k: torch.stack([b[k] for b in batch]) for k in ("rgb", "thermal", "depth", "quality")}
    if all("seg" in b for b in batch):
        out["seg"] = torch.stack([b["seg"] for b in batch])
    out["targets"] = [{"boxes": b["boxes"], "labels": b["labels"]} for b in batch]
    out["domain"] = [b["domain"] for b in batch]
    return out
