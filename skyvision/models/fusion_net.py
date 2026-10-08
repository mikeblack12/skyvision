"""Multi-spectral (RGB + thermal [+ NIR]) perception network.

Feature-level fusion with gated cross-modal attention:

    RGB  --> RGB encoder  --> {s4, s8, s16, s32} --+
                                                   +--> CrossModalFusion (per scale)
    TIR  --> thermal enc. --> {s4, s8, s16, s32} --+      (RGB-grid queries attend to
                                                          thermal tokens; per-region gate
                                                          picks modality weights)
                                     fused {s4..s32}
                                       |-- depth head (DPT-style, inverse relative depth + log-variance)
                                       |-- segmentation head (SegFormer-style MLP + thin-structure branch)
                                       '-- detection head (anchor-free, FCOS-style, s8/s16/s32)

Missing modalities are handled by learned "missing" tokens plus a hard mask on
the gate, and the network is trained with modality dropout so every failure
combination has been seen.

Backbone choice: `ConvBackbone` (default, no downloads, TensorRT/DLA
friendly) or `DinoV2Backbone` (RGB only; loads DINOv2-S/14 weights via
torch.hub, e.g. initialised from Depth Anything V2-S, for best quality).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (Attention, ConvBNAct, ResBlock, TransformerBlock, apply_affine,
                     grid_coords, sine_pos_2d, upsample_to)

NUM_SEG_CLASSES = 12        # see core.types.SemanticClass
NUM_DET_CLASSES = 7         # see core.types.ObjectClass
WIRE_CLASS = 8
QUALITY_DIM = 6             # see perception.quality.QualityFeatures.as_vector
STRIDES = (4, 8, 16, 32)


@dataclass
class FusionNetConfig:
    dim: int = 128
    heads: int = 4
    rgb_backbone: str = "conv"              # "conv" | "dinov2"
    thermal_transformer_blocks: int = 4
    sr_ratios: dict = field(default_factory=lambda: {4: 8, 8: 4, 16: 2, 32: 1})
    fuse_strides: tuple = (8, 16, 32)       # s4 fused by gated conv only (cost)
    p_drop_rgb: float = 0.2
    p_drop_thermal: float = 0.3
    lora_r: int = 0


# ----------------------------------------------------------------- encoders
class ConvBackbone(nn.Module):
    """Lightweight residual CNN returning features at strides 4..32."""

    def __init__(self, in_ch: int, dim: int, widths=(32, 64, 96, 128, 192)):
        super().__init__()
        w = widths
        self.stem = nn.Sequential(ConvBNAct(in_ch, w[0], 3, 2), ConvBNAct(w[0], w[1], 3, 2),
                                  ResBlock(w[1]))                                  # s4
        self.s8 = nn.Sequential(ConvBNAct(w[1], w[2], 3, 2), ResBlock(w[2]), ResBlock(w[2]))
        self.s16 = nn.Sequential(ConvBNAct(w[2], w[3], 3, 2), ResBlock(w[3]), ResBlock(w[3]))
        self.s32 = nn.Sequential(ConvBNAct(w[3], w[4], 3, 2), ResBlock(w[4]))
        self.proj = nn.ModuleDict({
            "4": nn.Conv2d(w[1], dim, 1), "8": nn.Conv2d(w[2], dim, 1),
            "16": nn.Conv2d(w[3], dim, 1), "32": nn.Conv2d(w[4], dim, 1)})

    def forward(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        f4 = self.stem(x)
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        f32 = self.s32(f16)
        return {4: self.proj["4"](f4), 8: self.proj["8"](f8),
                16: self.proj["16"](f16), 32: self.proj["32"](f32)}


class DinoV2Backbone(nn.Module):
    """DINOv2 ViT-S/14 wrapped to give a 4-level pyramid (ViTDet-style).

    Weights: torch.hub 'facebookresearch/dinov2' 'dinov2_vits14', or a
    state_dict from Depth Anything V2-Small's encoder via `weights_path`.
    """

    def __init__(self, dim: int, weights_path: str | None = None, layers=(2, 5, 8, 11)):
        super().__init__()
        self.vit = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=weights_path is None)
        if weights_path:
            sd = torch.load(weights_path, map_location="cpu")
            sd = {k.replace("pretrained.", ""): v for k, v in sd.items() if k.startswith("pretrained.")} or sd
            self.vit.load_state_dict(sd, strict=False)
        self.layers = list(layers)
        c = self.vit.embed_dim
        self.proj = nn.ModuleDict({str(s): nn.Conv2d(c, dim, 1) for s in STRIDES})

    def forward(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        H, W = x.shape[-2:]
        ph, pw = (14 - H % 14) % 14, (14 - W % 14) % 14
        xp = F.pad(x, (0, pw, 0, ph))
        feats = self.vit.get_intermediate_layers(xp, n=self.layers, reshape=True)
        out = {}
        for s, f in zip(STRIDES, feats):
            f = F.interpolate(f, size=(H // s, W // s), mode="bilinear", align_corners=False)
            out[s] = self.proj[str(s)](f)
        return out


class ThermalEncoder(nn.Module):
    """Conv stem + transformer blocks at stride 16 (global context in the
    low-texture thermal image). Pretrain with masked autoencoding."""

    def __init__(self, dim: int, n_blocks: int = 4, heads: int = 4, lora_r: int = 0):
        super().__init__()
        self.cnn = ConvBackbone(1, dim, widths=(24, 48, 64, 96, 128))
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads, lora_r=lora_r) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        f = self.cnn(x)
        f[16] = self.blocks(f[16])
        f[32] = f[32] + F.avg_pool2d(f[16], 2)
        return f


# ------------------------------------------------------------------- fusion
class CrossModalFusion(nn.Module):
    """Fuse one scale onto the RGB grid.

    1. RGB-grid queries attend to thermal tokens (positional encodings put
       both on the same normalised viewing-ray coordinates via `th_affine`).
    2. A gate predicts per-pixel weights for [RGB, thermal-on-RGB] from both
       feature maps and the global quality vectors; a missing modality's
       logit is forced to -inf.
    3. Missing features are replaced by learned tokens, so downstream heads
       always receive a well-formed tensor.
    """

    def __init__(self, dim: int, heads: int, sr: int, use_attention: bool = True, lora_r: int = 0):
        super().__init__()
        self.use_attention = use_attention
        self.dim = dim
        if use_attention:
            self.attn = Attention(dim, heads, sr=sr, lora_r=lora_r)
            self.norm_q = nn.LayerNorm(dim)
        else:
            self.align = ConvBNAct(dim, dim, 3)
        self.rgb_missing = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.th_missing = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.gate_conv = nn.Sequential(ConvBNAct(2 * dim, dim // 2, 3), nn.Conv2d(dim // 2, 2, 1))
        self.gate_q = nn.Sequential(nn.Linear(2 * QUALITY_DIM, 32), nn.SiLU(), nn.Linear(32, 2))
        self.refine = ConvBNAct(dim, dim, 3)

    def forward(self, rgb: torch.Tensor, th: torch.Tensor, quality: torch.Tensor,
                rgb_valid: torch.Tensor, th_valid: torch.Tensor,
                th_affine: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = rgb.shape
        rv = rgb_valid.view(B, 1, 1, 1).to(rgb.dtype)
        tv = th_valid.view(B, 1, 1, 1).to(rgb.dtype)
        rgb = rv * rgb + (1 - rv) * self.rgb_missing.expand(B, C, H, W)

        if self.use_attention:
            q_pos = sine_pos_2d(grid_coords(H, W, rgb.device), C).to(rgb.dtype)

            def kv_pos(h, w):
                return sine_pos_2d(apply_affine(grid_coords(h, w, rgb.device), th_affine), C).to(rgb.dtype)

            q = self.norm_q(rgb.flatten(2).transpose(1, 2))
            th_on_rgb = self.attn(q, th, q_pos, kv_pos).transpose(1, 2).reshape(B, C, H, W)
        else:
            th_on_rgb = self.align(F.interpolate(th, size=(H, W), mode="bilinear", align_corners=False))
        th_on_rgb = tv * th_on_rgb + (1 - tv) * self.th_missing.expand(B, C, H, W)

        logits = self.gate_conv(torch.cat([rgb, th_on_rgb], 1)) + \
            self.gate_q(quality.flatten(1)).view(B, 2, 1, 1)
        mask = torch.stack([rgb_valid, th_valid], 1).view(B, 2, 1, 1)
        logits = logits.masked_fill(~mask, -1e4)
        w = logits.softmax(1)
        fused = w[:, :1] * rgb + w[:, 1:] * th_on_rgb
        return self.refine(fused) + fused, w


# -------------------------------------------------------------------- heads
class DepthHead(nn.Module):
    """DPT-style progressive fusion to stride 4, then upsample x4.
    Outputs positive inverse relative depth and per-pixel log-variance."""

    def __init__(self, dim: int):
        super().__init__()
        self.fuse = nn.ModuleDict({str(s): ConvBNAct(dim, dim, 3) for s in STRIDES})
        self.out = nn.Sequential(ConvBNAct(dim, dim // 2, 3), nn.Conv2d(dim // 2, 2, 1))

    def forward(self, f: dict[int, torch.Tensor], out_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.fuse["32"](f[32])
        for s in (16, 8, 4):
            x = self.fuse[str(s)](upsample_to(x, f[s]) + f[s])
        y = F.interpolate(self.out(x), size=out_hw, mode="bilinear", align_corners=False)
        inv_depth = F.softplus(y[:, :1])
        logvar = y[:, 1:].clamp(-8, 8)
        return inv_depth, logvar


class SegHead(nn.Module):
    """SegFormer all-MLP decoder + high-resolution thin-structure branch
    (wires, poles) on stride-4 features, added to the WIRE logit."""

    def __init__(self, dim: int, n_classes: int = NUM_SEG_CLASSES):
        super().__init__()
        self.lin = nn.ModuleDict({str(s): nn.Conv2d(dim, dim, 1) for s in STRIDES})
        self.fuse = ConvBNAct(4 * dim, dim, 1)
        self.cls = nn.Conv2d(dim, n_classes, 1)
        self.thin = nn.Sequential(ConvBNAct(dim, dim // 2, 3), ConvBNAct(dim // 2, dim // 2, 3),
                                  nn.Conv2d(dim // 2, 1, 1))

    def forward(self, f: dict[int, torch.Tensor], out_hw: tuple[int, int]) -> torch.Tensor:
        ref = f[4]
        x = torch.cat([upsample_to(self.lin[str(s)](f[s]), ref) for s in STRIDES], 1)
        logits = self.cls(self.fuse(x))
        thin = self.thin(ref)
        logits = torch.cat([logits[:, :WIRE_CLASS], logits[:, WIRE_CLASS:WIRE_CLASS + 1] + thin,
                            logits[:, WIRE_CLASS + 1:]], 1)
        return F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)


class DetHead(nn.Module):
    """Anchor-free FCOS-style head shared over strides 8/16/32.

    Per location: class logits (K), box distances l,t,r,b (in stride units,
    exp-parameterised), centerness. Swap for a D-FINE/RT-DETR decoder when
    licensing and the latency budget allow; the decode() contract is the same.
    """

    def __init__(self, dim: int, n_classes: int = NUM_DET_CLASSES, strides=(8, 16, 32)):
        super().__init__()
        self.strides = strides
        self.tower = nn.Sequential(ConvBNAct(dim, dim, 3), ConvBNAct(dim, dim, 3))
        self.cls = nn.Conv2d(dim, n_classes, 3, padding=1)
        self.box = nn.Conv2d(dim, 4, 3, padding=1)
        self.ctr = nn.Conv2d(dim, 1, 3, padding=1)
        self.scales = nn.Parameter(torch.ones(len(strides)))
        nn.init.constant_(self.cls.bias, -4.6)    # prior p=0.01

    def forward(self, f: dict[int, torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        outs = []
        for i, s in enumerate(self.strides):
            t = self.tower(f[s])
            outs.append({"stride": s, "cls": self.cls(t),
                         "box": torch.exp((self.box(t) * self.scales[i]).clamp(max=8.0)) * s,
                         "ctr": self.ctr(t)})
        return outs


# -------------------------------------------------------------------- model
class MultiSpectralNet(nn.Module):
    def __init__(self, cfg: FusionNetConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or FusionNetConfig()
        if cfg.rgb_backbone == "dinov2":
            self.rgb_enc = DinoV2Backbone(cfg.dim)
        else:
            self.rgb_enc = ConvBackbone(3, cfg.dim)
        self.th_enc = ThermalEncoder(cfg.dim, cfg.thermal_transformer_blocks, cfg.heads, cfg.lora_r)
        self.fusion = nn.ModuleDict({
            str(s): CrossModalFusion(cfg.dim, cfg.heads, cfg.sr_ratios[s],
                                     use_attention=s in cfg.fuse_strides, lora_r=cfg.lora_r)
            for s in STRIDES})
        self.depth = DepthHead(cfg.dim)
        self.seg = SegHead(cfg.dim)
        self.det = DetHead(cfg.dim)

    def _modality_dropout(self, rgb_valid: torch.Tensor, th_valid: torch.Tensor):
        if not self.training:
            return rgb_valid, th_valid
        B = rgb_valid.shape[0]
        u = torch.rand(B, device=rgb_valid.device)
        drop_rgb = u < self.cfg.p_drop_rgb
        drop_th = (u >= self.cfg.p_drop_rgb) & (u < self.cfg.p_drop_rgb + self.cfg.p_drop_thermal)
        rv = rgb_valid & ~drop_rgb
        tv = th_valid & ~drop_th
        both_gone = ~rv & ~tv            # never drop the last available modality
        rv = rv | (both_gone & rgb_valid)
        tv = tv | (both_gone & th_valid & ~rgb_valid)
        return rv, tv

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor, quality: torch.Tensor,
                rgb_valid: torch.Tensor | None = None, th_valid: torch.Tensor | None = None,
                th_affine: torch.Tensor | None = None) -> dict:
        """rgb (B,3,H,W) normalised; thermal (B,1,Ht,Wt) in [0,1];
        quality (B,2,QUALITY_DIM); *_valid (B,) bool."""
        B = rgb.shape[0]
        dev = rgb.device
        if rgb_valid is None:
            rgb_valid = torch.ones(B, dtype=torch.bool, device=dev)
        if th_valid is None:
            th_valid = torch.ones(B, dtype=torch.bool, device=dev)
        rgb_valid, th_valid = self._modality_dropout(rgb_valid, th_valid)

        fr = self.rgb_enc(rgb)
        ft = self.th_enc(thermal)
        fused, gates = {}, {}
        for s in STRIDES:
            fused[s], gates[s] = self.fusion[str(s)](fr[s], ft[s], quality, rgb_valid, th_valid, th_affine)
        hw = rgb.shape[-2:]
        inv_depth, depth_logvar = self.depth(fused, hw)
        return {
            "inv_depth": inv_depth,
            "depth_logvar": depth_logvar,
            "seg": self.seg(fused, hw),
            "det": self.det(fused),
            "gates": gates,
            "rgb_valid": rgb_valid,
            "th_valid": th_valid,
        }

    # ------------------------------------------------------- adapters / export
    def enable_lora(self, r: int = 8) -> list[nn.Parameter]:
        """Freeze everything, enable LoRA in attention projections, unfreeze
        heads. Returns the trainable parameters (for continual updates)."""
        from .layers import LoRALinear
        for p in self.parameters():
            p.requires_grad_(False)
        params = []
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.enable_lora(r)
                params += [m.A, m.B]
        for head in (self.depth, self.seg, self.det):
            for p in head.parameters():
                p.requires_grad_(True)
                params.append(p)
        return params

    def merge_lora(self) -> None:
        from .layers import LoRALinear
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.merge()


# ------------------------------------------------------------------ decode
def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float) -> torch.Tensor:
    """Plain NMS without torchvision (small N after score thresholding)."""
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = torch.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = torch.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = torch.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
        iou = inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return torch.stack(keep) if keep else torch.zeros(0, dtype=torch.long)


@torch.no_grad()
def decode_detections(det_out: list[dict], score_thr: float = 0.3, iou_thr: float = 0.6,
                      max_det: int = 100) -> list[dict[str, torch.Tensor]]:
    """Returns per-image dicts with boxes (N,4 xyxy px), scores, labels."""
    B = det_out[0]["cls"].shape[0]
    results = []
    for b in range(B):
        all_boxes, all_scores, all_labels = [], [], []
        for o in det_out:
            s = o["stride"]
            cls = o["cls"][b].sigmoid()
            ctr = o["ctr"][b].sigmoid()
            score = (cls * ctr).sqrt()                       # (K,h,w)
            K, h, w = score.shape
            ys, xs = torch.meshgrid(torch.arange(h, device=score.device),
                                    torch.arange(w, device=score.device), indexing="ij")
            cx = (xs.float() + 0.5) * s
            cy = (ys.float() + 0.5) * s
            ltrb = o["box"][b]
            boxes = torch.stack([cx - ltrb[0], cy - ltrb[1], cx + ltrb[2], cy + ltrb[3]], -1)
            sc, lab = score.max(0)
            m = sc > score_thr
            all_boxes.append(boxes[m])
            all_scores.append(sc[m])
            all_labels.append(lab[m])
        boxes = torch.cat(all_boxes)
        scores = torch.cat(all_scores)
        labels = torch.cat(all_labels)
        keep_all = []
        for c in labels.unique():
            idx = (labels == c).nonzero(as_tuple=True)[0]
            k = nms(boxes[idx], scores[idx], iou_thr)
            keep_all.append(idx[k])
        keep = torch.cat(keep_all) if keep_all else torch.zeros(0, dtype=torch.long)
        keep = keep[scores[keep].argsort(descending=True)][:max_det]
        results.append({"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]})
    return results
