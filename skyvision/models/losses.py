"""Training losses for the multi-spectral network."""
from __future__ import annotations

import torch
import torch.nn.functional as F

SIZE_RANGES = {8: (0, 64), 16: (64, 128), 32: (128, 1e8)}


def depth_loss(inv_depth: torch.Tensor, logvar: torch.Tensor, target_depth: torch.Tensor,
               lam: float = 0.85) -> torch.Tensor:
    """Scale-and-shift invariant inverse-depth loss + heteroscedastic NLL.

    The prediction is aligned to the target per image by least squares in
    inverse depth (as for affine-invariant mono depth), then an L1 residual
    is weighted by the predicted variance so the network learns where it is
    unreliable (used as mono sigma in depth fusion).
    """
    valid = torch.isfinite(target_depth) & (target_depth > 0)
    losses = []
    for b in range(inv_depth.shape[0]):
        m = valid[b, 0]
        if m.sum() < 50:
            continue
        x = inv_depth[b, 0][m]
        y = 1.0 / target_depth[b, 0][m]
        A = torch.stack([x, torch.ones_like(x)], 1)
        sol = torch.linalg.lstsq(A.detach(), y.unsqueeze(1)).solution.squeeze(1)
        pred = sol[0] * x + sol[1]
        res = (pred - y).abs() / y.clamp(min=1e-3)
        lv = logvar[b, 0][m]
        nll = res * torch.exp(-lv) + lv
        # SILog term on the aligned prediction keeps relative structure sharp
        g = torch.log(pred.clamp(min=1e-4)) - torch.log(y)
        silog = torch.sqrt((g ** 2).mean() - lam * g.mean() ** 2 + 1e-8)
        losses.append(nll.mean() + silog)
    if not losses:
        return inv_depth.sum() * 0.0
    return torch.stack(losses).mean()


def seg_loss(logits: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor | None = None,
             ignore_index: int = 255) -> torch.Tensor:
    return F.cross_entropy(logits, target.long(), weight=class_weights, ignore_index=ignore_index)


def sigmoid_focal(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.25,
                  gamma: float = 2.0) -> torch.Tensor:
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    a = alpha * target + (1 - alpha) * (1 - target)
    return (a * (1 - pt) ** gamma * ce).sum()


def giou_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Boxes as xyxy (N,4)."""
    ix1 = torch.maximum(pred[:, 0], tgt[:, 0]); iy1 = torch.maximum(pred[:, 1], tgt[:, 1])
    ix2 = torch.minimum(pred[:, 2], tgt[:, 2]); iy2 = torch.minimum(pred[:, 3], tgt[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    ap = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    at = (tgt[:, 2] - tgt[:, 0]) * (tgt[:, 3] - tgt[:, 1])
    union = ap + at - inter + 1e-7
    iou = inter / union
    cx1 = torch.minimum(pred[:, 0], tgt[:, 0]); cy1 = torch.minimum(pred[:, 1], tgt[:, 1])
    cx2 = torch.maximum(pred[:, 2], tgt[:, 2]); cy2 = torch.maximum(pred[:, 3], tgt[:, 3])
    c_area = (cx2 - cx1) * (cy2 - cy1) + 1e-7
    return (1 - (iou - (c_area - union) / c_area)).sum()


def det_loss(det_out: list[dict], targets: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """FCOS target assignment and loss.

    targets[b] = {"boxes": (M,4) xyxy px, "labels": (M,) long}.
    A location is positive for the smallest-area GT box that contains it and
    whose max regression distance falls in that level's size range.
    """
    dev = det_out[0]["cls"].device
    tot_cls = torch.zeros((), device=dev)
    tot_box = torch.zeros((), device=dev)
    tot_ctr = torch.zeros((), device=dev)
    n_pos = 0
    for o in det_out:
        s = o["stride"]
        lo, hi = SIZE_RANGES[s]
        B, K, h, w = o["cls"].shape
        ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
        cx = ((xs.float() + 0.5) * s).reshape(-1)
        cy = ((ys.float() + 0.5) * s).reshape(-1)
        for b in range(B):
            cls_logits = o["cls"][b].reshape(K, -1).t()        # (P,K)
            cls_t = torch.zeros_like(cls_logits)
            gt = targets[b]["boxes"].to(dev).float()
            lab = targets[b]["labels"].to(dev).long()
            if gt.numel():
                l = cx[:, None] - gt[None, :, 0]
                t = cy[:, None] - gt[None, :, 1]
                r = gt[None, :, 2] - cx[:, None]
                bt = gt[None, :, 3] - cy[:, None]
                ltrb = torch.stack([l, t, r, bt], -1)            # (P,M,4)
                inside = ltrb.min(-1).values > 0
                mx = ltrb.max(-1).values
                in_range = (mx >= lo) & (mx < hi)
                area = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]))[None].expand_as(mx).clone()
                area[~(inside & in_range)] = float("inf")
                min_area, idx = area.min(1)
                pos = torch.isfinite(min_area)
                if pos.any():
                    pi = pos.nonzero(as_tuple=True)[0]
                    gi = idx[pi]
                    cls_t[pi, lab[gi]] = 1.0
                    tgt_ltrb = ltrb[pi, gi]
                    pred_ltrb = o["box"][b].reshape(4, -1).t()[pi]
                    to_xyxy = lambda d: torch.stack([cx[pi] - d[:, 0], cy[pi] - d[:, 1],  # noqa: E731
                                                     cx[pi] + d[:, 2], cy[pi] + d[:, 3]], 1)
                    ctr_t = torch.sqrt((torch.minimum(tgt_ltrb[:, 0], tgt_ltrb[:, 2]) /
                                        torch.maximum(tgt_ltrb[:, 0], tgt_ltrb[:, 2])) *
                                       (torch.minimum(tgt_ltrb[:, 1], tgt_ltrb[:, 3]) /
                                        torch.maximum(tgt_ltrb[:, 1], tgt_ltrb[:, 3])))
                    tot_box = tot_box + giou_loss(to_xyxy(pred_ltrb), to_xyxy(tgt_ltrb))
                    ctr_logit = o["ctr"][b].reshape(-1)[pi]
                    tot_ctr = tot_ctr + F.binary_cross_entropy_with_logits(ctr_logit, ctr_t, reduction="sum")
                    n_pos += len(pi)
            tot_cls = tot_cls + sigmoid_focal(cls_logits, cls_t)
    norm = max(n_pos, 1)
    return {"cls": tot_cls / norm, "box": tot_box / norm, "ctr": tot_ctr / norm}


def gate_entropy_reg(gates: dict[int, torch.Tensor], weight: float = 0.01) -> torch.Tensor:
    """Mild entropy bonus so the gate does not collapse to one modality early
    in training (it is free to become decisive later)."""
    ent = [-(g * torch.log(g.clamp(min=1e-6))).sum(1).mean() for g in gates.values()]
    return -weight * torch.stack(ent).mean()
