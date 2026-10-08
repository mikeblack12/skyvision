"""Train or continually update the multi-spectral network.

Full training:
    python -m skyvision.models.train --data /data/pairs --out runs/v1 --epochs 40

Continual update (LoRA adapters + heads, replay + distillation from the
currently deployed model, so earlier domains are not forgotten):
    python -m skyvision.models.train --data /data/new_site --replay /data/replay \
        --init runs/v1/best.pt --teacher runs/v1/best.pt --lora 8 --epochs 6 --out runs/v1.1
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from .data import PairedMultiSpectralDataset, collate
from .fusion_net import FusionNetConfig, MultiSpectralNet
from .losses import depth_loss, det_loss, gate_entropy_reg, seg_loss


def distillation_loss(student: dict, teacher: dict, T: float = 2.0) -> torch.Tensor:
    """Learning-without-forgetting: keep outputs close to the previous model
    on replay data (depth in log space, seg via softened KL, det class maps)."""
    ld = (torch.log(student["inv_depth"] + 1e-4) - torch.log(teacher["inv_depth"] + 1e-4)).abs().mean()
    ps = torch.log_softmax(student["seg"] / T, 1)
    pt = torch.softmax(teacher["seg"] / T, 1)
    ls = torch.nn.functional.kl_div(ps, pt, reduction="batchmean") * T * T / pt[0, 0].numel()
    lc = sum(torch.nn.functional.binary_cross_entropy_with_logits(s["cls"], t["cls"].sigmoid())
             for s, t in zip(student["det"], teacher["det"])) / len(student["det"])
    return ld + ls + lc


def stratified_sampler(datasets: list[PairedMultiSpectralDataset]) -> WeightedRandomSampler:
    """Equal total weight per domain (read from file names' parent folder),
    so rare conditions (smoke, rain, night) are not drowned out."""
    domains = []
    for ds in datasets:
        domains += [f.parent.name for f in ds.files]
    counts = {d: domains.count(d) for d in set(domains)}
    weights = [1.0 / counts[d] for d in domains]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def run(args: argparse.Namespace) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = FusionNetConfig(rgb_backbone=args.backbone)
    net = MultiSpectralNet(cfg).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev), strict=False)
    teacher = None
    if args.teacher:
        teacher = MultiSpectralNet(cfg).to(dev).eval()
        teacher.load_state_dict(torch.load(args.teacher, map_location=dev), strict=False)
        for p in teacher.parameters():
            p.requires_grad_(False)
    params = net.enable_lora(args.lora) if args.lora > 0 else list(net.parameters())

    sets = [PairedMultiSpectralDataset(args.data, train=True)]
    if args.replay:
        sets.append(PairedMultiSpectralDataset(args.replay, train=True))
    train = ConcatDataset(sets)
    loader = DataLoader(train, batch_size=args.batch, sampler=stratified_sampler(sets),
                        num_workers=args.workers, collate_fn=collate, drop_last=True)
    opt = torch.optim.AdamW([p for p in params if p.requires_grad], lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(loader))
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(args.epochs):
        net.train()
        t0, agg = time.time(), {}
        for batch in loader:
            rgb, th = batch["rgb"].to(dev), batch["thermal"].to(dev)
            q = batch["quality"].to(dev)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                o = net(rgb, th, q)
                losses = {"depth": depth_loss(o["inv_depth"], o["depth_logvar"], batch["depth"].to(dev))}
                if "seg" in batch:
                    losses["seg"] = seg_loss(o["seg"], batch["seg"].to(dev))
                dl = det_loss(o["det"], batch["targets"])
                losses.update({f"det_{k}": v for k, v in dl.items()})
                losses["gate_reg"] = gate_entropy_reg(o["gates"])
                if teacher is not None:
                    with torch.no_grad():
                        to = teacher(rgb, th, q, o["rgb_valid"], o["th_valid"])
                    losses["distill"] = args.distill_w * distillation_loss(o, to)
                total = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in losses.items():
                agg[k] = agg.get(k, 0.0) + float(v.detach())
        rec = {"epoch": epoch, "time_s": time.time() - t0,
               **{k: v / max(len(loader), 1) for k, v in agg.items()}}
        history.append(rec)
        print(json.dumps(rec))
        state = copy.deepcopy(net.state_dict())
        torch.save(state, out / "last.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    return history[-1] if history else {}


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--replay")
    p.add_argument("--out", required=True)
    p.add_argument("--init")
    p.add_argument("--teacher")
    p.add_argument("--backbone", default="conv", choices=["conv", "dinov2"])
    p.add_argument("--lora", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--distill-w", type=float, default=1.0)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
