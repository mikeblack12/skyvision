"""PPO with behaviour-cloning warm start and KL anchoring (requires torch).

    # 1) imitation from teleoperation logs (obs, action) pairs
    python -m skyvision.learning.ppo --bc data/teleop.npz --out runs/policy_bc.pt --bc-epochs 30
    # 2) RL fine-tune with a decaying BC term
    python -m skyvision.learning.ppo --init runs/policy_bc.pt --bc data/teleop.npz --out runs/policy_rl.pt
    # 3) continual update: KL-anchor to the deployed policy so it improves
    #    without drifting from what already works
    python -m skyvision.learning.ppo --init runs/policy_rl.pt --anchor runs/policy_rl.pt --out runs/policy_v2.pt

For large-scale training use Isaac Lab's vectorised environments with the
same observation/action contract as learning/env.py; this trainer runs the
lightweight NavEnv on CPU for development and CI.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .env import NavEnv


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, act_dim)
        self.v = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        h = self.body(obs)
        return torch.distributions.Normal(torch.tanh(self.mu(h)), self.log_std.exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(self.body(obs)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        d = self.dist(torch.as_tensor(obs, dtype=torch.float32)[None])
        a = d.mean if deterministic else d.sample()
        return a[0].clamp(-1, 1).numpy()


def collect(env: NavEnv, pi: ActorCritic, n_steps: int):
    buf = {k: [] for k in ("obs", "act", "logp", "rew", "done", "val")}
    obs, _ = env.reset()
    ep_ret, ep_rets, successes, collisions = 0.0, [], 0, 0
    for _ in range(n_steps):
        o = torch.as_tensor(obs, dtype=torch.float32)[None]
        with torch.no_grad():
            d = pi.dist(o)
            a = d.sample()
            logp = d.log_prob(a).sum(-1)
            v = pi.value(o)
        obs2, r, term, trunc, info = env.step(a[0].numpy())
        for k, x in zip(buf, (obs, a[0].numpy(), float(logp), r, term or trunc, float(v))):
            buf[k].append(x)
        ep_ret += r
        obs = obs2
        if term or trunc:
            ep_rets.append(ep_ret)
            successes += int(info["reached"])
            collisions += int(info["collided"])
            ep_ret = 0.0
            obs, _ = env.reset()
    with torch.no_grad():
        last_v = float(pi.value(torch.as_tensor(obs, dtype=torch.float32)[None]))
    stats = {"episodes": len(ep_rets), "mean_return": float(np.mean(ep_rets)) if ep_rets else 0.0,
             "success": successes, "collisions": collisions}
    return {k: np.array(v) for k, v in buf.items()}, last_v, stats


def gae(rew, val, done, last_v, gamma=0.99, lam=0.95):
    adv = np.zeros_like(rew)
    g = 0.0
    for t in reversed(range(len(rew))):
        nv = last_v if t == len(rew) - 1 else val[t + 1]
        nonterm = 1.0 - float(done[t])
        delta = rew[t] + gamma * nv * nonterm - val[t]
        g = delta + gamma * lam * nonterm * g
        adv[t] = g
    return adv, adv + val


def bc_pretrain(pi: ActorCritic, obs: np.ndarray, act: np.ndarray, epochs: int = 30, lr: float = 1e-3) -> float:
    opt = torch.optim.Adam(pi.parameters(), lr=lr)
    O = torch.as_tensor(obs, dtype=torch.float32)
    A = torch.as_tensor(act, dtype=torch.float32)
    loss = torch.tensor(0.0)
    for _ in range(epochs):
        perm = torch.randperm(len(O))
        for i in range(0, len(O), 256):
            idx = perm[i:i + 256]
            loss = -pi.dist(O[idx]).log_prob(A[idx]).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return float(loss)


def train(args) -> dict:
    env = NavEnv(seed=args.seed)
    pi = ActorCritic(env.obs_dim, env.act_dim)
    if args.init:
        pi.load_state_dict(torch.load(args.init))
    anchor = None
    if args.anchor:
        anchor = ActorCritic(env.obs_dim, env.act_dim)
        anchor.load_state_dict(torch.load(args.anchor))
        anchor.eval()
    bc = None
    if args.bc:
        d = np.load(args.bc)
        bc = (torch.as_tensor(d["obs"], dtype=torch.float32), torch.as_tensor(d["act"], dtype=torch.float32))
        if not args.init:
            bc_pretrain(pi, d["obs"], d["act"], epochs=args.bc_epochs)
    opt = torch.optim.Adam(pi.parameters(), lr=args.lr)
    log = []
    for it in range(args.iters):
        b, last_v, stats = collect(env, pi, args.steps)
        adv, ret = gae(b["rew"], b["val"], b["done"], last_v)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        O = torch.as_tensor(b["obs"], dtype=torch.float32)
        A = torch.as_tensor(b["act"], dtype=torch.float32)
        LP = torch.as_tensor(b["logp"], dtype=torch.float32)
        ADV = torch.as_tensor(adv, dtype=torch.float32)
        RET = torch.as_tensor(ret, dtype=torch.float32)
        bc_w = args.bc_weight * (0.97 ** it)
        for _ in range(args.epochs):
            perm = torch.randperm(len(O))
            for i in range(0, len(O), args.minibatch):
                idx = perm[i:i + args.minibatch]
                d = pi.dist(O[idx])
                lp = d.log_prob(A[idx]).sum(-1)
                ratio = (lp - LP[idx]).exp()
                pg = -torch.min(ratio * ADV[idx], ratio.clamp(1 - 0.2, 1 + 0.2) * ADV[idx]).mean()
                vl = ((pi.value(O[idx]) - RET[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + 0.5 * vl - 0.003 * ent
                if bc is not None and bc_w > 1e-4:
                    j = torch.randint(0, len(bc[0]), (args.minibatch,))
                    loss = loss - bc_w * pi.dist(bc[0][j]).log_prob(bc[1][j]).sum(-1).mean()
                if anchor is not None:
                    with torch.no_grad():
                        da = anchor.dist(O[idx])
                    loss = loss + args.kl_weight * torch.distributions.kl_divergence(da, d).sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(pi.parameters(), 0.5)
                opt.step()
        stats["iter"] = it
        log.append(stats)
        print(json.dumps(stats))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(pi.state_dict(), args.out)
    return log[-1] if log else {}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--init")
    p.add_argument("--anchor")
    p.add_argument("--bc")
    p.add_argument("--bc-epochs", type=int, default=30)
    p.add_argument("--bc-weight", type=float, default=0.5)
    p.add_argument("--kl-weight", type=float, default=0.1)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse())
