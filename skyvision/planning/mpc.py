"""Tracking MPC (100 Hz) for a double-integrator model.

Production uses acados NMPC with the full multirotor model and attitude /
thrust outputs. This linear MPC solves the same tracking problem for the
velocity-setpoint interface (PX4 offboard velocity, ArduPilot GUIDED):

    min  sum_k ||p_k - p_ref_k||^2_Qp + ||v_k - v_ref_k||^2_Qv + ||a_k||^2_R
    s.t. p_{k+1} = p_k + v_k dt + a_k dt^2/2,  v_{k+1} = v_k + a_k dt

Axes are decoupled, so the condensed QP is a small dense least-squares
problem per axis; acceleration limits are applied by scaling the solution
(a box-constrained solve is unnecessary for setpoint generation because the
CBF filter downstream enforces safety).
"""
from __future__ import annotations

import numpy as np

from ..core.types import Trajectory


class TrackingMPC:
    def __init__(self, horizon: int = 20, dt: float = 0.05, q_pos: float = 4.0, q_vel: float = 1.0,
                 r_acc: float = 0.1, a_max: float = 6.0):
        self.N, self.dt = horizon, dt
        self.a_max = a_max
        N = horizon
        # prediction matrices for one axis: x_k = A^k x0 + sum B a
        Sp = np.zeros((N, N))
        Sv = np.zeros((N, N))
        for k in range(N):
            for j in range(k + 1):
                steps = k - j
                Sp[k, j] = dt * dt / 2 + steps * dt * dt
                Sv[k, j] = dt
        self.Sp, self.Sv = Sp, Sv
        self.Tp = np.arange(1, N + 1) * dt        # p contribution of v0
        W = np.sqrt(q_pos) * Sp
        Wv = np.sqrt(q_vel) * Sv
        R = np.sqrt(r_acc) * np.eye(N)
        self.M = np.vstack([W, Wv, R])
        self.Mpinv = np.linalg.pinv(self.M)
        self.qp, self.qv = np.sqrt(q_pos), np.sqrt(q_vel)

    def solve(self, p0: np.ndarray, v0: np.ndarray, ref_p: np.ndarray, ref_v: np.ndarray) -> np.ndarray:
        """ref_p, ref_v: (N,3). Returns optimal acceleration sequence (N,3)."""
        A = np.zeros((self.N, 3))
        for ax in range(3):
            free_p = p0[ax] + v0[ax] * self.Tp
            free_v = np.full(self.N, v0[ax])
            b = np.concatenate([self.qp * (ref_p[:, ax] - free_p), self.qv * (ref_v[:, ax] - free_v),
                                np.zeros(self.N)])
            A[:, ax] = self.Mpinv @ b
        norms = np.linalg.norm(A, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.a_max / np.maximum(norms, 1e-9))
        return A * scale

    def velocity_setpoint(self, p0: np.ndarray, v0: np.ndarray, traj: Trajectory, t_now: float,
                          response_time: float = 0.25) -> np.ndarray:
        """Velocity setpoint for an autopilot with its own velocity loop.

        The autopilot behaves like a first-order lag on velocity, so the
        setpoint is the MPC-predicted velocity `response_time` ahead (the
        state the optimal plan wants to be in once the inner loop has
        responded), not v0 plus a single 50 ms acceleration step, which makes
        an external velocity loop crawl."""
        ts = t_now + np.arange(1, self.N + 1) * self.dt
        ref = [traj.sample(t) for t in ts]
        ref_p = np.array([r[0] for r in ref])
        ref_v = np.array([r[1] for r in ref])
        acc = self.solve(p0, v0, ref_p, ref_v)
        k = int(np.clip(round(response_time / self.dt), 1, self.N))
        return v0 + acc[:k].sum(axis=0) * self.dt
