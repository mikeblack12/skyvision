"""Learning from temperature PATTERNS, not single temperatures.

A single thermal pixel says "this is 8 K above air". That fits a person, and
it also fits sun-baked concrete. What separates them is where the heat comes
from, and that shows up as a pattern across the object and across views:

  * sun vs shade: a person's shaded side is as warm as the sunlit side (the
    heat is internal); concrete, soil and painted metal are warm only where
    the sun hits them;
  * viewing angle: bare metal is a mirror in thermal, so its apparent
    temperature follows what it reflects: cold sky above eye level, warm
    ground below, changing as the drone moves. Matte surfaces do not change.

Every object (connected column of map cells) collects (sunlight I,
reflected temperature env, apparent temperature y) for its pixels. Each
material class has a prior over the physical parameters

        y = alpha + beta * I + gamma * env + noise
        alpha = eps * (base + internal heat), beta = eps * sun gain, gamma = 1 - eps

(thermal_physics), and the evidence for each class is the Bayesian marginal
likelihood of the object's observations under that prior. If all pixels of
an object share the same sunlight and reflection, this reduces to the old
single-temperature evidence; every bit of variation adds information.

Sunlight per pixel comes from the sun direction (time and position), the
surface normal from the depth image, and a shadow test through the drone's
own map. Reflected temperature comes from a nominal sky model and the
ground temperature the camera measures. Both are estimates, and the noise
model includes their error.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import zlib

import numpy as np
from scipy import ndimage

from . import materials as M
from .thermal_physics import insolation, reflect_env, sample_thermal


# --------------------------------------------------------------------------
# context and geometry
# --------------------------------------------------------------------------
@dataclass
class ThermalContext:
    time_of_day: str = "day"
    clear_sky: bool = True
    sun_dir: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5, 0.7071]))
    sun_strength: float = 1.0
    sky_zenith_dT: float = -35.0     # NOMINAL model; the real sky may differ

    @staticmethod
    def from_conditions(c: "M.Conditions") -> "ThermalContext":
        return ThermalContext(c.time_of_day, c.clear_sky, c.sun_dir, c.sun_strength)

    @staticmethod
    def recommended(c: "M.Conditions") -> bool:
        """Use temperature patterns in these conditions? Not in fog: the
        fly-by tests found more person-sized detours with patterns than
        with single temperatures there (README)."""
        return c.fog_beta_lwir <= 0.005

    @property
    def regime(self) -> tuple[str, bool]:
        return (self.time_of_day, bool(self.clear_sky))


def shadow_from_map(points: np.ndarray, normals: np.ndarray, sun_dir: np.ndarray, occupied,
                    origin: np.ndarray, res: float, max_dist: float = 15.0) -> np.ndarray:
    """Is each point shadowed by something in the drone's own map? March from
    just off the surface toward the sun and look for an occupied voxel."""
    if not len(points):
        return np.zeros(0, bool)
    steps = np.arange(0.5, max_dist, res)
    start = points + 0.35 * normals
    ray = start[:, None, :] + steps[None, :, None] * sun_dir[None, None, :]
    idx = np.floor((ray - origin) / res).astype(int)
    if hasattr(occupied, "log_odds"):          # a VoxelMap: look up only the sampled voxels
        vm = occupied
        shape = np.array(vm.shape)
        ok = np.all((idx >= 0) & (idx < shape), axis=2)
        hit = np.zeros(ok.shape, bool)
        ii = tuple(idx[ok].T)
        hit[ok] = vm.observed[ii] & (vm.log_odds[ii] > vm._p_occ_thresh)
        return hit.any(axis=1)
    shape = np.array(occupied.shape)
    ok = np.all((idx >= 0) & (idx < shape), axis=2)
    hit = np.zeros(ok.shape, bool)
    hit[ok] = occupied[tuple(idx[ok].T)]
    return hit.any(axis=1)


def estimate_geometry(points: np.ndarray, normals: np.ndarray, sensor_origin: np.ndarray, ctx: ThermalContext,
                      ground_dT: float, shadowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(I, env) per point as the DRONE estimates them."""
    I = insolation(normals, ctx.sun_dir, shadowed, ctx.time_of_day, ctx.clear_sky, ctx.sun_strength)
    view = points - sensor_origin[None]
    env = reflect_env(view, normals, ground_dT, ctx.clear_sky, ctx.sky_zenith_dT)
    return I, env


# --------------------------------------------------------------------------
# class priors over physical parameters
# --------------------------------------------------------------------------
@dataclass
class PatternModel:
    model_sigma: float = 0.9          # K: error of the I / env estimates and of the linear model
    n_eff: float = 25.0               # at most this many independent pixels per object
    _priors: dict = field(default_factory=dict)

    def priors(self, regime: tuple[str, bool]) -> list:
        if regime not in self._priors:
            tod, clear = regime
            rng = np.random.default_rng(zlib.crc32(repr(regime).encode()))   # same priors in every process
            reg = np.diag([0.05, 0.05, 0.0005])
            gms = []
            for m in M.MATERIALS:
                th = np.array([sample_thermal(m.name, rng).theta(tod, clear) for _ in range(600)])
                gms.append(M.GaussianMixture.fit(th, k=2, reg=reg, seed=1))
            self._priors[regime] = gms
        return self._priors[regime]

    @staticmethod
    def stats(y: np.ndarray, sigma: np.ndarray, I: np.ndarray, env: np.ndarray) -> np.ndarray:
        """Per-pixel sufficient statistics, packed as (N, 15):
        A (9), b (3), c, n, sum log sigma^2."""
        Phi = np.c_[np.ones(len(y)), I, env]
        w = 1.0 / sigma ** 2
        A = (Phi[:, :, None] * Phi[:, None, :] * w[:, None, None]).reshape(-1, 9)
        b = Phi * (w * y)[:, None]
        return np.c_[A, b, w * y * y, np.ones(len(y)), np.log(sigma ** 2)]

    def loglik(self, S: np.ndarray, regime: tuple[str, bool]) -> np.ndarray:
        """(objects, classes) log marginal likelihood from packed stats."""
        S = np.atleast_2d(S).copy()
        n = S[:, 13]
        w = np.minimum(1.0, self.n_eff / np.maximum(n, 1e-9))
        S *= w[:, None]
        out = np.zeros((len(S), len(M.MATERIALS)))
        A = S[:, :9].reshape(-1, 3, 3)
        b, c, nn, L = S[:, 9:12], S[:, 12], S[:, 13], S[:, 14]
        eye = np.eye(3)[None]
        for ci, gm in enumerate(self.priors(regime)):
            comps = []
            for wk, mu, Sig in zip(gm.weights, gm.means, gm.covs):
                Sinv = np.linalg.inv(Sig)
                r = b - A @ mu
                _, ld = np.linalg.slogdet(eye + Sig[None] @ A)
                sol = np.linalg.solve(Sinv[None] + A, r[..., None])[..., 0]
                q = c - 2 * b @ mu + np.einsum("i,nij,j->n", mu, A, mu) - np.einsum("ni,ni->n", r, sol)
                comps.append(np.log(wk) - 0.5 * (nn * np.log(2 * np.pi) + L + ld + q))
            out[:, ci] = np.logaddexp.reduce(np.stack(comps, 1), axis=1)
        return out


def thermal_veto(obj_ll: np.ndarray, priors: np.ndarray, threshold: float = 0.5) -> float:
    """Minimum extra clearance the temperature pattern ALONE demands: if it
    says "person or animal" with at least `threshold` probability, colour
    cannot talk the drone out of it (people wear every colour; a learned
    local look must never hide a warm body)."""
    z = np.asarray(obj_ll, float) + np.log(priors)
    p = np.exp(z - z.max())
    p /= p.sum()
    i = M.INDEX["warm_body"]
    return float(M.EXTRA[i]) if p[i] >= threshold else 0.0


# --------------------------------------------------------------------------
# per-object accumulation
# --------------------------------------------------------------------------
@dataclass
class ThermalObjects:
    """Columns of map cells collect thermal statistics; touching columns
    form one object (a person, a pole, a trunk, a pillar)."""
    model: PatternModel
    cell: float = 0.5
    decay: float = 0.98
    stale_s: float = 30.0
    _cols: dict = field(default_factory=dict)       # (ix, iy) -> [stats(15), last_seen]
    _obj_of: dict = field(default_factory=dict)     # (ix, iy) -> object id
    _obj_ll: np.ndarray | None = None
    _obj_n: np.ndarray | None = None

    def add(self, stamp: float, points: np.ndarray, y: np.ndarray, sigma: np.ndarray, I: np.ndarray,
            env: np.ndarray) -> None:
        if not len(points):
            return
        st = PatternModel.stats(y, sigma, I, env)
        keys = np.floor(points[:, :2] / self.cell).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        acc = np.zeros((len(uniq), st.shape[1]))
        np.add.at(acc, inv.ravel(), st)
        for u, k in enumerate(map(tuple, uniq)):
            rec = self._cols.get(k)
            if rec is None:
                self._cols[k] = [acc[u], stamp]
            else:
                rec[0] = rec[0] * self.decay + acc[u]
                rec[1] = stamp

    def prune(self, stamp: float) -> None:
        for k in [k for k, r in self._cols.items() if stamp - r[1] > self.stale_s]:
            del self._cols[k]

    def solve(self, regime: tuple[str, bool]) -> None:
        """Group columns into objects and score every object against every class."""
        self._obj_of, self._obj_ll = {}, None
        if not self._cols:
            return
        keys = np.array(list(self._cols.keys()))
        lo = keys.min(0)
        grid = np.zeros(tuple(keys.max(0) - lo + 1), bool)
        grid[tuple((keys - lo).T)] = True
        lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
        ids = lab[tuple((keys - lo).T)] - 1
        S = np.zeros((n, 15))
        np.add.at(S, ids, np.array([r[0] for r in self._cols.values()]))
        self._obj_ll = self.model.loglik(S, regime)
        self._obj_n = S[:, 13].copy()
        self._obj_of = {tuple(k): int(i) for k, i in zip(keys, ids)}

    def object_ids(self, xy_keys: np.ndarray) -> np.ndarray:
        """Object id per (ix, iy) column, -1 where unknown."""
        return np.array([self._obj_of.get(tuple(k), -1) for k in xy_keys], int)

    def thermal_posterior(self, priors: np.ndarray) -> np.ndarray | None:
        """(objects, classes): what the temperature pattern ALONE says about each object."""
        if self._obj_ll is None:
            return None
        z = self._obj_ll + np.log(priors)[None]
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def object_loglik(self, xy_keys: np.ndarray) -> np.ndarray:
        """(N, classes) for cells by their (ix, iy) column; zeros where unknown."""
        out = np.zeros((len(xy_keys), len(M.MATERIALS)))
        if self._obj_ll is None:
            return out
        for i, k in enumerate(map(tuple, xy_keys)):
            j = self._obj_of.get(k)
            if j is not None:
                out[i] = self._obj_ll[j]
        return out
