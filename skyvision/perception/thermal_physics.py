"""Forward model of what a thermal (LWIR) camera sees, in K relative to air.

    true surface excess   T = base + internal + gain * I
    apparent (camera)     y = eps * T + (1 - eps) * env

  I        absorbed sunlight, 0..1: diffuse sky light + direct sun on the
           surface (cosine of the sun angle, zero in shadow), scaled by sun
           strength (low sun at dawn/dusk is weak)
  internal heat the object makes itself: people and animals (clothing
           surface 5-12 K above air), zero for everything else
  gain     how strongly sunlight warms the surface
  base     offset without sun: evaporation cools leaves, concrete releases
           stored heat at night, clear skies cool exposed surfaces at night
  eps      thermal emissivity. Most things are 0.9-0.98; bare metal is
           0.1-0.3, so the camera mostly sees what the metal REFLECTS
  env      temperature of what is reflected: the sky (very cold at the
           zenith on a clear day or night, near air temperature at the
           horizon or under cloud/fog) or the ground

Same physics drives the simulator and the drone's estimator; the simulator
draws true values per object and per scenario (including a sky that differs
from the estimator's nominal model), the estimator only knows the ranges.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ThermalParams:
    eps: float
    base_day: float
    base_night: float
    internal: float
    gain: float

    def theta(self, time_of_day: str, clear: bool = True) -> np.ndarray:
        """Linear parameters (alpha, beta, gamma) of y = alpha + beta*I + gamma*env."""
        base = self.base_day if time_of_day == "day" else (self.base_night if clear else 0.3 * self.base_night)
        return np.array([self.eps * (base + self.internal), self.eps * self.gain, 1.0 - self.eps])


def sample_thermal(name: str, rng: np.random.Generator, painted: bool | None = None) -> ThermalParams:
    u = rng.uniform
    if name == "foliage":
        return ThermalParams(u(0.95, 0.98), u(-1.5, 0.5), u(-2.5, -1.0), 0.0, u(1.0, 4.0))
    if name == "wood":
        return ThermalParams(u(0.90, 0.95), u(-0.5, 1.0), u(-2.0, -0.5), 0.0, u(5.0, 10.0))
    if name == "soil":
        return ThermalParams(u(0.92, 0.96), u(0.0, 2.0), u(-3.0, -1.0), 0.0, u(8.0, 15.0))
    if name == "concrete":
        return ThermalParams(u(0.90, 0.95), u(1.0, 4.0), u(-0.5, 2.0), 0.0, u(8.0, 16.0))
    if name == "metal":
        if painted is None:
            painted = bool(rng.random() < 0.5)
        eps = u(0.85, 0.95) if painted else u(0.10, 0.30)
        return ThermalParams(eps, u(-0.5, 1.0), u(-3.0, -1.0), 0.0, u(6.0, 14.0) if painted else u(8.0, 16.0))
    if name == "warm_body":
        return ThermalParams(u(0.95, 0.98), 0.0, 0.0, u(5.0, 12.0), u(2.0, 6.0))
    raise ValueError(name)


def sky_dT(elev: np.ndarray, clear: bool, zenith: float = -35.0) -> np.ndarray:
    """Apparent sky temperature minus air, by elevation of the line of sight."""
    s = np.sqrt(np.clip(np.sin(elev), 0.0, 1.0))
    if clear:
        return -2.0 + (zenith + 2.0) * s
    return np.full_like(np.asarray(elev, float), -2.0)     # cloud base / fog: close to air temperature


def reflect_env(view_dirs: np.ndarray, normals: np.ndarray, ground_dT: float, clear: bool,
                zenith: float = -35.0) -> np.ndarray:
    """What a mirror-like surface reflects into the camera, per pixel."""
    d = view_dirs / np.linalg.norm(view_dirs, axis=1, keepdims=True)
    n = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    r = d - 2 * np.sum(d * n, axis=1, keepdims=True) * n
    e = np.arcsin(np.clip(r[:, 2], -1, 1))
    return np.where(r[:, 2] > 0, sky_dT(e, clear, zenith), ground_dT)


def insolation(normals: np.ndarray, sun_dir: np.ndarray, shadowed: np.ndarray, time_of_day: str,
               clear: bool, sun_strength: float = 1.0, diffuse: float = 0.15) -> np.ndarray:
    if time_of_day != "day":
        return np.zeros(len(normals))
    if not clear:
        return np.full(len(normals), 0.3 * sun_strength)        # overcast: soft light from everywhere
    n = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    direct = np.clip(n @ sun_dir, 0.0, 1.0) * (~np.asarray(shadowed, bool))
    return sun_strength * (diffuse + (1 - diffuse) * direct)


def apparent_dT(p: ThermalParams, I: np.ndarray, env: np.ndarray, time_of_day: str, clear: bool) -> np.ndarray:
    a, b, g = p.theta(time_of_day, clear)
    return a + b * np.asarray(I) + g * np.asarray(env)


def random_geometry(n: int, rng: np.random.Generator, time_of_day: str, clear: bool,
                    sun_strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Plausible (I, env) for pixels when no scene geometry is given
    (training the single-snapshot classifier)."""
    if time_of_day != "day":
        I = np.zeros(n)
    elif not clear:
        I = np.full(n, 0.3 * sun_strength)
    else:
        I = sun_strength * np.where(rng.random(n) < 0.35, 0.15, rng.uniform(0.3, 1.0, n))
    e = np.deg2rad(rng.uniform(-40, 60, n))
    ground = rng.uniform(2.0, 8.0) if (time_of_day == "day" and clear) else rng.uniform(-3.0, 0.0)
    env = np.where(e > 0, sky_dT(e, clear), ground)
    return I, env
