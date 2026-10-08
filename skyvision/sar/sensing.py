"""Down-looking RGB + thermal footprint sensing model for search.

Probability of detection (POD) per look depends on:
  * resolution: pixels on target from altitude, FOV and sensor width
    (Johnson-style: ~2 px marginal, >= 6 px reliable detection);
  * modality and conditions: thermal works at night and through light
    smoke; RGB is near-useless at night without NIR illumination; thermal
    crossover (dawn/dusk) and rain collapse thermal contrast;
  * occlusion: tree canopy and buildings per cell;
  * off-nadir fall-off toward the footprint edge.

The same model gives (a) POD maps for the Bayesian search update and (b)
simulated detections, including false alarms from decoys (sun-warmed rocks,
animals, fire hotspots) that must be rejected by confirmation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .probability import GridSpec


@dataclass
class Conditions:
    night: bool = False
    smoke: float = 0.0            # 0..1 optical depth proxy
    rain: float = 0.0             # 0..1
    thermal_crossover: bool = False
    nir_illumination: bool = False


@dataclass
class Camera:
    hfov_deg: float
    width_px: int

    def footprint_radius(self, alt: float) -> float:
        return alt * np.tan(np.radians(self.hfov_deg) / 2)

    def gsd(self, alt: float) -> float:
        return 2 * alt * np.tan(np.radians(self.hfov_deg) / 2) / self.width_px


THERMAL = Camera(50.0, 640)
RGB = Camera(70.0, 1920)

TARGET_WIDTH = {"person": 0.5, "vehicle": 1.8}


@dataclass
class Terrain:
    """Per-cell occlusion layers on the search grid."""
    spec: GridSpec
    canopy: np.ndarray            # 0..1
    building: np.ndarray          # 0..1 (rubble / urban canyon occlusion)
    water: np.ndarray             # bool (subject cannot be here, except rooftops scenario)
    nofly: np.ndarray = None      # bool cells the drone must not overfly (active fire)

    @staticmethod
    def open(spec: GridSpec) -> "Terrain":
        z = np.zeros(spec.shape)
        return Terrain(spec, z.copy(), z.copy(), z.astype(bool), z.astype(bool))

    def at(self, layer: str, p: np.ndarray) -> float:
        i, j = self.spec.to_cell(p)
        return float(getattr(self, layer)[i, j])


@dataclass
class WorldObject:
    kind: str                     # person | vehicle | decoy_rock | decoy_animal | hotspot
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    wander_speed: float = 0.0
    on_roof: bool = False
    id: int = 0

    @property
    def looks_like(self) -> str:
        return {"decoy_rock": "person", "decoy_animal": "person", "hotspot": "person"}.get(self.kind, self.kind)


def _res_factor(alt: float, cam: Camera, width_m: float) -> float:
    px = width_m / cam.gsd(alt)
    return float(np.clip((px - 2.0) / 4.0, 0.0, 1.0))


def modality_pod(alt: float, cond: Conditions, kind: str = "person") -> tuple[float, float]:
    """(thermal, rgb) base POD per one-second look for an unoccluded target at nadir."""
    w = TARGET_WIDTH.get(kind, 0.5)
    th = 0.9 if cond.night else 0.75
    if cond.thermal_crossover:
        th = 0.35
    th *= (1 - 0.5 * cond.rain) * (1 - 0.3 * cond.smoke)
    rgb = 0.85 if not cond.night else (0.4 if (cond.nir_illumination and alt < 30) else 0.05)
    rgb *= (1 - 0.9 * cond.smoke) * (1 - 0.3 * cond.rain)
    return th * _res_factor(alt, THERMAL, w), rgb * _res_factor(alt, RGB, w)


def visibility(canopy: np.ndarray | float, building: np.ndarray | float) -> tuple:
    th = np.clip(1 - 0.85 * np.asarray(canopy) - 0.9 * np.asarray(building), 0, 1)
    rgb = np.clip(1 - 0.95 * np.asarray(canopy) - 0.95 * np.asarray(building), 0, 1)
    return th, rgb


class FootprintSensor:
    def __init__(self, terrain: Terrain, cond: Conditions, nav_sigma: float = 1.0,
                 rng: np.random.Generator | None = None):
        self.terrain = terrain
        self.cond = cond
        self.nav_sigma = nav_sigma
        self.rng = rng or np.random.default_rng(0)

    def footprint_radius(self, alt: float) -> float:
        return THERMAL.footprint_radius(alt)       # thermal is the narrower (limiting) footprint

    def pod_grid(self, pos: np.ndarray, alt: float, kind: str = "person") -> np.ndarray:
        X, Y = self.terrain.spec.centers()
        R = self.footprint_radius(alt)
        r2 = (X - pos[0]) ** 2 + (Y - pos[1]) ** 2
        inside = r2 <= R * R
        th0, rgb0 = modality_pod(alt, self.cond, kind)
        vth, vrgb = visibility(self.terrain.canopy, self.terrain.building)
        edge = 1 - 0.3 * np.clip(r2 / (R * R), 0, 1)
        pod = 1 - (1 - th0 * vth) * (1 - rgb0 * vrgb)
        return np.where(inside, pod * edge, 0.0)

    def pod_point(self, pos: np.ndarray, alt: float, target: np.ndarray, kind: str = "person") -> float:
        R = self.footprint_radius(alt)
        r2 = float(np.sum((target[:2] - pos[:2]) ** 2))
        if r2 > R * R:
            return 0.0
        th0, rgb0 = modality_pod(alt, self.cond, kind)
        vth, vrgb = visibility(self.terrain.at("canopy", target), self.terrain.at("building", target))
        return float((1 - (1 - th0 * vth) * (1 - rgb0 * vrgb)) * (1 - 0.3 * r2 / (R * R)))

    # how often a decoy is reported as a person (search altitude / confirm altitude)
    DECOY_RATE = {"decoy_rock": (0.35, 0.06), "decoy_animal": (0.5, 0.12), "hotspot": (0.6, 0.05)}

    def observe(self, pos: np.ndarray, alt: float, objects: list[WorldObject],
                confirm_mode: bool = False) -> list[dict]:
        """Simulated detections in this look: list of {kind, pos, score, truth_id}."""
        out = []
        gsd = THERMAL.gsd(alt)
        for o in objects:
            kind = o.looks_like
            p = self.pod_point(pos, alt, o.pos, kind if kind in TARGET_WIDTH else "person")
            if o.kind.startswith("decoy") or o.kind == "hotspot":
                rate = self.DECOY_RATE[o.kind][1 if confirm_mode else 0]
                p = p * rate
            if p > 0 and self.rng.random() < p:
                sig = 3 * gsd + self.nav_sigma
                out.append({"kind": kind, "pos": o.pos + self.rng.normal(0, sig, 2),
                            "sigma": sig, "truth_id": o.id, "truth_kind": o.kind})
        return out


class SPRT:
    """Sequential probability ratio test for confirming a candidate.

    H1: real person/vehicle (detected with prob pd per confirmation look)
    H0: decoy (reported as target with prob pf per look)
    Accept H1 when posterior >= 1-alpha, reject when <= beta.
    """

    def __init__(self, prior: float = 0.5, alpha: float = 0.02, beta: float = 0.05):
        self.logit = np.log(prior / (1 - prior))
        self.up = np.log((1 - alpha) / alpha)
        self.down = np.log(beta / (1 - beta))
        self.looks = 0

    def update(self, detected: bool, pd: float, pf: float) -> str:
        pd, pf = np.clip(pd, 1e-3, 1 - 1e-3), np.clip(pf, 1e-3, 1 - 1e-3)
        self.logit += np.log(pd / pf) if detected else np.log((1 - pd) / (1 - pf))
        self.looks += 1
        if self.logit >= self.up:
            return "confirmed"
        if self.logit <= self.down:
            return "rejected"
        return "pending"

    @property
    def posterior(self) -> float:
        return float(1 / (1 + np.exp(-self.logit)))
