"""Test scenarios for SAR / inspection missions.

Each scenario fixes terrain (canopy, buildings, water, no-fly), conditions
(night, smoke, rain), the ground truth (people, vehicles) and the decoys
that must be rejected (sun-warmed rocks, animals, vents, fire hotspots),
plus wind, battery and mission objective. All are seeded and repeatable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .battery import PowerModel
from .follow import FollowConfig
from .mission import MissionConfig
from .probability import GridSpec
from .sensing import Conditions, Terrain, WorldObject


@dataclass
class Scenario:
    name: str
    title: str
    spec: GridSpec
    terrain: Terrain
    cond: Conditions
    objects: list[WorldObject]
    mission: MissionConfig
    dock: np.ndarray
    power: PowerModel
    wind: Callable[[float], np.ndarray] = lambda t: np.zeros(2)
    prior: dict = field(default_factory=dict)     # {"lkp": [x,y], "sigma": s} or {"weights": grid}
    nofly: list = field(default_factory=list)     # list of (N,2) polygons
    relief_drones: int = 0
    turnaround_s: float = 90.0                    # battery swap at the dock
    max_time_s: float = 2400.0
    follow: FollowConfig | None = None
    beacon_dropouts: list = field(default_factory=list)   # [(t_start, duration)]
    notes: str = ""


def _blobs(spec: GridSpec, rng, n: int, rmin: float, rmax: float, value: float) -> np.ndarray:
    X, Y = spec.centers()
    g = np.zeros(X.shape)
    for _ in range(n):
        cx, cy = rng.uniform(spec.x0, spec.x0 + spec.width), rng.uniform(spec.y0, spec.y0 + spec.height)
        r = rng.uniform(rmin, rmax)
        g = np.maximum(g, value * ((X - cx) ** 2 + (Y - cy) ** 2 <= r * r))
    return g


def night_forest_hiker(seed: int = 1) -> Scenario:
    rng = np.random.default_rng(seed)
    spec = GridSpec(0, 0, 500, 500, 10)
    t = Terrain.open(spec)
    X, Y = spec.centers()
    t.canopy = np.clip(0.55 + 0.25 * np.sin(X / 70) * np.cos(Y / 90) + rng.normal(0, 0.05, X.shape), 0, 0.9)
    t.canopy[(np.abs(Y - 0.6 * X - 40) < 12)] = 0.1          # forest trail
    t.canopy = np.where(_blobs(spec, rng, 6, 20, 45, 1) > 0, 0.05, t.canopy)   # clearings
    lkp = np.array([120.0, 110.0])
    person = WorldObject("person", lkp + np.array([150.0, 130.0]), wander_speed=0.35, id=1)
    decoys = [WorldObject("decoy_rock", rng.uniform(40, 460, 2), id=10 + k) for k in range(6)] + \
             [WorldObject("decoy_animal", rng.uniform(40, 460, 2), wander_speed=0.6, id=20 + k) for k in range(3)]
    m = MissionConfig(objective="find_one", pattern="expanding", datum=tuple(lkp), subject_mobile=True,
                      subject_speed=0.35, rescuer_eta_s=240.0, lost_timeout_s=40.0)
    return Scenario("night_forest_hiker", "Missing hiker, night, mixed forest canopy", spec, t,
                    Conditions(night=True), [person] + decoys, m, np.array([20.0, 20.0, 0.0]),
                    PowerModel(capacity_wh=70.0), wind=lambda tt: np.array([2.5, 1.0]),
                    prior={"lkp": lkp.tolist(), "sigma": 160.0}, relief_drones=1,
                    notes="Subject keeps walking; contact can be lost under canopy -> re-acquire or hand off")


def urban_collapse_night(seed: int = 2) -> Scenario:
    rng = np.random.default_rng(seed)
    spec = GridSpec(0, 0, 300, 300, 10)
    t = Terrain.open(spec)
    X, Y = spec.centers()
    blocks = ((X % 60) > 15) & ((Y % 60) > 15)                # city blocks between streets
    t.building = np.where(blocks, 0.45, 0.0)
    rubble = _blobs(spec, rng, 4, 25, 40, 1) > 0
    t.building = np.where(rubble, 0.6, t.building)
    people = [WorldObject("person", rng.uniform(30, 270, 2), id=k + 1) for k in range(3)]
    vents = [WorldObject("hotspot", rng.uniform(20, 280, 2), id=30 + k) for k in range(6)]
    m = MissionConfig(objective="find_all", pattern="parallel", search_alt=35.0, confirm_alt=18.0, stop_pos=0.95)
    return Scenario("urban_collapse_night", "Collapsed city block at night (3 trapped people, hot vents)", spec, t,
                    Conditions(night=True), people + vents, m, np.array([5.0, 5.0, 0.0]),
                    PowerModel(capacity_wh=90.0), prior={"weights": (0.3 + rubble + 0.5 * blocks).astype(float)},
                    notes="Partial occlusion by structures; vents are thermal decoys")


def flood_rooftops(seed: int = 3) -> Scenario:
    rng = np.random.default_rng(seed)
    spec = GridSpec(0, 0, 400, 400, 10)
    t = Terrain.open(spec)
    roofs = np.zeros(spec.shape, bool)
    centers = rng.uniform(30, 370, (22, 2))
    X, Y = spec.centers()
    for c in centers:
        roofs |= (np.abs(X - c[0]) < 10) & (np.abs(Y - c[1]) < 8)
    t.water = ~roofs
    occupied = rng.choice(len(centers), 4, replace=False)
    people = [WorldObject("person", centers[k] + rng.uniform(-3, 3, 2), on_roof=True, id=i + 1)
              for i, k in enumerate(occupied)]
    debris = [WorldObject("decoy_animal", centers[k], id=40 + k) for k in rng.choice(len(centers), 3)]
    m = MissionConfig(objective="find_all", pattern="greedy", search_alt=45.0, stop_pos=0.95)
    return Scenario("flood_rooftops", "Flood, daytime rain: people on rooftops", spec, t,
                    Conditions(night=False, rain=0.6), people + debris, m, np.array([10.0, 10.0, 0.0]),
                    PowerModel(capacity_wh=90.0), wind=lambda tt: np.array([-4.0, 2.0]),
                    prior={"weights": np.where(roofs, 1.0, 0.0)},
                    notes="Prior only on rooftops; rain halves thermal contrast; stray animals as decoys")


def wildfire_edge(seed: int = 4) -> Scenario:
    rng = np.random.default_rng(seed)
    spec = GridSpec(0, 0, 400, 400, 10)
    t = Terrain.open(spec)
    X, Y = spec.centers()
    t.canopy = np.clip(0.35 + rng.normal(0, 0.1, X.shape), 0, 0.7)
    fire = np.array([[250, 0], [400, 0], [400, 400], [300, 400], [270, 220]], float)
    hot = [WorldObject("hotspot", np.array([rng.uniform(230, 270), rng.uniform(0, 400)]), id=50 + k) for k in range(10)]
    person = WorldObject("person", np.array([215.0, 260.0]), id=1)
    m = MissionConfig(objective="find_one", pattern="greedy", rescuer_eta_s=90.0)
    from matplotlib.path import Path as _P
    nof = _P(fire).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    t.nofly = nof
    return Scenario("wildfire_edge", "Wildfire edge in smoke: missing crew member, fire hotspots", spec, t,
                    Conditions(night=False, smoke=0.7), [person] + hot, m, np.array([10.0, 200.0, 0.0]),
                    PowerModel(capacity_wh=90.0), wind=lambda tt: np.array([5.0, 0.0]),
                    prior={"lkp": [180.0, 250.0], "sigma": 90.0}, nofly=[fire],
                    notes="Active fire is a no-fly zone; smoke blinds RGB; hotspots are decoys")


def highway_incident_night(seed: int = 5) -> Scenario:
    rng = np.random.default_rng(seed)
    spec = GridSpec(0, 0, 600, 120, 10)
    t = Terrain.open(spec)
    vehicles = [WorldObject("vehicle", np.array([rng.uniform(150, 450), rng.choice([45.0, 55.0, 65.0, 75.0])]), id=k + 1)
                for k in range(7)]
    people = [WorldObject("person", v.pos + rng.uniform(-8, 8, 2), id=20 + k) for k, v in enumerate(vehicles[:3])]
    m = MissionConfig(objective="count", target_kinds=("vehicle", "person"), pattern="parallel", search_alt=35.0,
                      confirm_alt=20.0, dedup_radius=5.0, stop_pos=0.97)
    return Scenario("highway_incident_night", "Highway pile-up at night: count vehicles, locate people", spec, t,
                    Conditions(night=True), vehicles + people, m, np.array([10.0, 10.0, 0.0]),
                    PowerModel(capacity_wh=90.0), prior={"weights": np.ones(spec.shape)},
                    notes="Anonymous counting for incident command; no vehicle identification")


def dock_return_rising_wind(seed: int = 6) -> Scenario:
    rng = np.random.default_rng(seed)
    spec = GridSpec(0, 0, 600, 600, 15)
    t = Terrain.open(spec)
    t.canopy = np.clip(rng.normal(0.2, 0.1, spec.shape), 0, 0.5)
    person = WorldObject("person", np.array([560.0, 540.0]), id=1)
    m = MissionConfig(objective="find_one", pattern="parallel", search_speed=10.0)
    # wind blows from the dock outward, so the return leg is upwind; ramps 2 -> 12 m/s
    wind = lambda tt: np.array([1.0, 1.0]) / np.sqrt(2) * min(2.0 + tt / 60.0, 12.0)  # noqa: E731
    return Scenario("dock_return_rising_wind", "Night search; headwind on the way home ramps 2 -> 12 m/s", spec, t,
                    Conditions(night=True), [person], m, np.array([0.0, 0.0, 0.0]), PowerModel(capacity_wh=60.0),
                    wind=wind, prior={"weights": np.ones(spec.shape)}, relief_drones=0,
                    notes="Return decision must account for the growing headwind")


def multi_drone_relay(seed: int = 7) -> Scenario:
    rng = np.random.default_rng(seed)
    spec = GridSpec(0, 0, 800, 800, 20)
    t = Terrain.open(spec)
    t.canopy = np.clip(rng.normal(0.3, 0.15, spec.shape), 0, 0.8)
    person = WorldObject("person", np.array([690.0, 660.0]), id=1)
    decoys = [WorldObject("decoy_rock", rng.uniform(50, 750, 2), id=10 + k) for k in range(5)]
    m = MissionConfig(objective="find_one", pattern="greedy", search_alt=45.0, search_speed=10.0, rescuer_eta_s=120)
    return Scenario("multi_drone_relay", "Large-area night search with battery relay between drones", spec, t,
                    Conditions(night=True), [person] + decoys, m, np.array([0.0, 0.0, 0.0]),
                    PowerModel(capacity_wh=40.0), prior={"lkp": [450.0, 450.0], "sigma": 250.0},
                    relief_drones=3, notes="Each drone hands its probability map to the next")


def cooperative_follow(seed: int = 8) -> Scenario:
    spec = GridSpec(0, 0, 500, 300, 10)
    walker = WorldObject("person", np.array([40.0, 40.0]), vel=np.array([1.2, 0.5]), id=1)
    return Scenario("cooperative_follow", "Follow a rescuer with an opt-in beacon; beacon drop-outs", spec,
                    Terrain.open(spec), Conditions(night=False), [walker], MissionConfig(), np.array([20.0, 20.0, 0.0]),
                    PowerModel(capacity_wh=90.0), follow=FollowConfig(), max_time_s=420.0,
                    beacon_dropouts=[(120.0, 8.0), (260.0, 40.0)],
                    notes="8 s drop-out: hold then resume. 40 s drop-out: hold, then return to dock (no search)")


ALL = [night_forest_hiker, urban_collapse_night, flood_rooftops, wildfire_edge, highway_incident_night,
       dock_return_rising_wind, multi_drone_relay, cooperative_follow]
