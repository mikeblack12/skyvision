"""SAR mission state machine.

    SEARCH ──candidate──► CONFIRM ──confirmed──► MARK_ORBIT ──rescuers on scene──► RTD ─► LANDED
      ▲   ◄──rejected────┘   │                    │  no sighting for lost_timeout
      │                      └─(find_all/count)──►│  (survivor walked under canopy)
      │                                           ▼
      └────────── reacquired ◄──────────── REACQUIRE ──timeout──► RTD + hand-off(last known)
    any state ──battery reserve / time limit──► RTD + hand-off package

* SEARCH flies a pattern (expanding square, sector, parallel track) or a
  probability-greedy route, applying Bayesian negative updates every look.
* CONFIRM descends over a candidate and runs an SPRT so sun-warmed rocks,
  animals and fire hotspots are rejected before anything is reported.
* MARK_ORBIT keeps a standoff orbit over a confirmed find to guide rescuers
  and refines its position; detections are anonymous.
* RTD is decided from live energy: distance to dock, current wind, reserve.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field

import numpy as np

from .battery import PercentDrainEstimator, PowerModel, ReturnPolicy
from .handoff import Find, HandoffPackage, find_from_dict, np_list
from .patterns import GreedyProbabilityPlanner, expanding_square, parallel_track, sector_search, track_spacing
from .probability import ProbabilityMap
from .sensing import FootprintSensor, SPRT, modality_pod, visibility


@dataclass
class MissionConfig:
    objective: str = "find_one"            # find_one | find_all | count
    target_kinds: tuple = ("person",)
    pattern: str = "greedy"                # greedy | expanding | sector | parallel
    datum: tuple | None = None             # last known point for expanding/sector
    search_alt: float = 55.0               # ~6 px on a person with a 640 px / 50 deg thermal core
    confirm_alt: float = 35.0               # ~10 px on a person: enough to confirm without a long descent
    transit_alt: float = 60.0
    orbit_alt: float = 30.0
    orbit_radius: float = 20.0
    search_speed: float = 8.0
    confirm_speed: float = 4.0
    subject_mobile: bool = False
    subject_speed: float = 0.3             # m/s, for the diffusion model
    lost_timeout_s: float = 45.0
    reacquire_timeout_s: float = 150.0
    rescuer_eta_s: float = 120.0
    max_mission_s: float = 1500.0
    dedup_radius: float = 12.0
    confirm_max_looks: int = 30
    confirm_pf: float = 0.08               # decoy-reported-as-target rate at confirm altitude
    stop_pos: float = 0.97                 # stop searching when cumulative POS reaches this (find_all/count)


@dataclass
class Event:
    t: float
    kind: str
    detail: dict = field(default_factory=dict)


class SarMission:
    def __init__(self, cfg: MissionConfig, pmap: ProbabilityMap, sensor: FootprintSensor, dock: np.ndarray,
                 drone_id: str = "drone-1", mission_id: str | None = None,
                 power: PowerModel | None = None, policy: ReturnPolicy | None = None, keepout=None):
        self.cfg = cfg
        self.pmap = pmap
        self.sensor = sensor
        self.dock = np.asarray(dock, float)
        self.drone_id = drone_id
        self.mission_id = mission_id or uuid.uuid4().hex[:8]
        self.power = power or PowerModel()
        self.policy = policy or ReturnPolicy(cruise_airspeed=cfg.search_speed)
        self.drain = PercentDrainEstimator()
        self.keepout = keepout
        self._keepout_grid = None
        self.state = "SEARCH"
        self.queue: list[np.ndarray] = []
        self.finds: list[Find] = []
        self.rejected: list[tuple[np.ndarray, str]] = []   # (position, kind)
        self.candidate: dict | None = None
        self.sprt: SPRT | None = None
        self.events: list[Event] = []
        self.t0: float | None = None
        self.focus: Find | None = None      # find being orbited / re-acquired
        self.state_since = 0.0
        self.orbit_theta = 0.0
        self.rtd_reason: str | None = None
        self.handoff: HandoffPackage | None = None
        self.pattern_used = False
        self.resume_state = "SEARCH"
        self.confirm_time = 0.0
        r = sensor.footprint_radius(cfg.search_alt)
        self.sweep_width = 2 * r * 0.8
        self.planner = GreedyProbabilityPlanner(footprint_radius=r)
        self._pod_nominal = None

    # ------------------------------------------------------------- helpers
    def log(self, t: float, event: str, **detail) -> None:
        self.events.append(Event(round(t, 2), event, detail))

    def _set_state(self, t: float, s: str, **detail) -> None:
        if s != self.state:
            self.log(t, f"state:{self.state}->{s}", **detail)
            self.state = s
            self.state_since = t

    def _pod_nominal_grid(self) -> np.ndarray:
        """POD of a nadir look from search altitude for every cell (visibility
        only); used by the greedy planner to value candidate points."""
        if self._pod_nominal is None:
            th0, rgb0 = modality_pod(self.cfg.search_alt, self.sensor.cond, self.cfg.target_kinds[0])
            vth, vrgb = visibility(self.sensor.terrain.canopy, self.sensor.terrain.building)
            self._pod_nominal = 1 - (1 - th0 * vth) * (1 - rgb0 * vrgb)
        return self._pod_nominal

    def _keepout_cached(self, p: np.ndarray) -> bool:
        """Keep-out test via a per-cell grid computed once (keepout() can be slow)."""
        if self.keepout is None:
            return False
        if self._keepout_grid is None:
            X, Y = self.pmap.spec.centers()
            self._keepout_grid = np.array([[self.keepout(np.array([X[i, j], Y[i, j]]))
                                            for j in range(X.shape[1])] for i in range(X.shape[0])])
        i, j = self.pmap.spec.to_cell(p)
        return bool(self._keepout_grid[i, j])

    def _near(self, p: np.ndarray, pts, r: float) -> bool:
        return any(np.linalg.norm(p[:2] - np.asarray(q)[:2]) < r for q in pts)

    def _plan_search_points(self, pos: np.ndarray) -> None:
        c = self.cfg
        if not self.pattern_used and c.pattern != "greedy":
            S = track_spacing(self.sweep_width)
            datum = np.asarray(c.datum if c.datum is not None else pos[:2], float)
            if c.pattern == "expanding":
                pts = expanding_square(datum, S, 16)
            elif c.pattern == "sector":
                pts = sector_search(datum, radius=3 * S)
            else:
                s = self.pmap.spec
                pts = parallel_track(s.x0, s.y0, s.width, s.height, S)
            self.queue = [p for p in pts if self.pmap.spec.contains(p) and not (self.keepout and self.keepout(p))]
            self.pattern_used = True
            return
        nxt = self.planner.next_point(self.pmap, pos, self._pod_nominal_grid(), self._keepout_cached)
        self.queue = [nxt]

    # ---------------------------------------------------------------- look
    def _process_look(self, t: float, pos: np.ndarray, alt: float, dets: list[dict]) -> None:
        kinds = self.cfg.target_kinds
        relevant = [d for d in dets if d["kind"] in kinds]
        if self.state in ("SEARCH", "REACQUIRE"):
            # duplicates are judged per kind: a person standing next to a
            # confirmed vehicle is a new find, not the vehicle again
            fresh = [d for d in relevant
                     if not self._near(d["pos"], [f.pos for f in self.finds
                                                  if f.status == "confirmed" and f.kind == d["kind"]], self.cfg.dedup_radius)
                     and not self._near(d["pos"], [p for p, k in self.rejected if k == d["kind"]], self.cfg.dedup_radius)]
            if self.state == "REACQUIRE" and self.focus is not None:
                age = t - self.focus.last_seen
                reach = 15.0 + self.cfg.subject_speed * age * 1.5
                near_lkp = [d for d in relevant if np.linalg.norm(d["pos"] - np.asarray(self.focus.pos)) < reach]
                fresh = near_lkp or fresh
            if fresh:
                d = min(fresh, key=lambda d: np.linalg.norm(d["pos"] - pos[:2]))
                prior = 0.8 if self.state == "REACQUIRE" else 0.5
                self.candidate = {"pos": d["pos"].copy(), "kind": d["kind"], "n": 1, "sigma": d["sigma"]}
                self.sprt = SPRT(prior=prior)
                self.resume_state = self.state
                self._set_state(t, "CONFIRM", at=np_list(d["pos"]), kind=d["kind"])
                return
            if alt >= self.cfg.search_alt * 0.6:
                self.pmap.negative_update(self.sensor.pod_grid(pos, alt, kinds[0]))

    # ---------------------------------------------------------------- step
    def step(self, t: float, pos: np.ndarray, dets: list[dict], wind: np.ndarray, battery: dict, dt: float) -> dict:
        """pos: [x, y, z]; battery: {"wh": ..} (power model) or {"pct": ..} (telemetry).
        Returns a guidance command {target:[x,y], alt, speed, state}."""
        if self.t0 is None:
            self.t0 = t
            self.log(t, "launch", drone=self.drone_id)
        c = self.cfg
        if c.subject_mobile and self.state not in ("RTD", "LANDED"):
            self.pmap.diffuse(dt, c.subject_speed)

        # ---- return-to-dock decision (every state except the return itself)
        if self.state not in ("RTD", "LANDED"):
            if "wh" in battery:
                go, margin = self.policy.should_return_wh(battery["wh"], pos, self.dock, wind, self.power)
            else:
                self.drain.add(t, battery["pct"])
                go, margin = self.drain.should_return(battery["pct"], self.policy.time_home(pos, self.dock, wind),
                                                      self.policy)
            if go:
                self._begin_rtd(t, "battery", margin=round(float(margin), 2))
            elif t - self.t0 > c.max_mission_s:
                self._begin_rtd(t, "time_limit")

        s = self.state
        if s in ("SEARCH", "REACQUIRE"):
            self._process_look(t, pos, pos[2], dets)
            if self.state == "CONFIRM":
                return self.step(t, pos, [], wind, battery, 0.0)
            if s == "REACQUIRE" and t - self.state_since > c.reacquire_timeout_s:
                # local re-acquisition failed: keep searching (the probability
                # map is centred on the last known position and diffusing with
                # the subject's walking speed) until energy forces a hand-off,
                # which then carries the last known position to the relief drone
                self.focus.status = "lost_contact"
                self.log(t, "reacquire_widened", last_known=self.focus.pos)
                self.queue = []
                self._set_state(t, "SEARCH")
            if c.objective in ("find_all", "count") and self.pmap.pos_cum >= c.stop_pos and s == "SEARCH":
                self.log(t, "search_complete", pos_cum=round(self.pmap.pos_cum, 3))
                self._begin_rtd(t, "complete")
                return self._cmd_rtd(t, pos)
            if not self.queue or np.linalg.norm(self.queue[0] - pos[:2]) < 4.0:
                if self.queue:
                    self.queue.pop(0)
                if not self.queue:
                    self._plan_search_points(pos)
            alt = c.confirm_alt if s == "REACQUIRE" else c.search_alt
            return {"target": self.queue[0], "alt": alt, "speed": c.search_speed, "state": self.state}

        if s == "CONFIRM":
            cand = self.candidate
            close = np.linalg.norm(cand["pos"] - pos[:2]) < 6.0 and abs(pos[2] - c.confirm_alt) < 3.0
            if close and dets is not None and dt > 0:
                gate = 3 * cand["sigma"] + 6.0
                hits = [d for d in dets if d["kind"] == cand["kind"] and np.linalg.norm(d["pos"] - cand["pos"]) < gate]
                pd = self.sensor.pod_point(pos, pos[2], cand["pos"], cand["kind"])
                verdict = self.sprt.update(bool(hits), pd, c.confirm_pf)
                if hits:   # refine the position estimate
                    m = np.mean([h["pos"] for h in hits], axis=0)
                    cand["n"] += 1
                    cand["pos"] = cand["pos"] + (m - cand["pos"]) / cand["n"]
                    cand["sigma"] = max(1.0, hits[0]["sigma"] / np.sqrt(cand["n"]))
                if verdict == "confirmed":
                    self._on_confirmed(t)
                elif verdict == "rejected" or self.sprt.looks >= c.confirm_max_looks:
                    self.rejected.append((cand["pos"].copy(), cand["kind"]))
                    self.log(t, "candidate_rejected", at=np_list(cand["pos"]), looks=self.sprt.looks,
                             posterior=round(self.sprt.posterior, 3))
                    self.candidate = None
                    self._set_state(t, self.resume_state)
            return {"target": cand["pos"] if self.candidate else pos[:2], "alt": c.confirm_alt,
                    "speed": c.confirm_speed, "state": self.state}

        if s == "MARK_ORBIT":
            f = self.focus
            gate = 10.0 + c.subject_speed * (t - f.last_seen) * 2
            hits = [d for d in dets if d["kind"] == f.kind and np.linalg.norm(d["pos"] - np.asarray(f.pos)) < gate]
            if hits:
                m = np.mean([h["pos"] for h in hits], axis=0)
                f.pos = np_list(0.7 * np.asarray(f.pos) + 0.3 * m)
                f.last_seen = t
            if t - f.last_seen > c.lost_timeout_s and c.subject_mobile:
                self.log(t, "contact_lost", last_known=f.pos, age_s=round(t - f.last_seen, 1))
                f.status = "lost_contact"
                self.pmap.reseed_around(np.asarray(f.pos), sigma=15.0)
                S = track_spacing(2 * self.sensor.footprint_radius(c.confirm_alt) * 0.8)
                self.queue = [p for p in expanding_square(np.asarray(f.pos), S, 12) if self.pmap.spec.contains(p)]
                self._set_state(t, "REACQUIRE")
                return {"target": self.queue[0], "alt": c.confirm_alt, "speed": c.search_speed, "state": self.state}
            if t - self.confirm_time >= c.rescuer_eta_s:
                self.log(t, "rescuers_on_scene", at=f.pos)
                self._begin_rtd(t, "complete")
                return self._cmd_rtd(t, pos)
            self.orbit_theta += (c.confirm_speed / c.orbit_radius) * dt
            tgt = np.asarray(f.pos) + c.orbit_radius * np.array([np.cos(self.orbit_theta), np.sin(self.orbit_theta)])
            return {"target": tgt, "alt": c.orbit_alt, "speed": c.confirm_speed, "state": self.state}

        if s == "RTD":
            return self._cmd_rtd(t, pos)
        return {"target": pos[:2], "alt": 0.0, "speed": 0.0, "state": self.state}

    # ------------------------------------------------------------ transitions
    def _on_confirmed(self, t: float) -> None:
        cand = self.candidate
        mobile = self.cfg.subject_mobile and cand["kind"] == "person"
        if self.resume_state == "REACQUIRE" and self.focus is not None:
            self.focus.pos, self.focus.status, self.focus.last_seen = np_list(cand["pos"]), "confirmed", t
            self.log(t, "reacquired", at=self.focus.pos)
            self.confirm_time = t
            self.candidate = None
            self._set_state(t, "MARK_ORBIT")
            return
        f = Find(cand["kind"], np_list(cand["pos"]), float(cand["sigma"]), "confirmed", t, mobile,
                 round(self.sprt.posterior, 4))
        self.finds.append(f)
        self.log(t, "confirmed", kind=f.kind, at=f.pos, sigma=round(f.sigma, 2), looks=self.sprt.looks)
        self.candidate = None
        if self.cfg.objective == "find_one":
            self.focus = f
            self.confirm_time = t
            self._set_state(t, "MARK_ORBIT")
        else:
            self._set_state(t, "SEARCH")

    def _begin_rtd(self, t: float, reason: str, **detail) -> None:
        if self.state in ("RTD", "LANDED"):
            return
        self.rtd_reason = reason
        lk = None
        lk_age = 0.0
        if self.focus is not None and self.focus.status in ("lost_contact", "confirmed") and self.focus.mobile:
            lk, lk_age = self.focus.pos, t - self.focus.last_seen
        finds = [asdict(f) for f in self.finds]
        if self.candidate is not None:
            finds.append(asdict(Find(self.candidate["kind"], np_list(self.candidate["pos"]),
                                     float(self.candidate["sigma"]), "candidate", t)))
        self.handoff = HandoffPackage(self.mission_id, self.drone_id, reason, time.time(), self.pmap.to_dict(),
                                      finds, lk, round(lk_age, 1), float(np.mean(self.pmap.effort > 0.3)),
                                      np_list(self.dock))
        self.log(t, "rtd", reason=reason, **detail)
        self._set_state(t, "RTD")

    def _cmd_rtd(self, t: float, pos: np.ndarray) -> dict:
        d = float(np.linalg.norm(self.dock[:2] - pos[:2]))
        alt = self.cfg.transit_alt if d > 5.0 else 0.0
        if d <= 5.0 and pos[2] < 0.5 and self.state != "LANDED":
            self.state = "LANDED"
            self.log(t, "landed_on_dock")
        return {"target": self.dock[:2], "alt": alt, "speed": self.cfg.search_speed, "state": self.state}

    # --------------------------------------------------------------- relief
    @staticmethod
    def resume_from(pkg: HandoffPackage, cfg: MissionConfig, sensor: FootprintSensor, dock: np.ndarray,
                    drone_id: str, **kw) -> "SarMission":
        """Relief drone: continue the same mission from a hand-off package."""
        m = SarMission(cfg, ProbabilityMap.from_dict(pkg.pmap), sensor, dock, drone_id, pkg.mission_id, **kw)
        m.finds = [find_from_dict(f) for f in pkg.finds if f["status"] in ("confirmed", "lost_contact")]
        m.pattern_used = True        # the prior drone already flew the opening pattern
        cands = [f for f in pkg.finds if f["status"] == "candidate"]
        if pkg.last_known is not None:
            m.focus = next((f for f in m.finds if f.pos == pkg.last_known), None) or \
                Find("person", pkg.last_known, 10.0, "lost_contact", -pkg.last_known_age_s, True)
            m.focus.last_seen = -pkg.last_known_age_s
            sigma = 15.0 + cfg.subject_speed * pkg.last_known_age_s
            m.pmap.reseed_around(np.asarray(pkg.last_known), sigma)
            S = track_spacing(2 * sensor.footprint_radius(cfg.confirm_alt) * 0.8)
            m.queue = [p for p in expanding_square(np.asarray(pkg.last_known), S, 14) if m.pmap.spec.contains(p)]
            m.state = "REACQUIRE"
            m.log(0.0, "resume_reacquire", last_known=pkg.last_known, age_s=pkg.last_known_age_s)
        elif cands:
            m.queue = [np.asarray(cands[0]["pos"], float)]
            m.log(0.0, "resume_candidate", at=cands[0]["pos"])
        else:
            m.log(0.0, "resume_search", pos_cum=round(m.pmap.pos_cum, 3))
        return m
