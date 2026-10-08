"""Cooperative follow: accompany a subject who has opted in via a beacon
(rescuer, athlete, survey walker).

Rules enforced here, not left to configuration:
  * engages only while the beacon asserts consent; a "stop" from the beacon
    disengages immediately and the drone returns to dock;
  * keeps a horizontal standoff (never closer than `min_separation`);
  * if the beacon link drops, the drone holds position; if it is not back
    within `hold_timeout_s`, the drone returns to dock. It does not search
    for the subject or predict where they went.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BeaconMessage:
    stamp: float
    pos: np.ndarray            # [x, y] local ENU
    vel: np.ndarray            # [vx, vy]
    consent: bool = True       # subject-side opt-in / stop button


@dataclass
class FollowConfig:
    standoff: float = 15.0
    min_separation: float = 8.0
    alt_above: float = 20.0
    max_speed: float = 8.0
    link_timeout_s: float = 3.0
    hold_timeout_s: float = 20.0


class CooperativeFollow:
    def __init__(self, cfg: FollowConfig, dock: np.ndarray):
        self.cfg = cfg
        self.dock = np.asarray(dock, float)
        self.last: BeaconMessage | None = None
        self.state = "WAIT_CONSENT"
        self.hold_since: float | None = None
        self.hold_pos: np.ndarray | None = None
        self.events: list[tuple[float, str]] = []

    def on_beacon(self, msg: BeaconMessage) -> None:
        self.last = msg

    def step(self, t: float, pos: np.ndarray) -> dict:
        c = self.cfg
        fresh = self.last is not None and t - self.last.stamp <= c.link_timeout_s
        if self.state in ("RTD", "LANDED"):
            return self._rtd(t, pos)
        if fresh and not self.last.consent:
            self.events.append((t, "consent_withdrawn"))
            self.state = "RTD"
            return self._rtd(t, pos)
        if self.state == "WAIT_CONSENT":
            if fresh and self.last.consent:
                self.state = "FOLLOW"
                self.events.append((t, "follow_engaged"))
            else:
                return {"target": pos[:2], "alt": pos[2], "speed": 0.0, "state": self.state}
        if not fresh:
            if self.state != "HOLD":
                self.state, self.hold_since, self.hold_pos = "HOLD", t, pos[:2].copy()
                self.events.append((t, "beacon_lost_hold"))
            if t - self.hold_since > c.hold_timeout_s:
                self.events.append((t, "beacon_not_restored_rtd"))
                self.state = "RTD"
                return self._rtd(t, pos)
            return {"target": self.hold_pos, "alt": pos[2], "speed": 0.0, "state": self.state}
        if self.state == "HOLD":
            self.events.append((t, "beacon_restored"))
            self.state = "FOLLOW"
        b = self.last
        sp = float(np.linalg.norm(b.vel))
        back = -b.vel / sp if sp > 0.2 else (pos[:2] - b.pos) / max(np.linalg.norm(pos[:2] - b.pos), 1e-6)
        tgt = b.pos + back * c.standoff
        # never closer than min_separation
        if np.linalg.norm(tgt - b.pos) < c.min_separation:
            tgt = b.pos + back * c.min_separation
        return {"target": tgt, "alt": c.alt_above, "speed": c.max_speed, "state": self.state}

    def _rtd(self, t: float, pos: np.ndarray) -> dict:
        d = np.linalg.norm(self.dock[:2] - pos[:2])
        if d < 5 and pos[2] < 0.5:
            self.state = "LANDED"
        return {"target": self.dock[:2], "alt": 30.0 if d > 5 else 0.0, "speed": self.cfg.max_speed, "state": self.state}
