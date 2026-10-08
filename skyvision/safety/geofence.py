"""Geofences and no-fly zones as polygonal prisms in the local ENU frame.

* keep-in fence: the vehicle must stay inside
* no-fly zones: the vehicle must stay outside
The allowed region is shrunk by k-sigma of the current horizontal position
uncertainty plus the stopping distance at current speed, so in GPS-denied
flight the usable area contracts as VIO drift grows.

Zone files are JSON signed with HMAC-SHA256 and carry an expiry; the vehicle
refuses to arm with stale or unsigned data. (Use an asymmetric signature,
e.g. Ed25519, when the signing key must not live on the vehicle.)
The same zones must also be uploaded to the flight controller's native fence
as an independent layer.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass

import numpy as np

from .cbf import HalfPlane


@dataclass
class Zone:
    name: str
    polygon: np.ndarray        # (N,2) ENU vertices, any orientation
    z_min: float
    z_max: float
    keep_in: bool              # True = fence (stay inside), False = no-fly (stay outside)


def point_in_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = pt[0], pt[1]
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                inside = not inside
    return inside


def nearest_edge(pt: np.ndarray, poly: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Distance to polygon boundary, closest point, and unit normal pointing
    from the boundary toward `pt` (2D)."""
    best_d, best_q = np.inf, None
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        t = np.clip(np.dot(pt[:2] - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        q = a + t * ab
        d = np.linalg.norm(pt[:2] - q)
        if d < best_d:
            best_d, best_q = d, q
    diff = pt[:2] - best_q
    n = diff / best_d if best_d > 1e-9 else np.array([1.0, 0.0])
    return float(best_d), best_q, n


class Geofence:
    def __init__(self, zones: list[Zone], sigma_k: float = 3.0):
        self.zones = zones
        self.sigma_k = sigma_k

    def signed_margin(self, p: np.ndarray, zone: Zone) -> float:
        """Positive when `p` is on the allowed side, magnitude = distance to the
        nearest boundary (horizontal or vertical)."""
        d_xy, _, _ = nearest_edge(p, zone.polygon)
        inside_xy = point_in_polygon(p, zone.polygon)
        inside_z = zone.z_min <= p[2] <= zone.z_max
        if zone.keep_in:
            if inside_xy and inside_z:
                return min(d_xy, p[2] - zone.z_min, zone.z_max - p[2])
            return -max(d_xy if not inside_xy else 0.0,
                        (zone.z_min - p[2]) if p[2] < zone.z_min else (p[2] - zone.z_max) if p[2] > zone.z_max else 0.0)
        # no-fly zone
        if inside_xy and inside_z:
            return -min(d_xy, p[2] - zone.z_min, zone.z_max - p[2])
        if inside_xy:   # above or below the NFZ band
            return min(abs(p[2] - zone.z_min), abs(p[2] - zone.z_max))
        return d_xy

    def required_buffer(self, sigma_xy: float, speed: float, a_max: float, latency: float) -> float:
        return self.sigma_k * sigma_xy + speed * latency + speed * speed / (2 * a_max)

    def check(self, p: np.ndarray, sigma_xy: float, speed: float, a_max: float = 6.0,
              latency: float = 0.1) -> tuple[bool, float, str]:
        """(allowed, worst margin minus buffer, zone name)."""
        buf = self.required_buffer(sigma_xy, speed, a_max, latency)
        worst, worst_name = np.inf, ""
        for z in self.zones:
            m = self.signed_margin(p, z) - buf
            if m < worst:
                worst, worst_name = m, z.name
        return worst >= 0, float(worst), worst_name

    def constraints(self, p: np.ndarray, sigma_xy: float, gamma: float = 1.0,
                    influence: float = 30.0) -> list[HalfPlane]:
        """Velocity half-planes for the CBF filter: approach speed toward a
        boundary <= gamma * (margin - k sigma)."""
        cons = []
        pad = self.sigma_k * sigma_xy
        for z in self.zones:
            d_xy, _, n_xy = nearest_edge(p, z.polygon)
            inside_xy = point_in_polygon(p, z.polygon)
            # n_xy points from the boundary toward p. Moving along +n_xy
            # increases the margin when p is on the allowed side, so:
            on_allowed_side = inside_xy == z.keep_in
            safe_dir = n_xy if on_allowed_side else -n_xy
            h_xy = (d_xy if on_allowed_side else -d_xy) - pad
            in_band = (z.z_min - pad) <= p[2] <= (z.z_max + pad)
            if d_xy < influence and (z.keep_in or in_band):
                a = np.array([-safe_dir[0], -safe_dir[1], 0.0])
                cons.append(HalfPlane(a, gamma * max(h_xy, -1.0), f"fence_xy:{z.name}"))
            if z.keep_in:
                cons.append(HalfPlane(np.array([0.0, 0.0, 1.0]), gamma * (z.z_max - p[2]), f"ceiling:{z.name}"))
                cons.append(HalfPlane(np.array([0.0, 0.0, -1.0]), gamma * (p[2] - z.z_min), f"floor:{z.name}"))
        return cons


# ----------------------------------------------------------- signed zone files
def sign_zones(payload: dict, key: bytes) -> dict:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {"payload": payload, "hmac_sha256": hmac.new(key, body, hashlib.sha256).hexdigest()}


def load_signed_zones(doc: dict, key: bytes, now: float | None = None) -> list[Zone]:
    """Verify signature and expiry, then build zones. Raises ValueError."""
    payload = doc.get("payload")
    sig = doc.get("hmac_sha256", "")
    if payload is None:
        raise ValueError("zone file has no payload")
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    if not hmac.compare_digest(hmac.new(key, body, hashlib.sha256).hexdigest(), sig):
        raise ValueError("zone file signature invalid: refusing to arm")
    now = time.time() if now is None else now
    if now > float(payload.get("expires_unix", 0)):
        raise ValueError("zone file expired: refusing to arm")
    zones = []
    for z in payload["zones"]:
        zones.append(Zone(z["name"], np.asarray(z["polygon_enu"], float), float(z["z_min"]),
                          float(z["z_max"]), bool(z["keep_in"])))
    return zones
