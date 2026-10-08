"""Hand-off package from a returning drone to its relief.

Carries search state only: the probability map, cumulative POS, confirmed
finds and unconfirmed candidates (positions + uncertainty), the last known
position of a mobile subject if contact was lost, and why the drone left.
It carries no imagery or appearance features. Signed with HMAC-SHA256 so a
relief drone rejects corrupted or tampered packages.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

ALLOWED_FIND_KEYS = {"kind", "pos", "sigma", "status", "last_seen", "mobile", "posterior"}


@dataclass
class Find:
    kind: str                     # "person" | "vehicle"  (anonymous)
    pos: list                     # [x, y] local ENU metres
    sigma: float                  # 1-sigma position uncertainty (m)
    status: str                   # confirmed | candidate | lost_contact | rejected
    last_seen: float
    mobile: bool = False
    posterior: float = 0.0


@dataclass
class HandoffPackage:
    mission_id: str
    from_drone: str
    reason: str                   # battery | time_limit | lost_contact | complete
    created: float
    pmap: dict
    finds: list = field(default_factory=list)
    last_known: list | None = None        # [x, y] of a lost mobile subject
    last_known_age_s: float = 0.0
    searched_fraction: float = 0.0
    dock: list | None = None

    def to_signed_json(self, key: bytes) -> str:
        body = asdict(self)
        for f in body["finds"]:
            extra = set(f) - ALLOWED_FIND_KEYS
            if extra:
                raise ValueError(f"hand-off finds may not carry {extra}")
        raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
        sig = hmac.new(key, raw.encode(), hashlib.sha256).hexdigest()
        return json.dumps({"body": body, "hmac_sha256": sig})

    @staticmethod
    def from_signed_json(text: str, key: bytes, max_age_s: float = 3600.0, now: float | None = None) -> "HandoffPackage":
        doc = json.loads(text)
        raw = json.dumps(doc["body"], sort_keys=True, separators=(",", ":"))
        if not hmac.compare_digest(hmac.new(key, raw.encode(), hashlib.sha256).hexdigest(), doc["hmac_sha256"]):
            raise ValueError("hand-off signature invalid")
        b = doc["body"]
        now = time.time() if now is None else now
        if now - b["created"] > max_age_s:
            raise ValueError("hand-off package too old")
        return HandoffPackage(**b)


def find_from_dict(d: dict) -> Find:
    return Find(**{k: d[k] for k in ALLOWED_FIND_KEYS if k in d})


def np_list(v) -> list:
    return [float(x) for x in np.asarray(v).ravel()]
