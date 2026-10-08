"""Ring-buffer event logger.

Keeps the last `window_s` seconds of every stream in memory. When a trigger
fires (CBF intervention, integrity downgrade, operator takeover, detector
disagreement ...) the window around it is persisted to disk with its
trigger names and priority, for the off-device learning loop.
"""
from __future__ import annotations

import json
import pickle
import time
from collections import deque
from pathlib import Path
from typing import Any

from ..learning.active import priority


class EventLogger:
    def __init__(self, out_dir: str | Path, window_s: float = 60.0, post_s: float = 5.0,
                 min_priority: int = 30, max_events: int = 1000):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.window_s = window_s
        self.post_s = post_s
        self.min_priority = min_priority
        self.max_events = max_events
        self.streams: dict[str, deque[tuple[float, Any]]] = {}
        self._pending: list[dict] = []
        self.written: list[Path] = []

    def record(self, stream: str, stamp: float, data: Any) -> None:
        q = self.streams.setdefault(stream, deque())
        q.append((stamp, data))
        while q and stamp - q[0][0] > self.window_s:
            q.popleft()
        self._flush_due(stamp)

    def trigger(self, stamp: float, triggers: list[str], meta: dict | None = None) -> bool:
        p = priority(triggers)
        if p < self.min_priority or len(self.written) >= self.max_events:
            return False
        self._pending.append({"stamp": stamp, "triggers": triggers, "priority": p, "meta": meta or {}})
        return True

    def _flush_due(self, now: float) -> None:
        due = [e for e in self._pending if now - e["stamp"] >= self.post_s]
        for e in due:
            self._pending.remove(e)
            self._write(e)

    def flush(self) -> None:
        for e in list(self._pending):
            self._write(e)
        self._pending.clear()

    def _write(self, event: dict) -> None:
        t0 = event["stamp"] - self.window_s
        t1 = event["stamp"] + self.post_s
        snap = {k: [(t, d) for t, d in q if t0 <= t <= t1] for k, q in self.streams.items()}
        name = f"event_{event['stamp']:.3f}_p{event['priority']}"
        with open(self.out / f"{name}.pkl", "wb") as fh:
            pickle.dump({"event": event, "streams": snap}, fh)
        (self.out / f"{name}.json").write_text(json.dumps({**event, "written_unix": time.time(),
                                                           "streams": list(snap)}))
        self.written.append(self.out / f"{name}.pkl")
