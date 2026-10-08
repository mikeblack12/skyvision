"""Domain-stratified reservoir replay buffer.

Keeps a bounded, uniformly-sampled reservoir per domain (indoor, urban,
forest, night, smoke, rain, each deployment region ...) so every continual
update mixes new data with old domains in fixed proportions.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Hashable


class StratifiedReservoir:
    def __init__(self, capacity_per_domain: int = 5000, seed: int = 0):
        self.cap = capacity_per_domain
        self.items: dict[Hashable, list[Any]] = defaultdict(list)
        self.seen: dict[Hashable, int] = defaultdict(int)
        self.rng = random.Random(seed)

    def add(self, domain: Hashable, item: Any) -> None:
        self.seen[domain] += 1
        bucket = self.items[domain]
        if len(bucket) < self.cap:
            bucket.append(item)
            return
        j = self.rng.randrange(self.seen[domain])   # Algorithm R
        if j < self.cap:
            bucket[j] = item

    def domains(self) -> list[Hashable]:
        return list(self.items)

    def sample(self, n: int, weights: dict[Hashable, float] | None = None) -> list[tuple[Hashable, Any]]:
        """Sample n items; by default equal weight per domain regardless of size."""
        doms = [d for d in self.items if self.items[d]]
        if not doms:
            return []
        w = [1.0 if weights is None else weights.get(d, 0.0) for d in doms]
        out = []
        for _ in range(n):
            d = self.rng.choices(doms, weights=w)[0]
            out.append((d, self.rng.choice(self.items[d])))
        return out

    def __len__(self) -> int:
        return sum(len(v) for v in self.items.values())
