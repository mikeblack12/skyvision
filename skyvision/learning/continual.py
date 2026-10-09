"""Model promotion: golden-set regression gate, shadow-mode comparison and
staged rollout. Framework-agnostic (metrics are plain dicts).

A candidate model is promoted only if:
  1. on the frozen per-domain golden sets it improves the target domain and
     no other domain regresses by more than `max_regression` on its key metric;
  2. in shadow mode on real flights, flagged disagreements with the active
     model were judged in the candidate's favour at least `min_shadow_win`;
  3. it passes canary stages (5% -> 25% -> 100% of the fleet) without a
     safety-metric regression.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# metric name -> True if higher is better
KEY_METRICS = {
    "person_recall_30m": True,
    "mAP50": True,
    "depth_absrel": False,
    "mIoU": True,
    "wire_iou": True,
    "vio_drift_pct": False,
    "mission_success": True,
    "collisions_per_100km": False,
    "hazard_protected": True,        # material classifier: people / metal given their full clearance
    "false_hazard_rate": False,      # material classifier: harmless surfaces given extra clearance
}


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    deltas: dict = field(default_factory=dict)


def regression_gate(baseline: dict[str, dict[str, float]], candidate: dict[str, dict[str, float]],
                    target_domains: list[str], max_regression: float = 0.01,
                    safety_metrics=("person_recall_30m", "collisions_per_100km")) -> GateResult:
    """baseline/candidate: domain -> metric -> value (fractions, not percent,
    except where named *_pct). Safety metrics may not regress at all."""
    reasons, deltas = [], {}
    improved_target = False
    for dom, base_m in baseline.items():
        cand_m = candidate.get(dom)
        if cand_m is None:
            reasons.append(f"{dom}: candidate not evaluated")
            continue
        for metric, b in base_m.items():
            if metric not in KEY_METRICS or metric not in cand_m:
                continue
            c = cand_m[metric]
            higher_better = KEY_METRICS[metric]
            gain = (c - b) if higher_better else (b - c)
            deltas[(dom, metric)] = gain
            limit = 0.0 if metric in safety_metrics else max_regression
            if gain < -limit - 1e-12:
                reasons.append(f"{dom}/{metric} regressed by {-gain:.4f} (limit {limit})")
            if dom in target_domains and gain > 0:
                improved_target = True
    if not improved_target:
        reasons.append("no improvement on target domains")
    return GateResult(passed=not reasons, reasons=reasons, deltas=deltas)


@dataclass
class ShadowStats:
    disagreements: int = 0
    candidate_better: int = 0
    active_better: int = 0
    undecided: int = 0

    def record(self, verdict: str) -> None:
        self.disagreements += 1
        if verdict == "candidate":
            self.candidate_better += 1
        elif verdict == "active":
            self.active_better += 1
        else:
            self.undecided += 1

    def win_rate(self) -> float:
        decided = self.candidate_better + self.active_better
        return self.candidate_better / decided if decided else 0.0


def shadow_gate(stats: ShadowStats, min_disagreements: int = 50, min_shadow_win: float = 0.6) -> GateResult:
    if stats.disagreements < min_disagreements:
        return GateResult(False, [f"only {stats.disagreements} reviewed disagreements (< {min_disagreements})"])
    wr = stats.win_rate()
    if wr < min_shadow_win:
        return GateResult(False, [f"shadow win rate {wr:.2f} < {min_shadow_win}"])
    return GateResult(True)


class Stage(str, Enum):
    SHADOW = "shadow"
    CANARY_5 = "canary_5"
    CANARY_25 = "canary_25"
    FLEET = "fleet"
    ROLLED_BACK = "rolled_back"


class Rollout:
    ORDER = [Stage.SHADOW, Stage.CANARY_5, Stage.CANARY_25, Stage.FLEET]

    def __init__(self, version: str):
        self.version = version
        self.stage = Stage.SHADOW
        self.history: list[tuple[Stage, str]] = [(Stage.SHADOW, "created")]

    def advance(self, safety_ok: bool, note: str = "") -> Stage:
        if not safety_ok:
            self.stage = Stage.ROLLED_BACK
        elif self.stage in self.ORDER and self.stage != Stage.FLEET:
            self.stage = self.ORDER[self.ORDER.index(self.stage) + 1]
        self.history.append((self.stage, note))
        return self.stage
