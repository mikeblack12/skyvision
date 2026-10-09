"""Thermal teacher at an unfamiliar site (red laterite soil, terracotta brick).

    python sim/teach_site.py --teach-flights 3 --eval-seeds 100,101,102,103,104

1. Fly the site `teach-flights` times by day; the thermal teacher labels the
   colour/NIR pixels from temperature patterns and geometry.
2. After each flight: refit the classifier (replay + site samples) and run
   the promotion gate (hazard protection may not drop; the site must improve).
3. Fly held-out layouts of the site with the original and the promoted
   classifier (both with temperature patterns) and compare per object.
Also re-checks the default (training-like) site for regressions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from material_pass import run, summarise  # noqa: E402
from skyvision.learning.thermal_teacher import ThermalTeacher, promote  # noqa: E402
from skyvision.perception import materials as M  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teach-flights", type=int, default=3)
    p.add_argument("--eval-seeds", default="100,101,102")
    p.add_argument("--default-seeds", default="200,201")
    p.add_argument("--out")
    a = p.parse_args(argv)
    base = M.default_classifier()
    active = base
    cand = None
    teacher = ThermalTeacher()
    log = {"gates": []}
    for k in range(a.teach_flights):
        cond = "day" if k % 2 == 0 else "overcast"
        run(cond, 50 + k, active, modes=("patterns",), site="red_clay", teacher=teacher)
        cand, held = teacher.candidate(base)
        gate, mb, mc_ = promote(active, cand, held)
        entry = {"flight": k + 1, "conditions": cond, "samples": teacher.counts(),
                 "objects_labelled": {M.NAMES[c]: n for c, n in teacher.labelled_objects.items()},
                 "passed": gate.passed, "reasons": gate.reasons, "active": mb, "candidate": mc_}
        print(json.dumps(entry), flush=True)
        log["gates"].append(entry)
        if gate.passed:
            active = cand
    # fly held-out layouts with the original classifier and with the last candidate, whether or not the
    # gate promoted it, so the trade-off the gate judged is visible in flight too
    after = active if active is not base else cand
    log["promoted"] = active is not base
    res = []
    for site, seeds in (("red_clay", a.eval_seeds), ("default", a.default_seeds)):
        for sd in [int(s) for s in seeds.split(",")]:
            for cond in ("day", "overcast"):
                rb = run(cond, sd, base, modes=("patterns",), site=site)
                ra = run(cond, sd, after, modes=("patterns",), site=site)
                for ob, oa in zip(rb["objects"], ra["objects"]):
                    ob["before"], ob["after"] = ob.pop("patterns"), oa["patterns"]
                rb["conditions"] = f"{site}/{cond}"
                res.append(rb)
                print(json.dumps({"site": site, "seed": sd, "conditions": cond}), flush=True)
    log["flights"] = res
    if a.out:
        Path(a.out).write_text(json.dumps(log, default=str))
    log["summary"] = summarise(res)
    print("promoted:", log["promoted"])
    print(json.dumps(log["summary"], indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(log, default=str))


if __name__ == "__main__":
    main()
