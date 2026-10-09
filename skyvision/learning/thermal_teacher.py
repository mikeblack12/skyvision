"""Thermal teacher: the temperature camera labels what the colour cameras see.

In a new place the colour / NIR look of ordinary things can be unlike
anything in the training data (red laterite soil, terracotta brick). The
spectral classifier is then unsure, and an unsure surface gets a hazard's
clearance: safe, but the drone detours around harmless walls and pillars.

Temperature patterns do not depend on colour. An object whose heat clearly
comes from the sun (no internal heat, matte surface) is not a person and not
bare metal, whatever its colour. Ground is ground by geometry. So:

  * ground-band pixels            -> labelled soil (geometry teacher)
  * objects the temperature pattern ALONE calls a passive sun-heated
    surface (hazard probability <= `max_hazard_prob`, enough pixels)
                                  -> labelled with the most likely NON-hazard
                                     class from spectral + thermal together
  * objects the temperature pattern alone calls a person or bare metal with
    confidence >= `min_conf`      -> labelled as that (local clothing, local
                                     poles)

Only daytime frames with clear or overcast sky are used (at dusk and at
night temperature patterns are weak, see README). After a flight the
classifier is extended with these site
samples (new mixture components are added, the old ones are kept, so nothing
already learned is overwritten) and the candidate is promoted only
through the regression gate in learning.continual: hazard protection on the
generic validation set may not drop at all, and the site must improve.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..perception import materials as M
from ..perception.thermal_patterns import thermal_veto
from .continual import GateResult, regression_gate


@dataclass
class ThermalTeacher:
    min_conf: float = 0.97
    max_hazard_prob: float = 0.01
    min_object_pixels: float = 40.0
    per_class_cap: int = 4000
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    samples: dict = field(default_factory=lambda: {c: [] for c in range(len(M.MATERIALS))})
    labelled_objects: dict = field(default_factory=dict)     # class -> number of object-frames used

    def observe(self, mm, points: np.ndarray, X: np.ndarray, valid: np.ndarray, spectral_post: np.ndarray,
                time_of_day: str) -> None:
        """One frame: `mm` is the MaterialMap with temperature patterns; X/valid
        the corrected spectral features of `points`; spectral_post computed
        WITHOUT the thermal channel."""
        if time_of_day != "day" or mm.patterns is None or mm.context.sun_strength < 0.5:
            return
        full = valid.all(1)
        if mm.ground_z is not None:
            g = full & (points[:, 2] < mm.ground_z + mm.ground_band)
            self._add(M.INDEX["soil"], X[g])
        P_th = mm.patterns.thermal_posterior(mm.classifier.priors)
        if P_th is None:
            return
        keys = np.floor(points[:, :2] / mm.patterns.cell).astype(np.int64)
        oid = mm.patterns.object_ids(keys)
        above = points[:, 2] >= (mm.ground_z if mm.ground_z is not None else -np.inf) + mm.ground_band
        for j in np.unique(oid[(oid >= 0) & above & full]):
            if mm.patterns._obj_n[j] < self.min_object_pixels:
                continue
            sel = (oid == j) & above & full
            pt = P_th[j]
            p_haz = float(pt[M.HAZARD].sum())
            if p_haz <= self.max_hazard_prob:
                comb = np.log(np.clip(spectral_post[sel].mean(0), 1e-12, 1)) + np.log(np.clip(pt, 1e-12, 1))
                comb[M.HAZARD] = -np.inf
                label = int(np.argmax(comb))
            elif pt.max() >= self.min_conf and M.HAZARD[int(np.argmax(pt))]:
                label = int(np.argmax(pt))
            else:
                continue
            self._add(label, X[sel])
            self.labelled_objects[label] = self.labelled_objects.get(label, 0) + 1

    def _add(self, c: int, rows: np.ndarray) -> None:
        if not len(rows):
            return
        buf = self.samples[c]
        buf.extend(rows.tolist())
        if len(buf) > self.per_class_cap:          # reservoir-style thinning
            keep = self.rng.choice(len(buf), self.per_class_cap, replace=False)
            self.samples[c] = [buf[i] for i in sorted(keep)]

    def counts(self) -> dict:
        return {M.NAMES[c]: len(v) for c, v in self.samples.items() if v}

    # ------------------------------------------------------------- retrain
    def candidate(self, base: M.MaterialClassifier, seed: int = 0, site_weight: float | None = 0.2,
                  k_site: int = 2, learn_hazards: bool = False,
                  novel_below: float | None = None) -> tuple[M.MaterialClassifier, dict]:
        """Grow the DAY model: for each class that received site samples, fit
        new mixture components on those samples only and ADD them to the
        class's existing components (old weights scaled by 1 - site_weight).
        What the classifier knew is kept exactly; it only gains "this is also
        what concrete looks like here". The night model is kept.

        By default hazard classes (people, metal) are never changed by
        self-labels: the teacher may only learn what is harmless, so it cannot
        teach the drone to ignore a person.
        Optionally (`novel_below`) only samples the current model gets wrong
        are learned. The new components' weight is `site_weight` (or, if
        None, the share of novel samples).
        Returns (candidate, held-out site samples for the gate)."""
        held: dict = {}
        rng = np.random.default_rng(seed + 1)
        day = list(base.models["day"])
        for c, rows in self.samples.items():
            if len(rows) < 50 or (M.HAZARD[c] and not learn_hazards):
                continue
            R = np.array(rows)
            v = np.ones_like(R, bool)
            v[:, 3] = False
            p_label = base.posterior(R, np.tile(M.SENSOR_SIGMA, (len(R), 1)), v, "day")[:, c]
            novel = p_label < (novel_below if novel_below is not None else np.inf)
            share = float(novel.mean())
            R = R[novel]
            if len(R) < 50:
                continue
            rng.shuffle(R)
            n_hold = max(10, len(R) // 5)
            held[c], R = R[:n_hold], R[n_hold:]
            site = M.GaussianMixture.fit(R, k=k_site, seed=c)
            old = day[c]
            w = float(np.clip(share if site_weight is None else site_weight, 0.05, 1.0))
            # old components keep their weights: nothing already learned is diluted. The class
            # gains density only where the site samples are (an open-set extension, not a refit).
            day[c] = M.GaussianMixture(np.r_[old.weights, site.weights * w],
                                       np.r_[old.means, site.means], np.r_[old.covs, site.covs])
        cand = M.MaterialClassifier(priors=base.priors.copy(), hazard_cost=base.hazard_cost,
                                    confirm_prob=base.confirm_prob, plausible_prob=base.plausible_prob)
        cand.models = dict(base.models)
        cand.models["day"] = day
        return cand, held


def _decide(mc: M.MaterialClassifier, X: np.ndarray, sig: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return mc.classify(X, sig, valid, "day").extra_clearance


_PATTERNS = None


def _object_decision(mc: M.MaterialClassifier, x, s, v, therm, n_eff: float = 4.0) -> float:
    """Extra clearance for one object, decided the way MaterialMap does it:
    spectral evidence (no thermal channel) tempered to `n_eff` looks, plus
    the object's temperature-pattern evidence."""
    global _PATTERNS
    from ..perception.thermal_patterns import PatternModel
    if _PATTERNS is None:
        _PATTERNS = PatternModel()
    vv = v.copy()
    vv[:, 3] = False
    P = mc.posterior(x, s, vv, "day")
    ll = (np.log(np.clip(P, 1e-12, 1)) - np.log(mc.priors)[None]).sum(0) * min(1.0, n_eff / len(P))
    z = np.log(mc.priors) + ll
    veto = 0.0
    if therm is not None:
        y, sig, I, env, regime = therm
        tll = _PATTERNS.loglik(PatternModel.stats(y, sig, I, env).sum(0), regime)[0]
        z = z + tll
        veto = thermal_veto(tll, mc.priors)
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    c = int(np.argmin(p @ mc.cost_matrix()))
    if p.max() < mc.confirm_prob:
        return max(veto, float(np.max(np.where(p >= mc.plausible_prob, M.EXTRA, 0.0))))
    return max(veto, float(M.EXTRA[c]))


def evaluate(mc: M.MaterialClassifier, held: dict | None = None, n_obj: int = 100, px: int = 20,
             seed: int = 777) -> dict:
    """Metrics for the regression gate, per OBJECT and decided as in flight
    (spectral without thermal channel + temperature patterns).
    generic: freshly rendered objects of the training distribution, day and
    overcast, each object with sunlit and shaded pixels;
    site: the teacher's held-out site samples (spectral only; labels from the teacher)."""
    from ..perception.thermal_physics import random_geometry
    rng = np.random.default_rng(seed)
    out = {}
    hz_ok = hz_n = fa = fa_n = 0
    for cond_name in ("day", "overcast"):
        cond = M.Conditions.preset(cond_name)
        regime = (cond.time_of_day, cond.clear_sky)
        for c, m in enumerate(M.MATERIALS):
            if not m.obstacle:
                continue
            for _ in range(n_obj):
                r = rng.uniform(2, 20, px)
                obj = M.sample_material_object(m.name, "day", rng)
                I, env = random_geometry(px, rng, cond.time_of_day, cond.clear_sky, cond.sun_strength)
                x, s_, v = M.correct(M.render_pixels(m.name, px, r, cond, rng, obj=obj, I=I, env=env), r, cond)
                sig = np.sqrt(s_[:, 3] ** 2 + 0.9 ** 2)
                ex = _object_decision(mc, x, s_, v, (x[:, 3], sig, I, env, regime))
                if m.hazard:
                    hz_n += 1
                    hz_ok += int(ex >= m.extra_clearance - 1e-9)
                else:
                    fa_n += 1
                    fa += int(ex > 0)
    out["generic"] = {"hazard_protected": hz_ok / hz_n, "false_hazard_rate": fa / fa_n}
    if held:
        fa = fa_n = 0
        for c, R in held.items():
            m = M.MATERIALS[c]
            if not m.obstacle or m.hazard:
                continue
            for i in range(0, len(R) - px + 1, px):          # groups of px pixels act as objects
                blk = R[i:i + px]
                v = np.ones_like(blk, bool)
                ex = _object_decision(mc, blk, np.tile(M.SENSOR_SIGMA, (len(blk), 1)), v, None)
                fa_n += 1
                fa += int(ex > 0)
        out["site"] = {"false_hazard_rate": fa / max(fa_n, 1)}
    return out


def promote(base: M.MaterialClassifier, cand: M.MaterialClassifier, held: dict) -> tuple[GateResult, dict, dict]:
    b, c = evaluate(base, held), evaluate(cand, held)
    gate = regression_gate(b, c, target_domains=["site"], max_regression=0.01,
                           safety_metrics=("hazard_protected",))
    return gate, b, c
