"""Temperature patterns: physics, Bayesian evidence, shadows, thermal teacher."""
import unittest

import numpy as np

from skyvision.perception import materials as M
from skyvision.perception import thermal_physics as TP
from skyvision.perception.thermal_patterns import PatternModel, ThermalObjects, shadow_from_map

PM = PatternModel()


def object_obs(name, rng, I, env, regime=("day", True), painted=None, noise=0.6):
    p = TP.sample_thermal(name, rng, painted)
    y = TP.apparent_dT(p, I, env, *regime) + rng.normal(0, noise, len(I))
    return y


def posterior(y, I, env, regime=("day", True)):
    sig = np.full(len(y), np.sqrt(0.6 ** 2 + 0.9 ** 2))
    ll = PM.loglik(PatternModel.stats(y, sig, I, env).sum(0), regime)[0]
    z = ll + np.log(M.MaterialClassifier().priors)
    p = np.exp(z - z.max())
    return p / p.sum()


class TestPhysics(unittest.TestCase):
    def test_person_warm_in_shade_concrete_not(self):
        rng = np.random.default_rng(0)
        person = TP.sample_thermal("warm_body", rng)
        concrete = TP.sample_thermal("concrete", rng)
        shade, sun = np.array([0.15]), np.array([1.0])
        env = np.array([-5.0])
        self.assertGreater(TP.apparent_dT(person, shade, env, "day", True)[0], 4.0)
        gap_c = TP.apparent_dT(concrete, sun, env, "day", True) - TP.apparent_dT(concrete, shade, env, "day", True)
        gap_p = TP.apparent_dT(person, sun, env, "day", True) - TP.apparent_dT(person, shade, env, "day", True)
        self.assertGreater(gap_c[0], gap_p[0])

    def test_bare_metal_mirrors_sky_and_ground(self):
        p = TP.ThermalParams(0.15, 0.0, -2.0, 0.0, 10.0)
        up = TP.reflect_env(np.array([[1.0, 0, 0.3]]), np.array([[-1.0, 0, 0]]), 5.0, True)
        down = TP.reflect_env(np.array([[1.0, 0, -0.3]]), np.array([[-1.0, 0, 0]]), 5.0, True)
        self.assertLess(up[0], -5.0)          # reflected ray goes up: cold sky
        self.assertEqual(down[0], 5.0)        # goes down: ground
        y_up = TP.apparent_dT(p, np.array([0.5]), up, "day", True)
        y_dn = TP.apparent_dT(p, np.array([0.5]), down, "day", True)
        self.assertGreater(y_dn[0] - y_up[0], 5.0)


class TestPatternEvidence(unittest.TestCase):
    def test_marginal_likelihood_matches_direct_gaussian(self):
        from scipy.stats import multivariate_normal as mvn
        pm = PatternModel(n_eff=1e9)
        rng = np.random.default_rng(1)
        n = 10
        I, env, sig, y = rng.uniform(0, 1, n), rng.uniform(-20, 5, n), np.full(n, 1.0), rng.normal(4, 2, n)
        ll = pm.loglik(PatternModel.stats(y, sig, I, env).sum(0), ("day", True))[0]
        Phi = np.c_[np.ones(n), I, env]
        for ci, gm in enumerate(pm.priors(("day", True))):
            d = np.logaddexp.reduce([np.log(w) + mvn.logpdf(y, Phi @ m, np.diag(sig ** 2) + Phi @ C @ Phi.T)
                                     for w, m, C in zip(gm.weights, gm.means, gm.covs)])
            self.assertAlmostEqual(ll[ci], d, places=6)

    def test_sun_and_shade_separate_person_from_concrete(self):
        rng = np.random.default_rng(2)
        wins_mixed = 0
        for k in range(20):
            I = np.r_[np.full(15, 0.15), rng.uniform(0.6, 1.0, 15)]          # shaded and sunlit faces
            env = np.full(30, -4.0)
            pc = posterior(object_obs("concrete", rng, I, env), I, env)
            pp = posterior(object_obs("warm_body", rng, I, env), I, env)
            wins_mixed += int(pc[M.INDEX["warm_body"]] < 0.05 and pp[M.INDEX["warm_body"]] > 0.9)
        self.assertGreaterEqual(wins_mixed, 17)

    def test_viewing_angle_reveals_bare_metal(self):
        rng = np.random.default_rng(3)
        hits = 0
        for k in range(20):
            I = rng.uniform(0.3, 0.9, 30)
            env = np.r_[TP.sky_dT(np.deg2rad(rng.uniform(10, 50, 15)), True), np.full(15, 6.0)]
            P = posterior(object_obs("metal", rng, I, env, painted=False), I, env)
            hits += int(np.argmax(P) == M.INDEX["metal"])
        self.assertGreaterEqual(hits, 18)

    def test_objects_group_columns(self):
        to = ThermalObjects(PM)
        rng = np.random.default_rng(4)
        pts = np.r_[np.c_[rng.normal(2, 0.2, (40, 2)), rng.uniform(0.6, 1.7, 40)],
                    np.c_[rng.normal(8, 0.2, (40, 2)), rng.uniform(0.6, 1.7, 40)]]
        I = np.full(80, 0.5)
        env = np.full(80, -3.0)
        y = np.r_[np.full(40, 9.0), np.full(40, 6.0)]
        to.add(0.0, pts, y, np.ones(80), I, env)
        to.solve(("day", True))
        ids = to.object_ids(np.floor(pts[:, :2] / 0.5).astype(int))
        self.assertEqual(len(set(ids[:40])), 1)
        self.assertNotEqual(ids[0], ids[-1])


class TestShadow(unittest.TestCase):
    def test_map_shadow(self):
        occ = np.zeros((40, 40, 20), bool)
        occ[20, 20, :] = True                         # a pole at (5, 5) with 0.25 m voxels
        sun = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
        pts = np.array([[3.0, 5.1, 1.0], [3.0, 8.0, 1.0]])
        n = np.array([[1.0, 0, 0], [1.0, 0, 0]])
        sh = shadow_from_map(pts, n, sun, occ, np.zeros(3), 0.25)
        self.assertTrue(sh[0])
        self.assertFalse(sh[1])


class TestThermalTeacher(unittest.TestCase):
    def test_candidate_keeps_hazard_models_and_gate_rejects_poison(self):
        from skyvision.learning.thermal_teacher import ThermalTeacher, promote
        base = M.default_classifier()
        rng = np.random.default_rng(5)
        t = ThermalTeacher()
        # poisoned labels: people's appearance filed under "concrete"
        X = np.array([M.sample_material_object("warm_body", "day", rng)[0] for _ in range(600)])
        X[:, 3] = rng.uniform(4, 12, len(X))
        t.samples[M.INDEX["concrete"]] = X.tolist()
        t.samples[M.INDEX["warm_body"]] = X.tolist()          # ignored: hazards are not learned from self-labels
        cand, held = t.candidate(base)
        self.assertIs(cand.models["day"][M.INDEX["warm_body"]], base.models["day"][M.INDEX["warm_body"]])
        self.assertIs(cand.models["night"], base.models["night"])
        self.assertGreater(len(cand.models["day"][M.INDEX["concrete"]].weights),
                           len(base.models["day"][M.INDEX["concrete"]].weights))
        gate, b, c = promote(base, cand, held)
        self.assertFalse(gate.passed, (b, c))


if __name__ == "__main__":
    unittest.main()
