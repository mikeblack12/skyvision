"""Spectral material classifier, material map and material-aware safety."""
import unittest

import numpy as np

from skyvision.mapping.material_map import MaterialMap, hazard_distance
from skyvision.perception import materials as M
from skyvision.safety.cbf import CBFSafetyFilter
from skyvision.core.types import VelocityCommand

_MC = None


def mc():
    global _MC
    if _MC is None:
        _MC = M.default_classifier()
    return _MC


def objects(name, cond_name, n_obj=40, px=20, rmax=15.0, seed=5):
    rng = np.random.default_rng(seed)
    cond = M.Conditions.preset(cond_name)
    out = []
    for _ in range(n_obj):
        r = rng.uniform(2, rmax, px)
        x, s, v = M.correct(M.render_pixels(name, px, r, cond, rng), r, cond)
        out.append((x, s, v))
    return cond, out


class TestClassifier(unittest.TestCase):
    def test_vegetation_by_ndvi_in_daylight(self):
        cond, objs = objects("foliage", "day")
        acc = np.mean([np.mean(mc().classify(*o, "day").cls == M.INDEX["foliage"]) for o in objs])
        self.assertGreater(acc, 0.9)

    def test_people_get_extra_clearance_day_and_night(self):
        for cn in ("day", "night", "fog"):
            cond, objs = objects("warm_body", cn)
            prot = np.mean([np.mean(mc().classify(*o, cond.time_of_day).extra_clearance
                                    >= M.EXTRA[M.INDEX["warm_body"]]) for o in objs])
            self.assertGreater(prot, 0.85, cn)

    def test_night_marginalises_missing_visible_channels(self):
        cond, objs = objects("warm_body", "night", n_obj=3)
        x, s, v = objs[0]
        self.assertFalse(v[:, 0:2].any())          # no visible light at night
        P = mc().posterior(x, s, v, "night")
        self.assertTrue(np.all(np.isfinite(P)))
        np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-9)

    def test_fog_correction_restores_reflectance_and_raises_uncertainty(self):
        rng = np.random.default_rng(0)
        cond = M.Conditions.preset("fog")
        obj = (np.array([0.05, 0.1, 0.45, 0.0]), np.zeros(4))
        r = np.full(400, 10.0)
        raw = M.render_pixels("foliage", 400, r, cond, rng, obj=obj)
        x, s, v = M.correct(raw, r, cond)
        self.assertAlmostEqual(float(np.mean(x[:, 2])), 0.45, delta=0.02)
        self.assertTrue(np.all(s[:, 0] > M.SENSOR_SIGMA[0]))

    def test_operating_point_trades_misses_for_false_alarms(self):
        res = []
        for hc in (1.0, 100.0):
            c = M.MaterialClassifier(models=mc().models, hazard_cost=hc)
            _, haz = objects("metal", "fog", seed=3)
            _, oth = objects("concrete", "fog", seed=4)
            miss = np.mean([np.mean(c.classify(*o, "day").extra_clearance < 0.6) for o in haz])
            fa = np.mean([np.mean(c.classify(*o, "day").extra_clearance > 0) for o in oth])
            res.append((miss, fa))
        self.assertLessEqual(res[1][0], res[0][0])     # more sensitive: fewer misses
        self.assertGreaterEqual(res[1][1], res[0][1])  # ...at the price of more detours

    def test_save_load_roundtrip(self):
        import os
        import tempfile
        p = os.path.join(tempfile.mkdtemp(), "mat.npz")
        mc().save(p)
        c2 = M.MaterialClassifier.load(p)
        cond, objs = objects("wood", "day", n_obj=1)
        np.testing.assert_allclose(c2.posterior(*objs[0], "day"), mc().posterior(*objs[0], "day"), atol=1e-9)


class TestMaterialMapAndSafety(unittest.TestCase):
    def test_cell_averaging_and_ground_band(self):
        mm = MaterialMap(mc(), ground_z=0.0)
        n = len(M.MATERIALS)
        person = np.zeros(n)
        person[M.INDEX["warm_body"]] = 1.0
        pts = np.array([[5.0, 0.0, 1.0], [5.1, 0.1, 1.1], [5.0, 0.0, 0.1]])
        extra = mm.update(0.0, pts, np.tile(person, (3, 1)))
        self.assertEqual(extra[0], 2.0)
        self.assertEqual(extra[2], 0.0)                # ground band: no extra
        self.assertEqual(len(mm.hazards()), 1)
        mm.prune(100.0)                                 # a person is forgotten after its TTL
        self.assertEqual(len(mm.hazards()), 0)

    def test_hazard_distance(self):
        hz = np.array([[0.0, 0.0, 1.0, 2.0]])
        d = hazard_distance(np.array([[3.0, 0.0, 1.0]]), hz)
        self.assertAlmostEqual(float(d[0]), 1.0)
        self.assertTrue(np.isinf(hazard_distance(np.zeros((2, 3)), np.zeros((0, 4)))).all())

    def test_cbf_extra_margin_brakes_earlier(self):
        f = CBFSafetyFilter(robot_radius=0.4, margin=0.6)
        pos = np.zeros(3)
        pts = np.array([[3.0, 0.0, 0.0]])
        cmd = VelocityCommand(0.0, np.array([3.0, 0.0, 0.0]))
        plain = f.filter(cmd, pos, pts).velocity[0]
        wider = f.filter(cmd, pos, pts, extra_margin=np.array([1.5])).velocity[0]
        self.assertLess(wider, plain)
        self.assertAlmostEqual(wider, 1.5 * (3.0 - 1.0 - 1.5), places=3)   # gamma * h with the widened h
        inside = f.filter(cmd, pos, pts, extra_margin=np.array([2.5])).velocity[0]
        self.assertLessEqual(inside, -0.2 + 1e-6)        # inside the widened margin: back away


if __name__ == "__main__":
    unittest.main()
