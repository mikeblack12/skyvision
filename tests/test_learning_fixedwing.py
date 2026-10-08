import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from skyvision.core.config import FixedWingConfig
from skyvision.fixedwing.avoidance import (Escape, LandingSite, Threat, choose_escape, glide_reachable,
                                           max_speed_for_range, required_detection_range, turn_radius)
from skyvision.learning.active import FrameSignals, priority, triggers
from skyvision.learning.continual import Rollout, ShadowStats, Stage, regression_gate, shadow_gate
from skyvision.learning.env import NavEnv
from skyvision.learning.replay import StratifiedReservoir
from skyvision.learning.rewards import StepInfo, navigation_reward
from skyvision.runtime.logger import EventLogger
from skyvision.vehicle.mavlink_adapters import enu_to_ned, ned_to_enu
from skyvision.vehicle.sim import Cylinder, SimVehicle, World

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flir_to_yolo import convert  # noqa: E402


class TestFixedWing(unittest.TestCase):
    def test_spec_numbers(self):
        self.assertAlmostEqual(turn_radius(40, 30), 282.6, delta=1.0)
        self.assertAlmostEqual(required_detection_range(40, 30, 50, 1.0), 208, delta=3)
        head_on = required_detection_range(40, 30, 50, 1.0, closing_speed=80)
        self.assertGreater(head_on, 380)

    def test_speed_for_range(self):
        cfg = FixedWingConfig()
        v = max_speed_for_range(208, cfg)
        self.assertAlmostEqual(v, 40, delta=1.0)
        self.assertAlmostEqual(max_speed_for_range(20, cfg), cfg.stall_speed * 1.3)

    def test_escape_choice(self):
        cfg = FixedWingConfig()
        # obstacle slightly right of the nose: should not turn right into it
        th = [Threat(np.array([300.0, -20.0, 0.0]), np.zeros(3), radius=30)]
        esc, miss = choose_escape(40, 0.0, th, cfg, agl=300)
        self.assertNotIn(esc, (Escape.RIGHT, Escape.NONE))
        self.assertGreater(miss, 0)
        # below minimum AGL a pure level turn is not allowed
        esc_low, _ = choose_escape(40, 0.0, th, cfg, agl=50)
        self.assertIn(esc_low, (Escape.CLIMB, Escape.CLIMB_LEFT, Escape.CLIMB_RIGHT, Escape.NONE))

    def test_glide(self):
        sites = [LandingSite("near", np.array([2000.0, 0, 0]), 0, 0.6),
                 LandingSite("good", np.array([4000.0, 0, 0]), 0, 0.95),
                 LandingSite("far", np.array([20000.0, 0, 0]), 0, 1.0)]
        r = glide_reachable(sites, np.array([0, 0, 600.0]), glide_ratio=9)
        self.assertEqual([s.name for s in r], ["good", "near"])


class TestLearning(unittest.TestCase):
    def test_reward(self):
        s = StepInfo(1.0, False, 2.0, 10.0, np.zeros(3), np.zeros(3), False, 2.0, 5.0, False, 0.0, False)
        r, terms = navigation_reward(s)
        self.assertAlmostEqual(r, 1.0)
        s.collided = True
        self.assertLess(navigation_reward(s)[0], -90)

    def test_env(self):
        env = NavEnv(seed=0)
        obs, _ = env.reset(seed=1)
        self.assertEqual(obs.shape, (env.obs_dim,))
        total = 0.0
        for _ in range(40):
            obs, r, term, trunc, info = env.step(np.array([1.0, 0.0, 0.0]))
            total += r
            if term or trunc:
                break
        self.assertTrue(np.isfinite(total))
        self.assertIn("progress", info["terms"])
        obs2, _ = NavEnv(seed=0).reset(seed=1)
        np.testing.assert_allclose(NavEnv(seed=0).reset(seed=1)[0], obs2)

    def test_reservoir(self):
        rb = StratifiedReservoir(capacity_per_domain=10, seed=0)
        for i in range(1000):
            rb.add("forest", i)
        for i in range(5):
            rb.add("smoke", i)
        self.assertEqual(len(rb.items["forest"]), 10)
        doms = [d for d, _ in rb.sample(2000)]
        self.assertAlmostEqual(doms.count("smoke") / 2000, 0.5, delta=0.05)

    def test_regression_gate(self):
        base = {"forest": {"mAP50": 0.80, "person_recall_30m": 0.95},
                "night": {"mAP50": 0.70, "person_recall_30m": 0.93}}
        good = {"forest": {"mAP50": 0.82, "person_recall_30m": 0.95},
                "night": {"mAP50": 0.695, "person_recall_30m": 0.93}}
        self.assertTrue(regression_gate(base, good, ["forest"]).passed)
        bad_safety = {"forest": {"mAP50": 0.85, "person_recall_30m": 0.95},
                      "night": {"mAP50": 0.70, "person_recall_30m": 0.929}}
        res = regression_gate(base, bad_safety, ["forest"])
        self.assertFalse(res.passed)
        self.assertIn("person_recall_30m", res.reasons[0])

    def test_shadow_and_rollout(self):
        st = ShadowStats()
        for v in ["candidate"] * 40 + ["active"] * 15 + ["undecided"] * 5:
            st.record(v)
        self.assertTrue(shadow_gate(st).passed)
        ro = Rollout("v1.1")
        self.assertEqual(ro.advance(True), Stage.CANARY_5)
        self.assertEqual(ro.advance(False), Stage.ROLLED_BACK)

    def test_active_and_logger(self):
        sig = FrameSignals(1.0, cbf_intervened=True, ood_score=0.9)
        t = triggers(sig)
        self.assertEqual(priority(t), 90)
        with tempfile.TemporaryDirectory() as d:
            lg = EventLogger(d, window_s=2.0, post_s=0.5)
            for k in range(50):
                lg.record("cmd", k * 0.1, k)
                if k == 20:
                    lg.trigger(k * 0.1, t)
            lg.flush()
            self.assertEqual(len(lg.written), 1)
            meta = json.loads(next(Path(d).glob("*.json")).read_text())
            self.assertEqual(meta["priority"], 90)


class TestVehicle(unittest.TestCase):
    def test_frames(self):
        v = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(enu_to_ned(v), [2, 1, -3])
        np.testing.assert_allclose(ned_to_enu(enu_to_ned(v)), v)

    def test_sim_depth(self):
        w = World([Cylinder(10.0, 0.0, 0.5, 10.0)])
        veh = SimVehicle(w, np.array([0.0, 0, 2]), seed=0)
        pts, free = veh.depth_scan(n_h=31, n_v=5, noise=0.0)
        ahead = pts[(np.abs(pts[:, 1]) < 0.2) & (np.abs(pts[:, 2] - 2.0) < 0.2)]   # level rays only
        self.assertAlmostEqual(float(ahead[:, 0].min()), 9.5, delta=0.05)
        self.assertGreater(len(free), 0)


class TestTools(unittest.TestCase):
    def test_flir_conversion(self):
        coco = {"categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"},
                               {"id": 9, "name": "skateboard"}],
                "images": [{"id": 7, "file_name": "data/a.jpg", "width": 640, "height": 512}],
                "annotations": [{"image_id": 7, "category_id": 1, "bbox": [64, 51.2, 64, 102.4]},
                                {"image_id": 7, "category_id": 9, "bbox": [0, 0, 10, 10]}]}
        with tempfile.TemporaryDirectory() as d:
            stats = convert(coco, Path(d))
            self.assertEqual(stats["boxes_kept"], 1)
            line = (Path(d) / "labels" / "a.txt").read_text().split()
            self.assertEqual(line[0], "0")
            np.testing.assert_allclose([float(x) for x in line[1:]], [0.15, 0.2, 0.1, 0.2], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
