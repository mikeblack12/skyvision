"""End-to-end SIL: perception -> map -> global + local planning -> MPC ->
geofence + CBF -> simulated vehicle. Slow (~30-60 s)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from run_sil import run  # noqa: E402


class TestSIL(unittest.TestCase):
    def test_forest_mission(self):
        r = run(trees=30, seed=2, max_time=40.0)
        self.assertTrue(r["reached"], r)
        self.assertFalse(r["collided"])
        self.assertGreater(r["min_clearance_m"], 0.5)

    def test_depth_blackout_safe_stop(self):
        r = run(trees=20, seed=1, fault="depth_blackout", max_time=40.0)
        self.assertFalse(r["collided"])
        levels = [t[2] for t in r["transitions"]]
        self.assertIn("SAFE_STOP", levels)
        self.assertTrue(r["reached"], r)



class TestTeachAndRepeat(unittest.TestCase):
    def test_repeat_run_uses_memory_and_is_not_slower(self):
        from run_sil import repeat
        runs = repeat(2, trees=30, seed=1, max_time=40.0)
        runs[-1].pop("_memory", None)
        first, second = runs
        self.assertTrue(first["reached"] and second["reached"])
        self.assertFalse(first["collided"] or second["collided"])
        self.assertTrue(second["used_memory"])
        self.assertGreater(second["memory_route_share"], 0.8)
        self.assertLess(second["time_s"], first["time_s"])
        self.assertGreater(second["min_tree_clearance_m"], 1.0)


if __name__ == "__main__":
    unittest.main()
