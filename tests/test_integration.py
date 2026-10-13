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



class TestMaterials(unittest.TestCase):
    def test_people_get_wider_berth_at_night(self):
        from run_sil import hazard_scene
        r = run(trees=25, seed=2, max_time=50.0, materials=True, conditions="night",
                hazard_objects=hazard_scene(seed=2))
        self.assertTrue(r["reached"] and not r["collided"], r)
        self.assertGreater(r["min_clearance_by_material_m"]["warm_body"], 3.0)
        self.assertLess(r["other_points_given_extra"], 0.05)


class TestTemperaturePatterns(unittest.TestCase):
    def test_flyby_fewer_person_sized_detours_by_day(self):
        from material_pass import run as flyby
        r = flyby("day", 1)
        snap = pat = 0
        for o in r["objects"]:
            if o["material"] == "warm_body":
                self.assertTrue(o["patterns"]["protected"], o)
            elif o["material"] != "metal":
                snap += int(o["snapshot"]["extra_values"].get("2.0", 0) > 0)
                pat += int(o["patterns"]["extra_values"].get("2.0", 0) > 0)
        self.assertLess(pat, snap)


class TestSurveyAndLidar(unittest.TestCase):
    def test_survey_map_avoids_cable_on_first_flight(self):
        from run_sil import cable_across
        r = run(trees=30, seed=4, max_time=40.0, wires=[cable_across()], survey=True)
        self.assertTrue(r["reached"] and not r["collided"], r)
        self.assertGreater(r["min_clearance_to_wire_m"], 1.0)
        self.assertGreater(r["memory_route_share"], 0.4)

    def test_lidar_drops_insects_and_flight_completes(self):
        r = run(trees=20, seed=2, max_time=40.0, lidar=True, sensor_suite=True, insects=30)
        self.assertTrue(r["reached"] and not r["collided"], r)
        self.assertGreater(r["lidar_noise_dropped"], 0)


class TestRobustness(unittest.TestCase):
    def test_corrupted_sensors_and_cpu_overruns(self):
        r = run(trees=30, seed=2, max_time=40.0, fault="nan_points,cpu_overrun,clock_jitter,noise3x")
        self.assertTrue(r["reached"] and not r["collided"], r)

    def test_dense_forest_pocket_is_escaped(self):
        # 40 trees, seed 0: the first flight used to hover in a pocket for ever (stop won through
        # plan hysteresis); the stall watchdog now gets it out
        r = run(trees=40, seed=0, max_time=60.0)
        self.assertTrue(r["reached"] and not r["collided"], r)
        self.assertGreater(r["min_tree_clearance_m"], 1.0)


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

    def test_new_tree_on_route_detected_as_change(self):
        from run_sil import obstacle_on_route
        first = run(trees=30, seed=2, max_time=40.0)
        mem = first.pop("_memory")
        r = run(trees=30, seed=2, max_time=40.0, memory=mem, extra_obstacles=[obstacle_on_route(mem)])
        self.assertTrue(r["reached"] and not r["collided"])
        self.assertTrue(r["new_obstacle_detected"])
        self.assertLess(r["new_obstacle_position_error_m"], 0.6)
        self.assertEqual(r["false_changes"], 0)
        self.assertGreaterEqual(r["change_reactions"], 1)


if __name__ == "__main__":
    unittest.main()
