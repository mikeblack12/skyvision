"""Survey import, real-time LiDAR, sensor-aware speed limit, rotor braking."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from skyvision.core.config import MapConfig
from skyvision.mapping.survey_import import memory_from_survey, read_las, survey_snapshot, to_local, write_las
from skyvision.mapping.voxel_map import VoxelMap
from skyvision.perception.lidar import LivoxMid360, MovingObjectDetector, NoiseFilter
from skyvision.planning.speed_governor import SensorStatus, braking_from_rotors, suite_cap
from skyvision.vehicle.sim import Bird, Cylinder, SimVehicle, Wire, World


def grid():
    return VoxelMap(MapConfig(resolution=0.25, size_xy=40.0, size_z=8.0), origin=np.array([-5.0, -20.0, 0.0]))


class TestSurvey(unittest.TestCase):
    def test_las_round_trip_and_georeference(self):
        rng = np.random.default_rng(0)
        home = np.array([512340.0, 4417820.0, 231.5])
        P = rng.uniform(-10, 10, (500, 3)) + home
        C = rng.integers(0, 19, 500).astype(np.uint8)
        f = Path(tempfile.mkdtemp()) / "t.las"
        write_las(f, P, C)
        P2, C2 = read_las(f)
        self.assertLess(np.abs(P2 - P).max(), 1e-3)
        np.testing.assert_array_equal(C2, C)
        loc = to_local(P2, home, yaw_deg=90.0)
        np.testing.assert_allclose(loc[:, 0], -(P[:, 1] - home[1]), atol=1e-3)

    def test_snapshot_free_above_and_unknown_below_and_wire_hazards(self):
        vm = grid()
        world = World([Cylinder(10.0, 0.0, 0.3, 6.0)])
        world.wires.append(Wire(np.array([20.0, -4.0, 2.2]), np.array([20.0, 4.0, 2.2])))
        P, C = world.survey((-3, 30, -10, 10), altitude=40.0, line_spacing=5.0)
        snap, hz = survey_snapshot(P, C, vm)
        occ = np.unpackbits(snap["occupied"])[:np.prod(vm.shape)].reshape(vm.shape).astype(bool)
        obs = np.unpackbits(snap["observed"])[:np.prod(vm.shape)].reshape(vm.shape).astype(bool)
        i_open = vm.world_to_index(np.array([[5.0, 5.0, 2.0]]))[0]
        self.assertTrue(obs[tuple(i_open)] and not occ[tuple(i_open)])        # open ground column: free at 2 m
        i_trunk = vm.world_to_index(np.array([[10.0, 0.0, 6.5]]))[0]
        self.assertTrue(obs[tuple(i_trunk)])                                    # above the trunk top: free
        self.assertGreater(len(hz), 10)                                         # wire kept as standing hazards
        self.assertTrue(np.all(np.abs(hz[:, 0] - 20.0) < 0.2))
        self.assertTrue(np.all(hz[:, 3] == 0.6))

    def test_memory_from_survey_routes_around_wire(self):
        vm = grid()
        world = World([Cylinder(20.0, -4.0, 0.08, 3.0, material="metal"), Cylinder(20.0, 4.0, 0.08, 3.0, material="metal")])
        world.wires.append(Wire(np.array([20.0, -4.0, 2.2]), np.array([20.0, 4.0, 2.2])))
        P, C = world.survey((-3, 33, -12, 12), altitude=40.0, line_spacing=5.0)
        snap, hz = survey_snapshot(P, C, vm)
        mem = memory_from_survey(snap, [0, 0, 2.0], [30, 0, 2.0], vm, hz)
        crossing = mem.path[np.argmin(np.abs(mem.path[:, 0] - 20.0))]
        self.assertGreater(abs(crossing[1]), 4.0)          # passes beyond a pole, not under the wire


class TestLidar(unittest.TestCase):
    def test_noise_filter_drops_insects_keeps_surfaces(self):
        w = World.random_forest(20, (4, 30, -10, 10), seed=2)
        v = SimVehicle(w, np.array([0.0, 0.0, 2.0]), seed=2)
        f = NoiseFilter()
        kept_real, kept_ins = [], []
        for k in range(4):
            p, _ = v.lidar_scan(n_rays=10000, insects=30)
            keep = f(p, v.p.copy())
            ins = v.last_lidar_ids == -99
            if k == 0:
                continue             # first scan has no previous scan to confirm sparse far returns
            kept_real.append(keep[~ins].mean())
            kept_ins.append(keep[ins].mean())
        self.assertGreater(np.mean(kept_real), 0.95)
        self.assertLess(np.mean(kept_ins), 0.15)

    def test_bird_in_known_free_space_is_detected(self):
        vm = grid()
        vm.mark_known_free(np.array([0.0, -5.0, 0.5]), np.array([15.0, 5.0, 5.0]))
        rng = np.random.default_rng(1)
        bird = np.array([8.0, 1.0, 2.5]) + rng.normal(0, 0.08, (5, 3))
        tree_first_sight = np.c_[np.full(20, 25.0), rng.uniform(-1, 1, 20), rng.uniform(0.5, 5, 20)]   # unknown space
        dets = MovingObjectDetector().detect(np.vstack([bird, tree_first_sight]), vm, 0.0)
        self.assertEqual(len(dets), 1)
        self.assertLess(np.linalg.norm(dets[0].center - [8.0, 1.0, 2.5]), 0.3)

    def test_livox_packet_parse(self):
        pts = [(1000, -2000, 300, 50, 0), (5000, 0, 0, 10, 0x04), (0, 0, 0, 0, 0)]
        body = b"".join(struct.pack("<iiiBB", *p) for p in pts)
        hdr = struct.pack("<BHHHHBBB", 0, 36 + len(body), 10, len(pts), 0, 1, 1, 0) + bytes(12) + struct.pack("<I", 0) \
            + struct.pack("<Q", 2_000_000_000)
        ts, xyz, keep = LivoxMid360.parse(hdr + body)
        self.assertAlmostEqual(ts, 2.0)
        np.testing.assert_allclose(xyz[0], [1.0, -2.0, 0.3])
        self.assertEqual(list(keep), [True, False, False])      # dust-tagged point and empty point dropped


class TestSpeedAndRotors(unittest.TestCase):
    def test_best_sensor_per_class_and_slowest_class(self):
        cam = SensorStatus("camera", 30, 0.05, {"static": 20, "animal": 12}, exposure_s=0.004, focal_px=450)
        lid = SensorStatus("lidar", 10, 0.02, {"static": 40, "animal": 25})
        d = suite_cap([cam], ("static",), 6.0, 0.1, 2.0, 30.0)
        d2 = suite_cap([cam, lid], ("static", "animal"), 6.0, 0.1, 2.0, 30.0)
        self.assertGreater(d2.cap, d.cap)
        self.assertEqual(d2.limiting_class, "animal")
        self.assertEqual(d2.limiting_sensor, "lidar")
        night = SensorStatus("camera", 30, 0.05, {"static": 6}, exposure_s=0.03, focal_px=450)
        dn = suite_cap([night], ("static",), 6.0, 0.1, 2.0, 30.0)
        self.assertIn("blur", dn.reason)
        slow = SensorStatus("camera", 5, 0.05, {"static": 20})
        self.assertLess(suite_cap([slow], ("static",), 6.0, 0.1, 2.0, 30.0).cap,
                        suite_cap([SensorStatus("camera", 60, 0.05, {"static": 20})], ("static",), 6.0, 0.1, 2.0, 30.0).cap)

    def test_braking_falls_as_hover_rpm_rises(self):
        light = braking_from_rotors(4500, 7000)
        heavy = braking_from_rotors(6600, 7000)
        self.assertGreater(light, heavy)
        self.assertLess(heavy, 4.0)

    def test_bird_moves(self):
        b = Bird(np.zeros(3), np.array([5.0, 0, 0]), weave=0.0)
        np.testing.assert_allclose(b.position(2.0), [10.0, 0, 0])


if __name__ == "__main__":
    unittest.main()
