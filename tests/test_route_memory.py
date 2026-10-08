import tempfile
import unittest
from pathlib import Path

import numpy as np

from skyvision.core.config import MapConfig
from skyvision.mapping.voxel_map import VoxelMap
from skyvision.planning.route_memory import (GridDistance, MemoryFollower, OptimizerConfig, RouteMemory,
                                             curvature, elastic_band, optimise_route, resample, shortcut,
                                             speed_profile)


def open_map(size=40.0, res=0.25):
    m = VoxelMap(MapConfig(resolution=res, size_xy=size, size_z=6.0, max_range=15.0))
    m.mark_known_free(np.array([-size / 2 + 0.5, -size / 2 + 0.5, 0.3]), np.array([size / 2 - 0.5, size / 2 - 0.5, 5.5]))
    return m


class TestMapPersistence(unittest.TestCase):
    def test_snapshot_prior_roundtrip(self):
        a = open_map()
        a.add_box(np.array([5, -1, 0]), np.array([6, 1, 6]))
        b = VoxelMap(MapConfig(resolution=0.25, size_xy=40.0, size_z=6.0, max_range=15.0))
        n = b.apply_prior(a.snapshot())
        self.assertGreater(n, 1000)
        np.testing.assert_array_equal(a.occupied, b.occupied)

    def test_prior_with_offset_origin(self):
        a = open_map()
        a.add_box(np.array([5, -1, 0]), np.array([6, 1, 6]))
        b = VoxelMap(MapConfig(resolution=0.25, size_xy=40.0, size_z=6.0, max_range=15.0),
                     origin=a.origin + np.array([2.0, -1.0, 0.0]))
        b.apply_prior(a.snapshot())
        self.assertTrue(b.occupied[tuple(b.world_to_index(np.array([5.5, 0.0, 2.0])))])
        with self.assertRaises(ValueError):
            c = VoxelMap(MapConfig(resolution=0.25, size_xy=40.0, size_z=6.0), origin=a.origin + 0.1)
            c.apply_prior(a.snapshot())

    def test_new_obstacle_overrides_remembered_free_space_fast(self):
        a = open_map()
        b = VoxelMap(MapConfig(resolution=0.25, size_xy=40.0, size_z=6.0, max_range=15.0))
        b.apply_prior(a.snapshot())
        p = np.array([[6.0, 0.0, 2.0]])
        self.assertFalse(b.occupied[tuple(b.world_to_index(p[0]))])
        for _ in range(2):                         # two live hits
            b.integrate(np.array([0.0, 0.0, 2.0]), p)
        self.assertTrue(b.occupied[tuple(b.world_to_index(p[0]))])

    def test_live_observation_not_overwritten_by_prior(self):
        a = open_map()
        b = VoxelMap(MapConfig(resolution=0.25, size_xy=40.0, size_z=6.0, max_range=15.0))
        b.add_box(np.array([3, 3, 0]), np.array([3.5, 3.5, 6]))     # seen live, absent from memory
        b.apply_prior(a.snapshot())
        self.assertTrue(b.occupied[tuple(b.world_to_index(np.array([3.2, 3.2, 2.0])))])

    def test_memory_file_roundtrip(self):
        m = open_map()
        mem = RouteMemory.first([0, 0, 2], [20, 0, 2], np.array([[0, 0, 2], [10, 3, 2], [20, 0, 2.0]]), 12.5, m,
                                {"frame": "test"})
        with tempfile.TemporaryDirectory() as d:
            f = mem.save(Path(d) / "r.npz")
            back = RouteMemory.load(f)
        np.testing.assert_allclose(back.path, mem.path)
        self.assertEqual(back.anchor, {"frame": "test"})
        self.assertEqual(back.run_times, [12.5])
        self.assertTrue(back.matches(np.array([0.5, 0, 2]), np.array([20, 0.5, 2])))
        up = back.updated_with(np.array([[0, 0, 2], [20, 0, 2.0]]), 9.0, m)
        self.assertEqual(up.best_time, 9.0)
        self.assertEqual(len(up.path), 2)
        slower = up.updated_with(np.array([[0, 0, 2], [5, 5, 2], [20, 0, 2.0]]), 11.0, m)
        self.assertEqual(len(slower.path), 2)       # keeps the faster path
        self.assertEqual(slower.run_times, [12.5, 9.0, 11.0])


class TestOptimiser(unittest.TestCase):
    def test_shortcut_straightens_open_space(self):
        m = open_map()
        dist = GridDistance(m)
        wiggly = np.array([[0, 0, 2], [3, 2, 2], [6, -2, 2], [9, 2, 2], [12, 0, 2.0]])
        s = shortcut(wiggly, dist, 1.0)
        self.assertEqual(len(s), 2)

    def test_band_keeps_clearance(self):
        m = open_map()
        m.add_box(np.array([5.5, -0.5, 0]), np.array([6.5, 0.5, 6]))
        dist = GridDistance(m)
        path = np.array([[0, 2.0, 2], [6, 2.0, 2], [12, 2.0, 2]])
        band = elastic_band(path, dist, clearance=2.0, iters=300)
        self.assertGreaterEqual(float(dist(band).min()), 1.8)

    def test_speed_profile_limits(self):
        cfg = OptimizerConfig(a_lat=4.0, a_long=2.0, v_max=12.0)
        line, s = resample(np.array([[0, 0, 2], [40, 0, 2.0]]), 0.5)
        v = speed_profile(line, s, cfg)
        self.assertEqual(v[-1], 0.0)
        self.assertEqual(v[0], 0.0)                                          # starts from a hover
        self.assertAlmostEqual(v.max(), np.sqrt(2 * 2.0 * 20.0), delta=0.3)  # accelerate then brake, peak mid-way
        th = np.linspace(0, np.pi, 200)
        arc = np.stack([5 * np.cos(th), 5 * np.sin(th), np.full_like(th, 2.0)], 1)
        pts, s2 = resample(np.vstack([[[15, -50, 2.0]], np.array([[5, -20, 2.0]]), arc]), 0.5)
        v2 = speed_profile(pts, s2, cfg)
        k = curvature(pts)
        on_arc = k > 0.15
        self.assertTrue(np.all(v2[on_arc] <= np.sqrt(4.0 / 0.19) + 0.3))      # radius-5 turn: <= ~4.6 m/s

    def test_optimise_route_end_to_end(self):
        m = open_map()
        m.add_box(np.array([8, -6, 0]), np.array([9, 1.0, 6]))
        flown = np.array([[0, 0, 2], [4, 2.5, 2], [8.5, 3.2, 2], [13, 2.5, 2], [18, 0, 2.0]])
        mem = RouteMemory.first(flown[0], flown[-1], flown, 10.0, m)
        ref = optimise_route(mem, m)
        self.assertGreaterEqual(ref.clearance, OptimizerConfig().min_clearance)
        self.assertLess(ref.length, mem.path.shape[0] * 10)
        self.assertGreater(ref.v.max(), 3.0)
        self.assertLess(ref.nominal_time(), 10.0)


class TestFollower(unittest.TestCase):
    def test_follow_and_block(self):
        m = open_map()
        flown = np.array([[0, 0, 2], [20, 0, 2.0]])
        ref = optimise_route(RouteMemory.first(flown[0], flown[-1], flown, 10.0, m), m)
        f = MemoryFollower(ref)
        tr = f.trajectory(np.array([0.2, 0.1, 2.0]), np.zeros(3), speed_cap=8.0, t0=0.0)
        self.assertIsNotNone(tr)
        self.assertTrue(f.validate(tr, m, 1.15, []))
        self.assertGreater(tr.positions[-1, 0], 1.0)            # moves along the route
        m.add_box(np.array([3.0, -0.5, 0]), np.array([3.6, 0.5, 6]))
        m.set_focus(np.array([0.0, 0.0, 2.0]))
        tr2 = f.trajectory(np.array([0.2, 0.1, 2.0]), np.array([2.0, 0, 0]), speed_cap=8.0, t0=0.1)
        self.assertFalse(f.validate(tr2, m, 1.15, []))
        self.assertEqual(f.blocked_events, 1)
        self.assertIsNone(f.trajectory(np.array([0.0, 6.0, 2.0]), np.zeros(3), 8.0, 0.2))   # too far off route


if __name__ == "__main__":
    unittest.main()
