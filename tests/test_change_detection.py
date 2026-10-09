"""Change detection against a remembered map: new objects are found, ground
returns and edge noise are not reported, removed objects are found whole."""
import unittest

import numpy as np

from skyvision.core.config import MapConfig
from skyvision.mapping.change_detection import ChangeDetector
from skyvision.mapping.voxel_map import VoxelMap


def pole(x, y, r=0.3, z0=0.0, z1=3.0, step=0.1):
    pts = []
    for z in np.arange(z0, z1, step):
        for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            pts.append([x + r * np.cos(a), y + r * np.sin(a), z])
    return np.array(pts)


def ground(x0, x1, y0, y1, step=0.1):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, 0.03)]


def fresh_map():
    return VoxelMap(MapConfig(resolution=0.2, size_xy=12.0, size_z=4.0))


def remembered(vm, known_pole=(3.0, 3.0)):
    """Prior: everything observed, ground occupied, one remembered pole."""
    occ = np.zeros(vm.shape, bool)
    obs = np.ones(vm.shape, bool)
    occ[:, :, 0] = True
    idx = vm.world_to_index(pole(*known_pole))
    occ[tuple(idx[vm.in_bounds(idx)].T)] = True
    return occ, obs


class TestChangeDetection(unittest.TestCase):
    def test_new_pole_detected_and_ground_ignored(self):
        vm = fresh_map()
        occ, obs = remembered(vm)
        cd = ChangeDetector(vm, occ, obs)
        for k in range(3):
            cd.update(0.1 * k, np.vstack([pole(-2.0, 1.0), ground(-5, 5, -5, 5)]))
        app = cd.appeared()
        self.assertEqual(len(app), 1, [c.as_dict() for c in app])
        self.assertLess(np.hypot(app[0].centroid[0] + 2.0, app[0].centroid[1] - 1.0), 0.4)
        self.assertGreaterEqual(app[0].centroid[2], 0.5)

    def test_unchanged_world_reports_nothing(self):
        vm = fresh_map()
        occ, obs = remembered(vm)
        cd = ChangeDetector(vm, occ, obs)
        rng = np.random.default_rng(0)
        for k in range(5):
            noisy = pole(3.0, 3.0) + rng.normal(0, 0.05, (len(pole(3.0, 3.0)), 3))
            cd.update(0.1 * k, np.vstack([noisy, ground(-5, 5, -5, 5)]))
        self.assertEqual(cd.appeared(), [])

    def test_single_return_is_not_a_change(self):
        vm = fresh_map()
        occ, obs = remembered(vm)
        cd = ChangeDetector(vm, occ, obs)
        cd.update(0.0, pole(-2.0, 1.0))        # seen once only: below min_hits
        self.assertEqual(cd.appeared(), [])

    def test_removed_pole_found_but_edge_erosion_is_not(self):
        vm = fresh_map()
        occ, obs = remembered(vm)
        cd = ChangeDetector(vm, occ, obs)
        obj = occ.copy()
        obj[:, :, 0] = False
        vm.observed[:] = True
        vm.log_odds[:] = np.where(occ, 2.0, -1.0)
        # grazing rays clear a single column on the pole's edge
        edge = np.argwhere(obj)
        col = edge[edge[:, 0] == edge[:, 0].max()][:, :2][0]
        vm.log_odds[col[0], col[1], :] = -1.0
        self.assertEqual(cd.scan_disappeared(1.0), [])
        # the whole pole is now seen as free space
        vm.log_odds[obj] = -1.0
        gone = cd.scan_disappeared(2.0)
        self.assertEqual(len(gone), 1)
        self.assertLess(np.hypot(gone[0].centroid[0] - 3.0, gone[0].centroid[1] - 3.0), 0.4)

    def test_near_route_query(self):
        vm = fresh_map()
        occ, obs = remembered(vm)
        cd = ChangeDetector(vm, occ, obs)
        for k in range(3):
            cd.update(0.1 * k, pole(-2.0, 1.0))
        route = np.c_[np.linspace(-5, 5, 50), np.zeros(50), np.full(50, 1.5)]
        self.assertEqual(len(cd.near_route(route, radius=1.0)), 1)
        self.assertEqual(cd.near_route(route + [0, -4.0, 0], radius=1.0), [])


if __name__ == "__main__":
    unittest.main()
