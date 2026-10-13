"""Robustness of the runtime against bad inputs and failing stages, and
exactness of the fast paths that replaced slower code."""
import unittest

import numpy as np
from scipy import ndimage

from skyvision.core.config import MapConfig, load_config
from skyvision.core.types import HealthReport
from skyvision.mapping.voxel_map import VoxelMap
from skyvision.runtime.pipeline import Autonomy
from skyvision.safety.cbf import HalfPlane, _enum_projection, solve_qp_projection
from skyvision.vehicle.sim import SimVehicle, World


def autonomy():
    cfg = load_config(None)
    w = World.random_forest(10, (4, 30, -10, 10), seed=0)
    v = SimVehicle(w, np.array([0.0, 0.0, 2.0]))
    a = Autonomy(cfg, v)
    a.set_goal(np.array([30.0, 0.0, 2.0]))
    return a, v


H = HealthReport(stamp=0.0, vio=1.0, depth_valid_fraction=1.0)


class TestBadInputs(unittest.TestCase):
    def test_corrupted_point_clouds_never_raise(self):
        a, v = autonomy()
        bad = {"nan/inf/absurd": np.array([[np.nan, 0, 0], [5, 0, 2], [np.inf, 1, 1], [1e9, 0, 0]]),
               "empty": np.zeros((0, 3)), "wrong shape": np.zeros((5, 2)), "none": None,
               "mixed list": [[1, 2, 3], [4, 5, "x"]]}
        for name, p in bad.items():
            a.perception_update(0.1, v.p.copy(), p, [], H)
            a.lidar_update(0.1, v.p.copy(), p)
            a.plan_step(0.1)
            cmd = a.control_step(0.1)
            self.assertTrue(np.all(np.isfinite(cmd.velocity)), name)
        self.assertEqual(a.faults, {})
        self.assertGreater(a.bad_points, 0)
        # the one valid return of the first cloud reached the safety filter
        self.assertTrue(np.all(np.isfinite(a.raw_points)))

    def test_misaligned_side_data_is_dropped_not_guessed(self):
        a, v = autonomy()
        from skyvision.perception.materials import default_classifier
        a.enable_materials(default_classifier(), ground_z=0.0)
        pts = np.array([[5.0, 0.0, 2.0], [np.nan, 0, 0], [6.0, 1.0, 2.0]])
        post = np.full((2, 6), 1 / 6)                       # wrong length for 3 points
        a.perception_update(0.1, v.p.copy(), pts, [], H, material_posterior=post)
        self.assertEqual(a.faults, {})

    def test_non_finite_state_holds_position(self):
        a, v = autonomy()
        v.p[:] = np.nan
        self.assertIsNone(a.plan_step(0.1))
        cmd = a.control_step(0.1)
        self.assertEqual(cmd.source, "fault_hold")
        np.testing.assert_array_equal(cmd.velocity, 0.0)
        self.assertGreater(a.faults.get("state", 0), 0)

    def test_failing_stage_is_contained(self):
        a, v = autonomy()

        def boom(*_a, **_k):
            raise RuntimeError("planner bug")
        a.planner.plan = boom
        a.perception_update(0.1, v.p.copy(), np.array([[5.0, 0.0, 2.0]]), [], H)
        self.assertIsNone(a.plan_step(0.1))
        cmd = a.control_step(0.1)
        self.assertTrue(np.all(np.isfinite(cmd.velocity)))
        self.assertEqual(a.faults.get("planning"), 1)
        self.assertIn("planner bug", a.last_fault[2])


class TestFastPathsAreExact(unittest.TestCase):
    def test_kdtree_distance_equals_distance_transform(self):
        rng = np.random.default_rng(0)
        vm = VoxelMap(MapConfig(resolution=0.25, size_xy=30, size_z=6))
        occ = rng.random(vm.shape) < 0.002
        vm.log_odds[occ] = 3.0
        vm.observed[:] = True
        vm.set_focus(np.array([0.0, 0.0, 2.0]))
        q = rng.uniform([-15, -15, 0], [15, 15, 6], (4000, 3))
        lo, hi = vm._window()
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        edt = ndimage.distance_transform_edt(~(vm.observed[sl] & (vm.log_odds[sl] > vm._p_occ_thresh))) * vm.res
        ref = edt[tuple((vm.world_to_index(q) - lo).T)]
        np.testing.assert_allclose(vm.distance(q), ref, atol=1e-5)

    def test_distance_cache_survives_free_space_updates_only(self):
        vm = VoxelMap(MapConfig(resolution=0.25, size_xy=20, size_z=6))
        vm.set_focus(np.zeros(3))
        vm.integrate(np.array([0, 0, 2.0]), np.array([[5.0, 0, 2.0]]))
        vm.distance(np.zeros((1, 3)))
        n = vm.rebuilds
        vm.integrate(np.array([0, 0, 2.0]), np.zeros((0, 3)), free_endpoints=np.array([[0, 5.0, 2.0]]))
        vm.distance(np.zeros((1, 3)))
        self.assertEqual(vm.rebuilds, n)                  # free space only: no rebuild
        vm.integrate(np.array([0, 0, 2.0]), np.array([[0.0, -5, 2.0]] * 3))
        d = vm.distance(np.array([[0.0, -4.0, 2.0]]))[0]
        self.assertGreater(vm.rebuilds, n)                # new obstacle: rebuilt
        self.assertLess(d, 1.1)

    def test_safety_qp_is_exact(self):
        from scipy.optimize import minimize
        rng = np.random.default_rng(3)
        for _ in range(300):
            m = int(rng.integers(1, 33))
            A = rng.normal(size=(m, 3))
            A /= np.linalg.norm(A, axis=1, keepdims=True)
            b = np.abs(rng.uniform(-0.5, 3, m))
            u0 = rng.normal(0, 4, 3)
            u, ok = solve_qp_projection(u0, [HalfPlane(x, y) for x, y in zip(A, b)])
            self.assertTrue(ok)
            self.assertLessEqual(float(np.max(A @ u - b)), 1e-6)
            ref = minimize(lambda x: np.sum((x - u0) ** 2), np.zeros(3), jac=lambda x: 2 * (x - u0),
                           constraints=[{"type": "ineq", "fun": lambda x: b - A @ x, "jac": lambda x: -A}],
                           method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
            self.assertLessEqual(np.sum((u - u0) ** 2), ref.fun + 1e-6)

    def test_enumeration_reports_infeasible(self):
        A = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
        b = np.array([-1.0, -1.0])                         # x <= -1 and x >= 1
        self.assertIsNone(_enum_projection(np.zeros(3), A, b))


if __name__ == "__main__":
    unittest.main()
