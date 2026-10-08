import time
import unittest

import numpy as np

from skyvision.core.config import Config, MapConfig, PlannerConfig, SafetyConfig, load_config
from skyvision.core.types import HealthReport, IntegrityLevel, ObjectClass, Track, VelocityCommand
from skyvision.mapping.voxel_map import VoxelMap
from skyvision.planning.exploration import Breadcrumbs, score_frontiers, tour_order
from skyvision.planning.global_planner import GlobalPlanner
from skyvision.planning.local_planner import LocalPlanner, PlannerInput
from skyvision.planning.mpc import TrackingMPC
from skyvision.planning.speed_governor import SpeedGovernor, max_safe_speed, stopping_distance
from skyvision.safety.cbf import CBFSafetyFilter, HalfPlane, solve_qp_projection
from skyvision.safety.geofence import (Geofence, Zone, load_signed_zones, point_in_polygon, sign_zones)
from skyvision.safety.supervisor import Action, Supervisor


def small_map(res=0.2, size=20.0, z=6.0):
    return VoxelMap(MapConfig(resolution=res, size_xy=size, size_z=z, max_range=15.0))


class TestGovernor(unittest.TestCase):
    def test_spec_table(self):
        # values quoted in the design spec (a=6, t=0.1, margin=2)
        for r, v in [(20, 14.1), (12, 10.4), (8, 7.9), (6, 6.4), (3, 2.9)]:
            self.assertAlmostEqual(max_safe_speed(r, 6.0, 0.1, 2.0), v, delta=0.06)
        v = max_safe_speed(20, 6.0, 0.1, 2.0)
        self.assertAlmostEqual(stopping_distance(v, 6.0, 0.1) + 2.0, 20.0, places=6)
        self.assertEqual(max_safe_speed(1.0, 6, 0.1, 2.0), 0.0)

    def test_health_lowers_cap(self):
        g = SpeedGovernor(Config().governor)
        good = g.cap(HealthReport(0.0))
        bad = g.cap(HealthReport(0.0, depth_valid_fraction=0.4))
        night = g.cap(HealthReport(0.0), night=True)
        self.assertGreater(good, bad)
        self.assertLess(night, 7.0)


class TestMap(unittest.TestCase):
    def test_integrate_and_esdf(self):
        m = small_map()
        o = np.array([0.0, 0.0, 2.0])
        wall = np.array([[5.0, y, z] for y in np.linspace(-2, 2, 41) for z in np.linspace(1, 3, 21)])
        for _ in range(3):
            m.integrate(o, wall)
        self.assertTrue(m.is_known(np.array([[2.0, 0.0, 2.0]]))[0])
        d = m.distance(np.array([[3.0, 0.0, 2.0], [0.0, 0.0, 2.0]]))
        self.assertAlmostEqual(float(d[0]), 2.0, delta=0.25)
        self.assertAlmostEqual(float(d[1]), 5.0, delta=0.25)
        self.assertEqual(float(m.distance(np.array([[100.0, 0, 0]]))[0]), 0.0)   # outside map = unsafe

    def test_free_rays_and_frontiers(self):
        m = small_map()
        o = np.array([0.0, 0.0, 2.0])
        ends = np.array([[6.0, y, 2.0] for y in np.linspace(-3, 3, 31)])
        m.integrate(o, np.zeros((0, 3)), free_endpoints=ends)
        self.assertTrue(m.is_known(np.array([[4.0, 0.0, 2.0]]))[0])
        self.assertFalse(m.occupied.any())
        self.assertGreater(len(m.frontiers(min_cluster=3)), 0)


class TestPlanners(unittest.TestCase):
    def _wall_map(self, gap=False):
        m = small_map(size=30.0)
        m.mark_known_free(np.array([-14, -14, 0.2]), np.array([14, 14, 5.8]))
        if gap:
            m.add_box(np.array([5, -14, 0]), np.array([5.4, -1.2, 6]))
            m.add_box(np.array([5, 1.2, 0]), np.array([5.4, 14, 6]))
        else:
            m.add_box(np.array([5, -3, 0]), np.array([5.4, 3, 6]))
        return m

    def test_local_avoids_wall(self):
        m = self._wall_map()
        lp = LocalPlanner(PlannerConfig())
        inp = PlannerInput(np.array([0.0, 0, 2]), np.zeros(3), np.array([12.0, 0, 2]), 4.0, [])
        tr = lp.plan(inp, m)
        self.assertTrue(tr.feasible)
        self.assertGreater(float(m.distance(tr.positions).min()), 0.8)

    def test_people_clearance(self):
        m = small_map(size=30.0)
        m.mark_known_free(np.array([-14, -14, 0.2]), np.array([14, 14, 5.8]))
        lp = LocalPlanner(PlannerConfig())
        person = Track(1, ObjectClass.PERSON, np.array([8.0, 0, 2, 0, 0, 0]), np.eye(6) * 0.01,
                       np.array([0.6, 0.6, 1.8]), 0.0)
        inp = PlannerInput(np.array([0.0, 0, 2]), np.zeros(3), np.array([16.0, 0, 2]), 3.0, [person])
        tr = lp.plan(inp, m)
        self.assertTrue(tr.feasible)
        d = np.linalg.norm(tr.positions - person.position, axis=1).min()
        self.assertGreater(d, 5.0)          # 5 m people clearance respected
        # already inside the keep-out: every move is refused and the vehicle brakes
        close = Track(2, ObjectClass.PERSON, np.array([3.0, 0, 2, 0, 0, 0]), np.eye(6) * 0.01,
                      np.array([0.6, 0.6, 1.8]), 0.0)
        tr2 = lp.plan(PlannerInput(np.array([0.0, 0, 2]), np.zeros(3), np.array([16.0, 0, 2]), 3.0, [close]), m)
        self.assertFalse(tr2.feasible)
        self.assertEqual(tr2.label, "emergency_stop")

    def test_global_through_gap(self):
        m = self._wall_map(gap=True)
        gp = GlobalPlanner(m, inflate=0.6)
        path = gp.plan(np.array([0.0, 0, 2]), np.array([10.0, 0, 2]))
        self.assertGreater(len(path), 5)
        self.assertGreater(float(m.distance(np.array(path)).min()), 0.5)
        c = gp.cost_to_go(np.array([[0.0, 0, 2], [8.0, 0, 2]]))
        self.assertGreater(c[0], c[1])
        self.assertAlmostEqual(c[0], 10.0, delta=1.5)

    def test_mpc_tracks(self):
        mpc = TrackingMPC(horizon=20, dt=0.05)
        ref_p = np.array([[0.05 * (k + 1) * 2.0, 0, 0] for k in range(20)])
        ref_v = np.tile([2.0, 0, 0], (20, 1))
        acc = mpc.solve(np.zeros(3), np.zeros(3), ref_p, ref_v)
        self.assertGreater(acc[0, 0], 0)
        self.assertLessEqual(np.linalg.norm(acc, axis=1).max(), 6.0 + 1e-9)

    def test_exploration(self):
        order = tour_order(np.zeros(3), [np.array([10.0, 0, 0]), np.array([1.0, 0, 0]), np.array([5.0, 0, 0])])
        self.assertEqual(order, [1, 2, 0])
        g = score_frontiers([np.array([5.0, 0, 0, 50]), np.array([5.0, 0, 0, 5])], np.zeros(3), 0.0)
        self.assertEqual(g[0].gain, 50)
        b = Breadcrumbs(spacing=1.0)
        for x in np.linspace(0, 5, 51):
            b.update(np.array([x, 0, 0]))
        self.assertEqual(len(b.crumbs), 6)
        self.assertAlmostEqual(b.return_path()[0][0], 5.0)


class TestCBF(unittest.TestCase):
    def test_qp_matches_bruteforce(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            cons = [HalfPlane(rng.normal(size=3), rng.uniform(-0.5, 1.0)) for _ in range(4)]
            u0 = rng.normal(size=3) * 3
            u, ok = solve_qp_projection(u0, cons, iters=2000)
            if not ok:
                continue
            A = np.array([c.a for c in cons]); b = np.array([c.b for c in cons])
            self.assertTrue(np.all(A @ u <= b + 1e-5))
            # no feasible random point is closer to u0
            for _ in range(300):
                z = u + rng.normal(size=3) * 0.3
                if np.all(A @ z <= b):
                    self.assertGreaterEqual(np.linalg.norm(z - u0) + 1e-6, np.linalg.norm(u - u0))

    def test_obstacle_braking(self):
        f = CBFSafetyFilter(robot_radius=0.4, margin=0.6, gamma=1.5, a_max=6.0)
        pts = np.array([[3.0, y, z] for y in np.linspace(-1, 1, 11) for z in np.linspace(-1, 1, 11)])
        out = f.filter(VelocityCommand(0, np.array([5.0, 0, 0])), np.zeros(3), pts)
        self.assertLess(out.velocity[0], 3.1)          # gamma*h = 1.5*2.0
        self.assertTrue(f.last_active)
        side = f.filter(VelocityCommand(0, np.array([0.0, 2.0, 0])), np.zeros(3), pts)
        np.testing.assert_allclose(side.velocity, [0, 2.0, 0], atol=0.2)   # tangential motion allowed
        inside = f.filter(VelocityCommand(0, np.zeros(3)), np.array([2.4, 0, 0]), pts)
        self.assertLess(inside.velocity[0], 0.0)       # inside margin: retreat

    def test_speed_cap(self):
        f = CBFSafetyFilter()
        out = f.filter(VelocityCommand(0, np.array([10.0, 0, 0])), np.zeros(3), np.zeros((0, 3)), speed_cap=3.0)
        self.assertAlmostEqual(np.linalg.norm(out.velocity), 3.0)


class TestGeofence(unittest.TestCase):
    def setUp(self):
        sq = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
        self.fence = Geofence([Zone("site", sq, 0, 120, True),
                               Zone("nfz", np.array([[40, 40], [60, 40], [60, 60], [40, 60]], float), 0, 500, False)])

    def test_margins(self):
        self.assertTrue(point_in_polygon(np.array([50, 10]), self.fence.zones[0].polygon))
        ok, m, _ = self.fence.check(np.array([10.0, 50, 50]), sigma_xy=0.0, speed=0.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(m, 10.0)
        ok, _, name = self.fence.check(np.array([50.0, 50, 50]), 0.0, 0.0)
        self.assertFalse(ok)
        self.assertEqual(name, "nfz")

    def test_uncertainty_shrinks_area(self):
        p = np.array([10.0, 20, 50])
        self.assertTrue(self.fence.check(p, sigma_xy=1.0, speed=0.0)[0])
        self.assertFalse(self.fence.check(p, sigma_xy=4.0, speed=0.0)[0])   # 3 sigma = 12 m > 10 m

    def test_constraints_stop_crossing(self):
        f = CBFSafetyFilter()
        p = np.array([2.0, 50, 50])
        cons = self.fence.constraints(p, sigma_xy=0.0)
        out = f.filter(VelocityCommand(0, np.array([-5.0, 0, 0])), p, np.zeros((0, 3)), extra=cons)
        self.assertGreaterEqual(out.velocity[0], -2.0 - 1e-6)   # gamma(=1) * margin(=2)
        p2 = np.array([38.0, 50, 50])                             # 2 m from the NFZ
        out2 = f.filter(VelocityCommand(0, np.array([5.0, 0, 0])), p2, np.zeros((0, 3)),
                        extra=self.fence.constraints(p2, 0.0))
        self.assertLessEqual(out2.velocity[0], 2.0 + 1e-6)

    def test_signed_zone_file(self):
        key = b"k" * 32
        payload = {"expires_unix": time.time() + 3600, "zones": [
            {"name": "a", "polygon_enu": [[0, 0], [1, 0], [1, 1]], "z_min": 0, "z_max": 100, "keep_in": True}]}
        doc = sign_zones(payload, key)
        self.assertEqual(len(load_signed_zones(doc, key)), 1)
        doc["payload"]["zones"][0]["z_max"] = 1000
        with self.assertRaises(ValueError):
            load_signed_zones(doc, key)
        expired = sign_zones({**payload, "expires_unix": 1.0}, key)
        with self.assertRaises(ValueError):
            load_signed_zones(expired, key)


class TestSupervisor(unittest.TestCase):
    def test_downgrade_immediate_upgrade_hysteresis(self):
        s = Supervisor(SafetyConfig(hysteresis_s=3.0))
        self.assertEqual(s.step(HealthReport(0.0)).level, IntegrityLevel.NOMINAL)
        d = s.step(HealthReport(0.1, thermal_ok=False))
        self.assertEqual(d.level, IntegrityLevel.DEGRADED)
        self.assertEqual(d.speed_scale, 0.5)
        self.assertEqual(s.step(HealthReport(1.0)).level, IntegrityLevel.DEGRADED)
        self.assertEqual(s.step(HealthReport(3.5)).level, IntegrityLevel.DEGRADED)
        self.assertEqual(s.step(HealthReport(4.1)).level, IntegrityLevel.NOMINAL)

    def test_no_depth_safe_stop_and_return(self):
        cfg = SafetyConfig(no_depth_safe_stop_s=0.3, recover_timeout_s=10.0)
        s = Supervisor(cfg)
        self.assertEqual(s.step(HealthReport(0.0, depth_valid_fraction=0.0)).level, IntegrityLevel.CONSERVATIVE)
        d = s.step(HealthReport(0.31, depth_valid_fraction=0.0))
        self.assertEqual(d.level, IntegrityLevel.SAFE_STOP)
        self.assertEqual(d.action, Action.HOVER)
        d = s.step(HealthReport(11.0, depth_valid_fraction=0.0), localized=True)
        self.assertEqual(d.action, Action.RETURN_BREADCRUMBS)
        d = s.step(HealthReport(11.1, depth_valid_fraction=0.0), localized=False, area_below_clear=True)
        self.assertEqual(d.action, Action.LAND_IN_PLACE)

    def test_heartbeat_loss(self):
        s = Supervisor(SafetyConfig(heartbeat_timeout_s=0.5))
        s.step(HealthReport(0.0))
        d = s.step(HealthReport(0.6, companion_heartbeat=False))
        self.assertEqual(d.level, IntegrityLevel.FC_FAILSAFE)
        self.assertEqual(d.action, Action.HANDOFF_FC)


class TestConfig(unittest.TestCase):
    def test_load_and_reject_unknown(self):
        import pathlib
        import tempfile
        root = pathlib.Path(__file__).resolve().parents[1]
        cfg = load_config(root / "configs" / "fixed_wing.yaml")
        self.assertEqual(cfg.airframe, "fixed_wing")
        self.assertEqual(cfg.stereo.baseline, 3.0)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
            fh.write("planner:\n  bogus: 1\n")
        with self.assertRaises(KeyError):
            load_config(fh.name)


if __name__ == "__main__":
    unittest.main()


class TestLayerConsistency(unittest.TestCase):
    def test_planners_respect_cbf_margin(self):
        """Regression: a planner clearance below the CBF minimum distance makes
        the vehicle deadlock at the filter boundary (found in SIL, seed 3)."""
        from skyvision.runtime.pipeline import Autonomy
        from skyvision.vehicle.sim import SimVehicle, World
        auto = Autonomy(Config(), SimVehicle(World(), np.zeros(3)))
        self.assertGreater(auto.planner.hard_clearance, auto.cbf.d_min)
        self.assertGreater(auto.global_planner.inflate, auto.cbf.d_min)

    def test_heading_and_visibility(self):
        from skyvision.runtime.pipeline import Autonomy
        from skyvision.vehicle.sim import SimVehicle, World
        auto = Autonomy(Config(), SimVehicle(World(), np.zeros(3)))
        v, yr = auto._heading_and_visibility(np.array([3.0, 0, 0]), yaw=np.pi / 2)   # facing north, moving east
        self.assertLess(yr, 0)                                   # turn right toward travel
        self.assertAlmostEqual(np.linalg.norm(v[:2]), auto.blind_speed)  # slow while blind
        v2, yr2 = auto._heading_and_visibility(np.array([3.0, 0, 0]), yaw=0.0)
        self.assertAlmostEqual(yr2, 0.0)
        self.assertAlmostEqual(v2[0], 3.0)


class TestPlanHysteresis(unittest.TestCase):
    def test_keeps_previous_plan_when_nearly_as_good(self):
        """Regression: near-equal options flipping each replan made the
        vehicle dither in place (found in SIL, seed 0)."""
        m = small_map(size=30.0)
        m.mark_known_free(np.array([-14, -14, 0.2]), np.array([14, 14, 5.8]))
        lp = LocalPlanner(PlannerConfig())
        inp = PlannerInput(np.array([0.0, 0, 2]), np.zeros(3), np.array([10.0, 0, 2]), 3.0, [])
        first = lp.plan(inp, m)
        # pretend last cycle chose a slightly worse but still feasible option
        alt = [t for t in [lp.evaluate(*lp._rollout(inp.position, inp.velocity, v), v, l, inp, m)
                           for v, l in lp.candidate_velocities(inp)] if t.feasible and t.label != first.label]
        near = min(alt, key=lambda t: abs(t.cost - first.cost))
        lp.last_best = near
        again = lp.plan(inp, m)
        if near.cost <= first.cost + max(lp.switch_margin_abs, lp.switch_margin_rel * abs(first.cost)):
            self.assertEqual(again.label, near.label)
        else:
            self.assertEqual(again.label, first.label)
