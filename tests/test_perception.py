import unittest

import numpy as np

from skyvision.calibration.camera import (Extrinsics, OnlineRotationRefiner, PinholeCamera,
                                          normalized_mutual_information, reproject_to_reference,
                                          thermal_intrinsics_at)
from skyvision.core.timesync import SensorTiming, TimeSync, so3_exp, so3_log
from skyvision.core.types import (Detection2D, Detection3D, Frame, ImuSample, Modality, ObjectClass)
from skyvision.perception.depth_fusion import fit_scale_shift, fuse_depth, mono_to_metric
from skyvision.perception.lifting import lift_detection, merge_detections
from skyvision.perception.quality import compute_quality, max_exposure_for_blur
from skyvision.perception.stereo import StereoMatcher
from skyvision.perception.thermal import FfcMonitor, ThermalNormalizer
from skyvision.perception.tracker import Tracker3D


class TestTimeSync(unittest.TestCase):
    def test_correction_and_pairing(self):
        ts = TimeSync({Modality.RGB: SensorTiming(0.005, 0.010),
                       Modality.THERMAL: SensorTiming(0.020, 0.0, 0.010)}, max_pair_gap=0.02)
        ts.add_frame(Frame(Modality.RGB, 0, np.zeros((2, 2))), raw_stamp=1.010)      # -> 1.000
        ts.add_frame(Frame(Modality.THERMAL, 0, np.zeros((2, 2))), raw_stamp=1.035)  # -> 1.005
        pair = ts.pair(Modality.RGB, Modality.THERMAL)
        self.assertIsNotNone(pair)
        self.assertAlmostEqual(pair[0].stamp, 1.000, places=6)
        self.assertAlmostEqual(pair[2], -0.005, places=6)
        ts.add_frame(Frame(Modality.RGB, 0, np.zeros((2, 2))), raw_stamp=1.110)
        self.assertIsNone(ts.pair(Modality.RGB, Modality.THERMAL))   # 95 ms gap rejected

    def test_gyro_integration(self):
        ts = TimeSync({})
        w = np.array([0.0, 0.0, 1.0])
        for i in range(201):
            ts.add_imu(ImuSample(i * 0.005, w, np.zeros(3)))
        R = ts.integrate_rotation(0.1, 0.6)
        np.testing.assert_allclose(so3_log(R), [0, 0, 0.5], atol=1e-6)
        np.testing.assert_allclose(ts.integrate_rotation(0.6, 0.1), R.T, atol=1e-9)

    def test_so3_roundtrip(self):
        w = np.array([0.3, -0.2, 0.1])
        np.testing.assert_allclose(so3_log(so3_exp(w)), w, atol=1e-9)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.cam = PinholeCamera(64, 48, 50, 50, 32, 24)

    def test_project_unproject(self):
        depth = np.full((48, 64), 5.0)
        pts = self.cam.unproject(depth).reshape(-1, 3)
        uv, ok = self.cam.project(pts)
        self.assertTrue(ok[np.arange(len(ok)) % 64 < 63].all() or ok.mean() > 0.95)
        u, v = np.meshgrid(np.arange(64), np.arange(48))
        np.testing.assert_allclose(uv[ok, 0], u.reshape(-1)[ok], atol=1e-6)

    def test_reproject_identity(self):
        rng = np.random.default_rng(0)
        img = rng.random((48, 64))
        out = reproject_to_reference(img, self.cam, np.full((48, 64), 4.0), self.cam, Extrinsics())
        np.testing.assert_allclose(out[2:-2, 2:-2], img[2:-2, 2:-2], atol=1e-5)

    def test_intrinsics_lut(self):
        a = PinholeCamera(640, 512, 800, 800, 320, 256)
        b = PinholeCamera(640, 512, 820, 820, 322, 256)
        mid = thermal_intrinsics_at(30.0, {20.0: a, 40.0: b})
        self.assertAlmostEqual(mid.fx, 810.0)
        self.assertEqual(thermal_intrinsics_at(-5, {20.0: a, 40.0: b}).fx, 800)

    def test_nmi_prefers_alignment(self):
        rng = np.random.default_rng(1)
        a = rng.random((60, 60))
        self.assertGreater(normalized_mutual_information(a, a), normalized_mutual_information(a, np.roll(a, 7, 1)))

    def test_refiner_bounded(self):
        r = OnlineRotationRefiner(Extrinsics(), bound_deg=0.15, step_deg=0.1, confirm_windows=1, min_gain=-1.0)
        rng = np.random.default_rng(2)
        rgb = rng.random((48, 64))
        for _ in range(3):
            r.update(rgb, self.cam, rgb, self.cam, np.full((48, 64), 5.0))
        # min_gain=-1 forces a move every window; the second exceeds the bound
        self.assertTrue(r.fault)
        self.assertLessEqual(np.linalg.norm(so3_log(r.current.R)), np.deg2rad(0.15) + 1e-9)


class TestStereo(unittest.TestCase):
    def test_known_disparity(self):
        rng = np.random.default_rng(0)
        h, w, d = 60, 120, 8
        right = (rng.random((h, w + d)) * 255).astype(np.float32)
        left = right[:, :w].copy()
        right = right[:, d:d + w]
        # left[x] == right[x - d]  <=> right[:, x] = base[x + d]
        m = StereoMatcher(fx=500, baseline=0.1, max_disp=16, block=5, backend="numpy")
        res = m.compute(left, right)
        roi = (slice(5, -5), slice(20, -5))
        self.assertGreater(res.valid[roi].mean(), 0.9)
        np.testing.assert_allclose(np.median(res.disparity[roi][res.valid[roi]]), d, atol=0.2)
        np.testing.assert_allclose(np.nanmedian(res.depth[roi]), 500 * 0.1 / d, rtol=0.03)

    def test_textureless_invalid(self):
        flat = np.full((40, 80), 100.0)
        res = StereoMatcher(500, 0.1, max_disp=8, backend="numpy").compute(flat, flat)
        self.assertLess(res.valid_fraction(), 0.05)


class TestDepthFusion(unittest.TestCase):
    def test_scale_fit_and_fusion(self):
        rng = np.random.default_rng(0)
        true = rng.uniform(2, 30, (50, 50)).astype(np.float32)
        rel_inv = (1 / true - 0.01) / 2.5           # metric_inv = 2.5 rel + 0.01
        stereo = np.where(true < 12, true * (1 + rng.normal(0, 0.01, true.shape)), np.nan)
        fit = fit_scale_shift(rel_inv, stereo, np.isfinite(stereo))
        self.assertTrue(fit.ok)
        self.assertAlmostEqual(fit.scale, 2.5, delta=0.1)
        mono = mono_to_metric(rel_inv, fit)
        self.assertLess(np.nanmedian(np.abs(mono - true) / true), 0.03)
        fused, sigma = fuse_depth(stereo, np.full_like(true, 0.05), mono)
        self.assertTrue(np.isfinite(fused).all())
        far = true > 12
        np.testing.assert_allclose(fused[far], mono[far], rtol=1e-5)


class TestThermalAndQuality(unittest.TestCase):
    def test_normalizer(self):
        n = ThermalNormalizer()
        raw = np.array([n.lo_count, (n.lo_count + n.hi_count) / 2, n.hi_count + 500], dtype=np.uint16)
        np.testing.assert_allclose(n(raw), [0, 0.5, 1.0], atol=1e-3)
        self.assertAlmostEqual(float(n.to_celsius(np.array([31315]))[0]), 40.0, places=2)

    def test_ffc_freeze(self):
        m = FfcMonitor(settle_s=0.1)
        rng = np.random.default_rng(0)
        a = rng.integers(0, 16000, (8, 8)).astype(np.uint16)
        self.assertTrue(m.update(a, 0.0))
        self.assertFalse(m.update(a, 0.033))     # identical = frozen
        self.assertFalse(m.update(rng.integers(0, 16000, (8, 8)), 0.066))   # settling
        self.assertTrue(m.update(rng.integers(0, 16000, (8, 8)), 0.2))

    def test_quality(self):
        rng = np.random.default_rng(0)
        good = compute_quality(rng.random((120, 160)))
        dark = compute_quality(np.full((120, 160), 0.002))
        self.assertTrue(good.usable())
        self.assertFalse(dark.usable())
        self.assertEqual(len(good.as_vector()), 6)
        self.assertAlmostEqual(max_exposure_for_blur(2.0, 500.0, 2.0), 0.002)


class TestLiftingTracking(unittest.TestCase):
    def test_merge_thermal_redundancy(self):
        fused = [Detection2D(np.array([0, 0, 10, 20.]), ObjectClass.PERSON, 0.5)]
        thermal = [Detection2D(np.array([1, 1, 10, 20.]), ObjectClass.PERSON, 0.9, "thermal"),
                   Detection2D(np.array([50, 50, 60, 70.]), ObjectClass.ANIMAL, 0.7, "thermal"),
                   Detection2D(np.array([80, 80, 90, 90.]), ObjectClass.VEHICLE, 0.9, "thermal")]
        out = merge_detections(fused, thermal)
        self.assertEqual(len(out), 2)                 # person merged, animal added, vehicle ignored
        self.assertAlmostEqual(out[0].score, 0.9)
        self.assertEqual(out[1].source, "thermal")

    def test_lift(self):
        cam = PinholeCamera(100, 100, 100, 100, 50, 50)
        depth = np.full((100, 100), 20.0)
        depth[40:60, 45:55] = 8.0                     # object in front of background
        det = Detection2D(np.array([45, 40, 55, 60.]), ObjectClass.PERSON, 0.9)
        d3 = lift_detection(det, depth, cam, Extrinsics(), 0.0)
        np.testing.assert_allclose(d3.center, [0, 0, 8.0], atol=0.05)

    def test_tracker_velocity(self):
        tr = Tracker3D(confirm_hits=3)
        for k in range(30):
            t = k * 0.1
            tr.update([Detection3D(np.array([1.0 * t, 5.0, 0.0]), np.ones(3), ObjectClass.PERSON, 0.9, t)], t)
        conf = tr.confirmed()
        self.assertEqual(len(conf), 1)
        np.testing.assert_allclose(conf[0].velocity, [1, 0, 0], atol=0.15)
        path = conf[0].predict_path(1.0)
        self.assertEqual(len(path), 10)

    def test_tracker_class_gating(self):
        tr = Tracker3D()
        tr.update([Detection3D(np.zeros(3), np.ones(3), ObjectClass.PERSON, 0.9, 0.0)], 0.0)
        tr.update([Detection3D(np.zeros(3), np.ones(3), ObjectClass.VEHICLE, 0.9, 0.1)], 0.1)
        self.assertEqual(len(tr.tracks), 2)


if __name__ == "__main__":
    unittest.main()
