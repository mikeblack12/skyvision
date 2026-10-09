"""Active NIR on/off differencing: alignment, near-field mask, wire detection."""
import unittest

import numpy as np

from skyvision.perception import active_nir as A


class TestActiveNIR(unittest.TestCase):
    def test_phase_shift_recovers_motion(self):
        lit, unlit, _ = A.synth_pair(wire=False, shift=(2.3, -1.6), seed=1)
        r = A.difference(lit, unlit)
        self.assertLess(np.hypot(r.shift[0] + 2.3, r.shift[1] - 1.6), 0.4)

    def test_camouflaged_wire_found_only_with_lamp(self):
        lit, unlit, mask = A.synth_pair(wire_range=3.0, seed=2, angle_deg=20)
        r = A.difference(lit, unlit)
        segs = A.find_wires(r.diff, r.noise)
        self.assertEqual(len(segs), 1)
        self.assertGreater(mask[tuple(segs[0].pixels.T)].mean(), 0.5)
        self.assertGreater(segs[0].length_px, 200)
        # the same wire in the passive (unlit) frame alone: not found
        from scipy import ndimage
        hp = unlit - ndimage.gaussian_filter(unlit, 4)
        self.assertEqual(A.find_wires(hp, np.median(np.abs(hp)) * 1.4826), [])

    def test_no_wire_no_detection(self):
        for sd in range(3):
            lit, unlit, _ = A.synth_pair(wire=False, seed=10 + sd, shift=(1.0, 2.0))
            r = A.difference(lit, unlit)
            self.assertEqual(A.find_wires(r.diff, r.noise), [])
            self.assertLess(r.near_mask.mean(), 0.01)

    def test_range_interval_and_hazard_points(self):
        i0, rho, rng = 2.0, 0.35, 4.0
        lo, hi = A.range_interval(i0 * rho / rng ** 2, i0)
        self.assertLess(lo, rng)
        self.assertGreater(hi, rng)
        seg = A.LineSegment(np.array([100.0, 120.0]), np.array([220.0, 100.0]), 122.0, i0 * rho / rng ** 2,
                            np.zeros((0, 2), int))
        K = np.array([[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]])
        pts = A.wire_hazard_points(seg, K, np.eye(3), np.zeros(3), i0)
        self.assertEqual(pts.shape[1], 4)
        np.testing.assert_allclose(np.linalg.norm(pts[:, :3], axis=1), lo, rtol=1e-6)   # near end: conservative
        self.assertTrue(np.all(pts[:, 3] == 0.6))

    def test_flood_toggler_pairs_frames(self):
        class FakeDevice:
            def __init__(self):
                self.calls = []

            def setIrFloodLightIntensity(self, v):
                self.calls.append(v)

            def setIrLaserDotProjectorIntensity(self, v):
                pass

        dev = FakeDevice()
        tog = A.OakDFloodToggler(dev, intensity=0.5)
        pairs = [tog.push(np.full((4, 4), float(k)), k) for k in range(6)]
        self.assertIn(0.5, dev.calls)
        self.assertIn(0.0, dev.calls)
        got = [p for p in pairs if p is not None]
        self.assertGreaterEqual(len(got), 2)


if __name__ == "__main__":
    unittest.main()
