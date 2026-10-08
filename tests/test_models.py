"""Network tests. Skipped automatically when PyTorch is not installed."""
import unittest

try:
    import torch
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TestFusionNet(unittest.TestCase):
    def setUp(self):
        from skyvision.models.fusion_net import FusionNetConfig, MultiSpectralNet
        torch.manual_seed(0)
        self.net = MultiSpectralNet(FusionNetConfig(dim=32, heads=4, thermal_transformer_blocks=1))
        self.rgb = torch.randn(2, 3, 128, 160)
        self.th = torch.rand(2, 1, 128, 160)
        self.q = torch.rand(2, 2, 6)

    def test_shapes(self):
        self.net.eval()
        o = self.net(self.rgb, self.th, self.q)
        self.assertEqual(tuple(o["inv_depth"].shape), (2, 1, 128, 160))
        self.assertEqual(tuple(o["seg"].shape), (2, 12, 128, 160))
        self.assertEqual([d["stride"] for d in o["det"]], [8, 16, 32])
        self.assertEqual(tuple(o["det"][0]["cls"].shape), (2, 7, 16, 20))

    def test_missing_modality_gate(self):
        self.net.eval()
        o = self.net(self.rgb, self.th, self.q, rgb_valid=torch.tensor([True, True]),
                     th_valid=torch.tensor([False, True]))
        g = o["gates"][16]
        self.assertTrue(torch.allclose(g[0, 1], torch.zeros_like(g[0, 1]), atol=1e-6))
        self.assertTrue(torch.allclose(g.sum(1), torch.ones_like(g.sum(1)), atol=1e-5))

    def test_losses_and_backward(self):
        from skyvision.models.losses import depth_loss, det_loss, seg_loss
        self.net.train()
        o = self.net(self.rgb, self.th, self.q)
        depth = torch.rand(2, 1, 128, 160) * 20 + 1
        targets = [{"boxes": torch.tensor([[10.0, 10, 60, 90]]), "labels": torch.tensor([0])},
                   {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]
        loss = depth_loss(o["inv_depth"], o["depth_logvar"], depth) + \
            seg_loss(o["seg"], torch.randint(0, 12, (2, 128, 160))) + \
            sum(det_loss(o["det"], targets).values())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_lora_merge_equivalence(self):
        self.net.eval()
        params = self.net.enable_lora(r=4)
        for p in params:
            if p.dim() == 2:
                torch.nn.init.normal_(p, std=0.01)
        before = self.net(self.rgb, self.th, self.q)["inv_depth"]
        self.net.merge_lora()
        after = self.net(self.rgb, self.th, self.q)["inv_depth"]
        self.assertTrue(torch.allclose(before, after, atol=1e-4))

    def test_decode(self):
        from skyvision.models.fusion_net import decode_detections
        self.net.eval()
        res = decode_detections(self.net(self.rgb, self.th, self.q)["det"], score_thr=0.0, max_det=5)
        self.assertEqual(len(res), 2)
        self.assertLessEqual(len(res[0]["boxes"]), 5)


if __name__ == "__main__":
    unittest.main()
