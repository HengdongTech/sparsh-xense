"""仅依赖 PyTorch 的 CPU 单元测试。"""
import unittest

import torch

from fusion import FusionHead, loss_fn, marker_features, metrics


class FusionTests(unittest.TestCase):
    def test_interpolation_and_frame_alignment(self):
        # 相邻中心之间应插值，图像边缘应钳制到该帧的边界图块。
        patches = torch.arange(600).reshape(2, 300, 1).expand(-1, -1, 768).float()
        ids = torch.tensor([0, 1, 0, 1])
        xy = torch.tensor([[0., 0.], [7.5, 7.5], [15.5, 15.5], [239., 319.]])
        scene, marker = marker_features(patches, ids, xy)
        self.assertEqual(tuple(marker.shape), (4, 1540))
        torch.testing.assert_close(scene[:, 0], torch.tensor([149.5, 449.5, 149.5, 449.5]))
        torch.testing.assert_close(marker[:, 768], torch.tensor([0., 300., 8., 599.]))

    def test_residual_and_gradient(self):
        torch.manual_seed(101)
        head = FusionHead()
        inputs = (torch.randn(6, 768), torch.randn(6, 1540),
                  torch.randn(6, 256).softmax(1), torch.randn(6, 2))
        torch.testing.assert_close(head(*inputs), inputs[-1], rtol=0, atol=0)
        target = torch.tensor([[0., 0.], [1., 0.], [3., 0.], [6., 0.], [9., 0.], [14., 0.]])
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss_fn(head(*inputs), target).backward()
            opt.step()
        for side in (head.scene, head.marker, head.local):
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in side.parameters()))

    def test_thresholds(self):
        y = torch.tensor([[.5, 0.], [2., 0.], [8., 0.], [12., 0.]])
        pred = y.clone()
        pred[0, 0] = .6
        m = metrics(pred, y)
        self.assertEqual([m[k + "_count"] for k in ("motion", "large", "gt8", "gt12")], [3, 2, 1, 0])
        self.assertEqual(m["false_motion"], 1.)
        self.assertIsNone(m["gt12"])
        with self.assertRaises(ValueError):
            metrics(pred * float("nan"), y)


if __name__ == "__main__":
    unittest.main()
