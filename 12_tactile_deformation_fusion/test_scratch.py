"""在 CPU 复核从头训练的坐标、裁窗与各路梯度。"""
import unittest
import torch
from torch import nn
from scratch import flip_and_crop, selection, DualEncoder, objective


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(6, 768, 16, 16)

    def forward_features(self, x):
        return {"x_norm_patchtokens": self.proj(x).flatten(2).transpose(1, 2)}


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(6, 258)
        self.register_buffer("grid", torch.randn(256, 2))

    def forward(self, x):
        out = self.layer(x.float().mean((1, 2)) / 255)
        return out[:, :2], out[:, 2:]


class ScratchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.img = torch.randint(256, (2, 6, 320, 240), dtype=torch.uint8)
        self.ids = torch.tensor([1, 0, 1])
        self.xy = torch.tensor([[0., 0.], [95., 120.], [239., 319.]], dtype=torch.float64)
        self.y = torch.tensor([[3., -4.], [1., .1], [0., 0.]])

    def test_flip(self):
        centers = self.img[self.ids, :, self.xy[:, 1].long(), self.xy[:, 0].long()]
        for h in (False, True):
            for v in (False, True):
                _, x, _, xy, y = flip_and_crop(self.img, self.ids, self.xy, self.y, h, v)
                torch.testing.assert_close(x[:, 16, 16], centers)
                torch.testing.assert_close(y, self.y * torch.tensor([(-1)**h, (-1)**v]))
                self.assertEqual(xy[0].tolist(), [239.*h, 319.*v])

    def test_scratch_first_step(self):
        net = DualEncoder(TinyViT(), TinyCNN())
        batch = flip_and_crop(self.img, self.ids, self.xy, self.y)
        objective(net, batch).backward()
        for module in (net.vit, net.cnn, net.fusion):
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                and p.grad.norm() > 0 for p in module.parameters()))

    def test_penalty(self):
        self.assertAlmostEqual(selection(dict(large=1., motion=.5, false_motion=.0221)), 1.35)
