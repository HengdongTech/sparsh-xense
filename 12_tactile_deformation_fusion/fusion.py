"""融合冻结的 C 组图块特征和居中 CNN 的位移与热图。坐标、位移均以像素为单位。"""
import torch
from torch import nn
from torch.nn import functional as F


def marker_features(patches, ids, xy):
    """按起点提取全图均值、所在图块和双线性插值特征。每帧 20×15 个图块。"""
    if patches.shape[1:] != (300, 768):
        raise ValueError("需要形状为 [帧数, 300, 768] 的图块特征")
    uv = (xy.float() + 0.5) / 16
    pos = 2 * uv / uv.new_tensor([15, 20]) - 1
    local = 2 * uv.frac() - 1

    def sample(x, y):
        return patches[ids, y.clamp(0, 19) * 15 + x.clamp(0, 14)].float()

    center = sample(*uv.long().unbind(1))
    corner = (uv - 0.5).floor()
    x, y = corner.long().unbind(1)
    u, v = (uv - 0.5 - corner).split(1, dim=1)
    top = torch.lerp(sample(x, y), sample(x + 1, y), u)
    bottom = torch.lerp(sample(x, y + 1), sample(x + 1, y + 1), u)
    nearby = torch.lerp(top, bottom, v)
    return patches.float().mean(1)[ids], torch.cat([center, nearby, pos, local], 1)


class FusionHead(nn.Module):
    """学习对原 32×32 CNN 预测的修正。初始输出严格等于原位移。"""

    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.GELU())
        self.marker = nn.Sequential(nn.LayerNorm(1540), nn.Linear(1540, 128), nn.GELU())
        self.local = nn.Sequential(nn.Linear(258, 64), nn.GELU())
        self.readout = nn.Sequential(nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, scene, marker, heatmap, delta):
        local = self.local(torch.cat([heatmap, delta / 16], dim=1))
        hidden = torch.cat([self.scene(scene), self.marker(marker), local], dim=1)
        return delta + self.readout(hidden)


def loss_fn(prediction, target):
    """按参考位移分档加权，静止点也参与训练。"""
    length = target.norm(dim=1)
    weight = 1.0 + 4 * (length > .5) + 11 * (length > 2) + 8 * (length > 4)
    error = F.smooth_l1_loss(prediction, target, beta=.25, reduction="none").mean(1)
    return (error * weight).sum() / weight.sum()


@torch.no_grad()
def metrics(prediction, target):
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("预测或标签出现非有限值")
    n = target.norm(dim=1)
    error = (prediction - target).norm(dim=1)
    result = {}
    for name, mask in {"motion": n > .5, "large": n > 2, "gt8": n > 8, "gt12": n > 12}.items():
        result[name + "_count"] = int(mask.sum())
        result[name] = error[mask].mean().item() if result[name + "_count"] else None
    still = n <= .5
    result["false_motion"] = (prediction[still].norm(dim=1) > .5).float().mean().item() if still.any() else None
    return result
