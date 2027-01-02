"""以背景黑点的已知起点为中心，在差分图上直接估计位移。

fit(train_x, train_y, val_x, val_y) 返回模型和可写入 JSON 的训练记录。
predict(model, x) 返回 float32 的 [N,2] 位移，单位为预处理后的像素。
save(model, path) 和 load(path, device=None) 保存、恢复最终推理模型。

窗口为 uint8 [N,32,32,6]，依次包含 t、t−3 两帧相对背景的差分。
窗口索引 [16,16] 是背景黑点起点四舍五入后的位置。标签为未取整的
真实坐标差 (dx,dy)，右、下为正。该方法需要额外的起点对齐信息。
"""
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BATCH = 1024
EPOCHS = 24
PEAK_LR = .002
SIGMA = .85
FORMAT = 'centered32-v1'


def _views():
    # 反射绕索引 16 进行。直接 flip 会绕 15.5 翻转，使已知起点偏移 1 px。
    v = torch.arange(-16, 16)
    y, x = torch.meshgrid(v, v, indexing='ij')
    coords = torch.stack((x, y), dim=-1).reshape(-1, 2)
    lookups, matrices = [], []
    for transpose in (False, True):
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            matrix = torch.diag(torch.tensor([sx, sy]))
            if transpose:
                matrix = matrix.flip(0)
            # 输出位置逆变换到输入，越界的一列或一行用边界复制。
            src = (coords @ matrix + 16).clamp(0, 31)
            lookups.append(src[:, 1] * 32 + src[:, 0])
            matrices.append(matrix.float())
    return torch.stack(lookups), torch.stack(matrices)


def _conv(inp, out, kernel=3, stride=1):
    return nn.Sequential(nn.Conv2d(inp, out, kernel, stride, padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(out), nn.SiLU())


class Centered(nn.Module):
    def __init__(self):
        super().__init__()
        v = torch.arange(-16, 16, dtype=torch.float32)
        y, x = torch.meshgrid(v, v, indexing='ij')
        radius = (x.square() + y.square()).sqrt()
        # 固定起点先验可帮助区分相邻黑点，不使用终点或图像绝对坐标。
        prior = torch.stack((.2 * torch.exp(-radius.square() / 18), radius / 100), dim=-1)
        self.register_buffer('prior', prior)
        self.register_buffer('grid', torch.stack((x, y), -1)[::2, ::2].reshape(-1, 2))
        self.register_buffer('bias', -.35 * radius[::2, ::2].reshape(-1))
        lookup, transforms = _views()
        self.register_buffer('lookup', lookup, persistent=False)
        self.register_buffer('transforms', transforms, persistent=False)
        self.views = 1
        self.stem = nn.Sequential(_conv(8, 32, 5, 2), _conv(32, 32))
        self.middle = nn.Sequential(_conv(32, 32), _conv(32, 32))
        self.head = nn.Sequential(_conv(32, 32), _conv(32, 32), nn.Conv2d(32, 3, 1))

    def view(self, x, k):
        if k == 0:
            return x
        return x.flatten(1, 2).index_select(1, self.lookup[k]).reshape_as(x)

    def forward(self, x):
        # 保留差分正负两种证据，转换只发生在当前批次。
        image = (x.float() - 127.) / 255.
        image = torch.cat((image, self.prior.expand(len(x), -1, -1, -1)), dim=-1)
        f = self.stem(image.permute(0, 3, 1, 2))
        h = self.head(f + self.middle(f)).float().flatten(2)
        # 2 px 网格预测终点热图，另两通道回归局部连续位移修正。
        logits = h[:, 0] + self.bias
        offsets = self.grid + h[:, 1:].transpose(1, 2)
        pred = (logits.softmax(-1).unsqueeze(-1) * offsets).sum(1)
        return pred, logits


def _check_x(x):
    if x.ndim != 4 or x.shape[1:] != (32, 32, 6) or x.dtype != np.uint8:
        raise ValueError('输入必须是 uint8 [N,32,32,6]')


def _dataset(x, y, device):
    _check_x(x)
    y = np.asarray(y, dtype=np.float32)
    if not len(x) or y.shape != (len(x), 2) or not np.isfinite(y).all():
        raise ValueError('位移标签须为有限值且形状为 [N,2]，请先剔除无效点')
    # 兼容只读 mmap 输入。分块搬运，避免完整窗口的可写内存副本。
    windows = torch.empty(x.shape, dtype=torch.uint8, device=device)
    for start in range(0, len(x), 8192):
        chunk = np.require(x[start:start + 8192], requirements=['C', 'W'])
        windows[start:start + len(chunk)].copy_(torch.from_numpy(chunk))
    return windows, torch.tensor(y, device=device)


def _net(device):
    return Centered().to(device=device, memory_format=torch.channels_last)


def _amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported())


def _loss(model, x, y, k):
    target = y @ model.transforms[k].T
    with _amp(x.device):
        p, logits = model(model.view(x, k))
    # 热图提供定位监督，端点损失用原始连续坐标，窗口外标签也不截断。
    dist2 = (model.grid[None] - target[:, None]).square().sum(-1)
    probs = (-dist2 / (2 * SIGMA**2)).softmax(1)
    ce = -(probs * F.log_softmax(logits, 1)).sum(1)
    error = ((p - target).square().sum(1) + .08**2).sqrt() - .08
    weight = 1. + (target.norm(dim=1) > 2.).float()
    return ((error + .25 * ce) * weight).sum() / weight.sum()


@torch.no_grad()
def _infer(model, x, views):
    # 多视图的向量先变回原图坐标，再按点求均值。
    parts = []
    with _amp(x.device):
        for batch in x.split(BATCH):
            total = 0.
            for k in range(views):
                p, _ = model(model.view(batch, k))
                # 矩阵乘法保持单精度，避免低精度舍入改变 0.5 px 附近的判定。
                with torch.autocast(x.device.type, enabled=False):
                    total = total + p @ model.transforms[k]
            parts.append(total / views)
    return torch.cat(parts)


def _metrics(pred, target):
    length = target.norm(dim=1)
    moving, large = length > .5, length > 2.
    e = (pred - target).norm(dim=1)
    active = pred.norm(dim=1) > .5
    vals = torch.stack([e[large].mean(), e[moving].mean(), e[~moving].mean(),
                        active[~moving].float().mean(), active[moving].float().mean()]).tolist()
    if not all(map(math.isfinite, vals)):
        raise FloatingPointError('验证指标出现非有限值')
    large_epe, motion, still, false_motion, recall = vals
    # 虚动率按比例取值。每增加 1 个百分点，选模分数增加 0.03。
    score = large_epe + .35 * motion + .15 * still + 3. * false_motion
    return dict(large=large_epe, motion=motion, still=still, false_motion=false_motion,
                recall=recall, criterion=score)


@torch.inference_mode(False)
@torch.enable_grad()
def fit(train_x, train_y, val_x, val_y, seed=20270102):
    """仅按验证集选择轮次及推理视图数。训练与推理均使用同一套坐标定义。"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    start = time.monotonic()
    x, y = _dataset(train_x, train_y, device)
    v, z = _dataset(val_x, val_y, device)
    if not ((z.norm(dim=1) > 2.).any() and (z.norm(dim=1) <= .5).any()):
        raise ValueError('验证集应同时包含大位移点和近静止点')
    moving = y.norm(dim=1) > .5
    motion = moving.nonzero().flatten()
    still = (~moving).nonzero().flatten()
    if not len(motion) or not len(still):
        raise ValueError('训练集应同时包含运动点和近静止点')
    # 每轮使用所有运动样本，并从近静止点中无放回地重新抽样。
    n_still = min(len(still), 2 * len(motion))
    rng = torch.Generator(device=device).manual_seed(seed)
    views_rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _net(device)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=.01,
                            fused=device.type == 'cuda')
    steps = math.ceil((len(motion) + n_still) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=PEAK_LR,
                epochs=EPOCHS, steps_per_epoch=steps, pct_start=.08, div_factor=10.,
                final_div_factor=10., cycle_momentum=False)
    history = dict(seed=int(seed), batch=BATCH, epochs=EPOCHS, peak_lr=PEAK_LR,
                   motion_per_epoch=len(motion), still_per_epoch=n_still, sigma_px=SIGMA,
                   selection='large + 0.35*motion + 0.15*still + 3*false_motion',
                   curve=[], inference_candidates=[])
    best = math.inf
    for epoch in range(1, EPOCHS + 1):
        model.train()
        chosen = torch.randperm(len(still), generator=rng, device=device)[:n_still]
        ids = torch.cat([motion, still[chosen]])
        ids = ids[torch.randperm(len(ids), generator=rng, device=device)]
        losses = []
        for idx in ids.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = _loss(model, x.index_select(0, idx), y[idx], views_rng.randrange(8))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
            sched.step()
            losses.append(loss.detach() * len(idx))
        model.eval()
        val = _metrics(_infer(model, v, 1), z)
        train_loss = torch.stack(losses).sum().item() / len(ids)
        if not math.isfinite(train_loss):
            raise FloatingPointError('出现非有限训练损失')
        history['curve'].append(dict(epoch=epoch, train_loss=train_loss, **val))
        if val['criterion'] < best:
            best = val['criterion']
            history['epoch'] = epoch
            winner = {k: t.detach().clone() for k, t in model.state_dict().items()}
        if epoch == 1 or epoch % 4 == 0:
            print(f"居中热图 {epoch}/{EPOCHS} 验证大位移 {val['large']:.3f} px "
                  f"运动 {val['motion']:.3f} px 虚动 {val['false_motion']:.3%} "
                  f"累计 {time.monotonic()-start:.1f} 秒", flush=True)
    model.load_state_dict(winner)
    for count in (1, 4, 8):
        val = _metrics(_infer(model, v, count), z)
        history['inference_candidates'].append(dict(views=count, **val))
    pick = min(history['inference_candidates'], key=lambda row: row['criterion'])
    model.views = pick['views']
    history.update(views=model.views, criterion=pick['criterion'], val=pick,
                   elapsed_seconds=time.monotonic() - start)
    return model.eval(), history


@torch.inference_mode()
def predict(model, x):
    """按输入顺序输出二维位移，不使用标签、绝对起点或额外图像。"""
    _check_x(x)
    out = np.empty((len(x), 2), dtype=np.float32)
    model.eval()
    for start in range(0, len(x), 8192):
        chunk = np.require(x[start:start + 8192], requirements=['C', 'W'])
        data = torch.from_numpy(chunk).to(model.grid.device)
        out[start:start + len(data)] = _infer(model, data, model.views).cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError('出现非有限位移预测')
    return out


def save(model, path):
    """仅保存推理权重和视图配置，先写临时文件再原子替换。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(dict(format=FORMAT, views=model.views, weights=weights), tmp)
    tmp.replace(path)


def load(path, device=None):
    """按指定设备恢复推理模型，默认优先选择 CUDA。"""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['format'] != FORMAT or state['views'] not in (1, 4, 8):
        raise ValueError('模型版本或视图配置不符')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    with torch.random.fork_rng(devices=[]):
        model = _net(device)
    model.load_state_dict(state['weights'], strict=True)
    model.views = state['views']
    return model.eval()
