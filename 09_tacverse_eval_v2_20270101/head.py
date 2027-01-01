"""在原 marker_study 目录用 bash launch.sh ../marker_eval_v2_20270101/head.py 运行。
冻结第 150 轮 Teacher，直接预测背景黑点到当前帧的二维位移。
训练样本只有背景、当前帧和前 3 帧，短轨迹伪标签可能出现跳点和漏检。
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT), str(Path.cwd())]
import markers as M
import models as E

assert Path(M.__file__).resolve() == OUT / 'markers.py'
assert Path(E.__file__).resolve() == Path.cwd() / 'models.py'
CFG = dict(seed=20270101, epochs=24, batch=2048, lr=0.001, weight_decay=0.01,
           motion_threshold_px=0.5, motion_weight=5., beta_px=0.25, static_weight=0.25,
           teacher='第 150 轮冻结，输入原始 6 通道差分缓存',
           features='所在块与双线性插值的特征、全图与块内坐标，16 像素块',
           train_reference='背景→t-3→t 短轨迹伪标签，保留末帧匹配且邻域残差 ≤ 6 px 的点',
           val_reference='原稀疏时间锚点及末 7 帧，保留末帧匹配且邻域残差 ≤ 6 px 的点',
           selection='验证集运动点平均 EPE + 0.25 × 静止点平均 EPE（按点汇总）',
           columns=['bg_x', 'bg_y', 'pred_x', 'pred_y'])


def reference(tag, i):
    # 逐个样本读取，避免长时间持有整批文件的内存映射。
    a = E.getframes(tag, i)
    b, _ = M.detect(a[0])
    if tag not in ('train', 'val'):
        return b, None
    if tag == 'train':
        assert len(a) == 3
        seq = [a[2], a[1]]
    else:
        t = E.manifest[tag][i]['frame']
        times = sorted(set([t, t - 3] + list(range(max(0, t - 6), t + 1)) +
                           np.linspace(0, t, 13, dtype=int).tolist()))
        assert len(a) == len(times) + 3
        seq = a[3:][np.asarray(times) >= 3]
    p, valid, err, *_ = M.track(b, seq)
    valid &= err <= 6.
    delta = p - b
    delta[~valid] = np.nan
    return b, delta


def gather(tokens, points):
    # 像素中心在整数坐标。块中心为 7.5、23.5……，边缘取最近特征。
    n, length, channels = tokens.shape
    assert (length, channels) == (300, 768)
    xy = torch.as_tensor(np.vstack(points), device='cuda', dtype=torch.float32) + .5
    grid = xy / 16
    image = torch.as_tensor(np.repeat(np.arange(n), list(map(len, points))), device='cuda')

    def lookup(col, row):
        index = row.clamp(0, 19) * 15 + col.clamp(0, 14)
        return tokens[image, index].float()

    center = lookup(*grid.long().unbind(1))
    x, y = (grid - .5).floor().long().unbind(1)
    u, v = ((grid - .5) - (grid - .5).floor()).split(1, dim=1)
    top = torch.lerp(lookup(x, y), lookup(x + 1, y), u)
    bottom = torch.lerp(lookup(x, y + 1), lookup(x + 1, y + 1), u)
    interp = torch.lerp(top, bottom, v)
    pos = 2 * grid / grid.new_tensor([15, 20]) - 1
    local = 2 * grid.frac() - 1
    return torch.cat([center, interp, pos, local], dim=1)


@torch.no_grad()
def extract(enc, tag):
    rows = E.manifest[tag]
    points, labels, features = [], [], []
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        slots = [r['slot'] for r in batch]
        x = torch.from_numpy(E.cache[slots]).cuda().float() / 255
        tokens = E.features(enc, x)
        for i in range(start, start + len(batch)):
            b, delta = reference(tag, i)
            points.append(b)
            if delta is not None:
                labels.append(delta)
        features.append(gather(tokens, points[start:]))
        if len(points) % 256 == 0 or len(points) == len(rows):
            print(tag, '提取特征', len(points), '/', len(rows), flush=True)
    y = torch.as_tensor(np.vstack(labels), device='cuda', dtype=torch.float32) if labels else None
    return torch.cat(features), y, points


def motion(y):
    return y.norm(dim=1) > CFG['motion_threshold_px']


def supervised(data):
    x, y, points = data
    valid = torch.isfinite(y).all(dim=1)
    x, y = x[valid], y[valid]
    counts = dict(frames=len(points), points=len(valid), valid=len(y), moving=int(motion(y).sum()))
    assert 0 < counts['moving'] < counts['valid']
    return x, y, counts


def fit(train, val):
    tx, ty, tc = supervised(train)
    vx, vy, vc = supervised(val)
    CFG.update(train=tc, val=vc, manifest_sha256=E.tr.sha256(Path('manifest.json')),
               markers_sha256=E.tr.sha256(OUT / 'markers.py'))
    print('训练及验证样本', tc, vc, flush=True)
    net = nn.Sequential(nn.Linear(tx.shape[1], 192), nn.GELU(),
                        nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 2)).cuda()
    CFG['network'] = str(net)
    (OUT / 'head_config.json').write_text(json.dumps(CFG, indent=2, ensure_ascii=False))
    opt = torch.optim.AdamW(net.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG['epochs'], eta_min=1e-5)
    wt = 1. + (CFG['motion_weight'] - 1.) * motion(ty).float()
    moving = motion(vy)
    best, curve = float('inf'), []
    for epoch in range(1, CFG['epochs'] + 1):
        net.train()
        total = tx.new_zeros(())
        for ids in torch.randperm(len(tx), device='cuda').split(CFG['batch']):
            pred = net(tx[ids])
            err = F.smooth_l1_loss(pred, ty[ids], beta=CFG['beta_px'], reduction='none').mean(1)
            numerator = (wt[ids] * err).sum()
            loss = numerator / wt[ids].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += numerator.detach()
        net.eval()
        with torch.no_grad():
            e = (net(vx) - vy).norm(dim=1)
            m, s = float(e[moving].mean()), float(e[~moving].mean())
        score = m + CFG['static_weight'] * s
        row = dict(epoch=epoch, train_loss=float(total / wt.sum()), lr=opt.param_groups[0]['lr'],
                   val_moving_epe=m, val_static_epe=s, val_score=score)
        assert all(np.isfinite(v) for v in row.values()), row
        print(row, flush=True)
        curve.append(row)
        if score < best:
            best, selected = score, row
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        scheduler.step()
    net.load_state_dict(weights)
    torch.save(dict(state_dict=weights, config=CFG, selected=selected), OUT / 'head_best.pt')
    (OUT / 'head_curve.json').write_text(json.dumps(dict(selected=selected, curve=curve), indent=2))
    print('验证集选定', selected, flush=True)
    return net.eval()


@torch.no_grad()
def predict(net, tag, data, output):
    x, _, points = data
    delta = net(x).cpu().numpy()
    assert np.isfinite(delta).all()
    start = 0
    for i, b in enumerate(points):
        pred = b + delta[start:start + len(b)]
        output[f'{tag}_{i}'] = np.column_stack([b, pred])
        start += len(b)
    assert start == len(delta)


def main():
    random.seed(CFG['seed'])
    np.random.seed(CFG['seed'])
    torch.manual_seed(CFG['seed'])
    assert len(E.manifest['train']) == 2048
    enc, decoder = E.load()
    del decoder
    train, val = extract(enc, 'train'), extract(enc, 'val')
    net = fit(train, val)
    del train
    output = {}
    predict(net, 'val', val, output)
    for tag in ('test', 'diag'):
        predict(net, tag, extract(enc, tag), output)
    np.savez_compressed(OUT / 'head_predictions.npz', **output)
    print('保存预测帧数', len(output), flush=True)


if __name__ == '__main__':
    main()
