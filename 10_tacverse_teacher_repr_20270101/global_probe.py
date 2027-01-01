"""用全局特征判别一帧内有明显位移的标记点比例是否达到 5%。"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
FRACTION = 0.05
LAMBDAS = np.logspace(-6, 3, 10)
REPEATS = 5000
SEED = 20270103


def labels(data, split):
    ratios = np.asarray(data[split + '_y'], dtype=np.float64).reshape(-1)
    if not len(ratios) or not np.all((ratios >= 0) & (ratios <= 1)):
        raise ValueError(f'{split} 运动点比例必须非空且在 0 到 1 之间')
    y = ratios >= FRACTION
    if split != 'holdout' and np.unique(y).size != 2:
        raise ValueError(f'{split} 需要同时有正负样本')
    return ratios, y


def features(data, split, name, y):
    key = f'{split}_{name}'
    x = np.asarray(data[key], dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != len(y) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError(f'{key} 要求每个样本一行，特征非空且均为有限数值')
    return x


def auc(y, scores):
    # 正负样本打分相等时记半分。支持批量计算重抽样的 AUC。
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        return None
    ranks = rankdata(scores, axis=-1, method='average')
    return (ranks[..., y].sum(axis=-1) - pos * (pos + 1) / 2) / (pos * neg)


def auc_ci(y, scores):
    # 假设留出集每个样本来自不同序列。各特征组复用相同的抽样方案。
    if np.unique(y).size < 2:
        return None
    rng = np.random.default_rng(SEED)
    positive, negative = scores[y], scores[~y]
    ordered = np.arange(len(y)) < len(positive)
    values = []
    for i in range(0, REPEATS, 256):
        size = min(256, REPEATS - i)
        a = rng.choice(positive, (size, len(positive)))
        b = rng.choice(negative, (size, len(negative)))
        values.append(auc(ordered, np.column_stack([a, b])))
    return np.percentile(np.concatenate(values), [2.5, 97.5]).tolist()


def choose_threshold(y, scores):
    # 相同分数不得拆开。候选包括相邻分数中点、全判阳性和全判阴性。
    order = np.argsort(scores, kind='stable')
    s = scores[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(s) > 0) + 1, len(y)]
    unique = s[cuts[:-1]]
    mid = (unique[:-1] + unique[1:]) / 2
    thresholds = np.r_[unique[0], np.maximum(mid, np.nextafter(unique[:-1], np.inf)),
                       np.nextafter(unique[-1], np.inf)]
    p, n = int(y.sum()), int((~y).sum())
    fn = np.r_[0, np.cumsum(y[order])][cuts]
    tp, tn = p - fn, cuts - fn
    # 整数比较消除舍入导致的同分歧义。先比平衡准确率，再比两率的较小值。
    best = np.lexsort((np.abs(thresholds - .5), -np.minimum(tp*n, tn*p), -(tp*n + tn*p)))[0]
    return float(thresholds[best])


def evaluate(y, scores, threshold):
    pred = scores >= threshold
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    p, n = int(y.sum()), int((~y).sum())
    sens = tp / p if p else None
    spec = tn / n if n else None
    return dict(auc=float(auc(y, scores)) if p and n else None,
                balanced_accuracy=(sens + spec) / 2 if p and n else None,
                sensitivity=sens, specificity=spec, tp=tp, tn=tn, fp=n-tn, fn=p-tp)


def fit(x, y, val_x, val_y):
    if x.shape[1] != val_x.shape[1]:
        raise ValueError('验证与训练的特征维数不一致')
    # 仅在训练集标准化。两类各占总权重一半，截距不参与惩罚。
    mu, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.
    z = (x - mu) / scale
    w = np.where(y, .5 / y.sum(), .5 / (~y).sum())
    center = w @ z
    root_w = np.sqrt(w)
    u, singular, vt = svd((z - center) * root_w[:, None], full_matrices=False)
    target = u.T @ ((y.astype(float) - .5) * root_w)
    # 一次分解求整个正则路径，所有参数只依据训练和验证确定。
    coefs = vt.T @ ((singular * target)[:, None] / (singular[:, None] ** 2 + LAMBDAS))
    val_scores = ((val_x - mu) / scale - center) @ coefs + .5
    areas = auc(val_y, val_scores.T)
    winner = int(np.flatnonzero(areas == areas.max())[-1])
    score = val_scores[:, winner]
    cutoff = choose_threshold(val_y, score)
    info = dict(dim=x.shape[1], ridge_lambda=float(LAMBDAS[winner]), threshold=cutoff,
                val_auc_grid=areas.tolist(), val=evaluate(val_y, score, cutoff))
    return info, (mu, scale, center, coefs[:, winner])


def run(data):
    names = sorted(k[6:] for k in data.files if k.startswith('train_') and k != 'train_y')
    if not names:
        raise ValueError('缺少训练特征')
    _, y = labels(data, 'train')
    _, val_y = labels(data, 'val')
    reports, models = {}, {}
    for name in names:
        reports[name], models[name] = fit(features(data, 'train', name, y), y,
                                          features(data, 'val', name, val_y), val_y)

    fractions, hold_y = labels(data, 'holdout')
    columns = dict(holdout_id=np.arange(len(hold_y)), motion_fraction=fractions, label=hold_y.astype(int))
    for name, (mu, scale, center, coef) in models.items():
        x = features(data, 'holdout', name, hold_y)
        if x.shape[1] != len(mu):
            raise ValueError(f'{name} 留出与训练的特征维数不一致')
        score = ((x - mu) / scale - center) @ coef + .5
        threshold = reports[name]['threshold']
        metrics = evaluate(hold_y, score, threshold)
        metrics['auc_ci95'] = auc_ci(hold_y, score)
        reports[name]['holdout'] = metrics
        columns['score_' + name] = score
        columns['pred_' + name] = (score >= threshold).astype(int)

    counts = {key: dict(n=len(v), positive=int(v.sum()), negative=int((~v).sum()))
              for key, v in [('train', y), ('val', val_y), ('holdout', hold_y)]}
    config = dict(label='有效参考点中位移 > 0.5 px 的占比 ≥ 5%。仅描述运动，不能解释为接触或滑移。',
                  training='训练集逐列标准化，类别各占一半权重，最小化加权均方误差加 λ 乘系数平方和，截距不惩罚。',
                  lambdas=LAMBDAS.tolist(), selection='验证 AUC 最大，同分取较大 λ。验证平衡准确率最高的阈值中，先取敏感度与特异度的较小值最大者，再取最接近 0.5 者。',
                  scores='分数为未经概率校准的岭回归输出。分数 ≥ 阈值判正。各指标为 0–1 比例，缺失类别时无法计算的项为 null。',
                  uncertainty='留出集按类别分别有放回抽样，取 AUC 的 2.5 和 97.5 百分位。假设每行来自独立序列，模型保持固定。',
                  repeats=REPEATS, seed=SEED)
    return dict(config=config, counts=counts, results=reports), columns


if __name__ == '__main__':
    with np.load(ROOT / 'features_global.npz', allow_pickle=False) as data:
        report, columns = run(data)
    (ROOT / 'global.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    with (ROOT / 'global_scores.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
    print(report['counts'])
    for name, result in report['results'].items():
        print(name, result['holdout'])
