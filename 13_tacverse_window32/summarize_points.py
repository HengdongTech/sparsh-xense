"""运行 python summarize_points.py [--ref ep150_3] [--tag holdout]。

读取 data/{tag}.npz 和 runs/*/{tag}.npy。summary 为按点汇总，sequences 每行一条
序列，pairs 的差值为候选减参考。区间固定读出结果，在完整序列上配对有放回重抽。
位移分箱用真值长度，左开右闭。比例范围为 0 到 1，空分母留空并记有效重抽次数。
方向误差只统计真值和预测均超过 0.5 px 的点，两个模型的有效点数可以不同。
"""
import argparse
import csv
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np


ROOT = Path(__file__).resolve().parent
SEED, REPEATS = 20270104, 5000
COUNTS = {'n_motion': 'motion', 'n_still': 'still', 'n_large': 'large',
          'n_2_4': 'epe_2_4', 'n_4_8': 'epe_4_8', 'n_gt8': 'epe_gt8', 'angle_n': 'angle_deg'}
UNITS = {'false_motion': 'fraction', 'recall': 'fraction', 'within1': 'fraction',
         'angle_deg': 'deg'}


def draw_weights(n):
    """第一行为全样本，随后 5000 行与 P0 相同，末尾的单位阵用于逐序列导出。"""
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(0, n, size=(REPEATS, n))
    sampled += np.arange(REPEATS)[:, None] * n
    repeated = np.bincount(sampled.ravel(), minlength=REPEATS*n).reshape(REPEATS, n)
    return np.vstack((np.ones(n), repeated, np.eye(n)))


def percentiles(errors, groups, weights):
    """按每个运动点所在序列被抽中的次数，精确复现展开后 np.percentile 的线性插值。"""
    result = np.full((len(weights), 2), np.nan)
    if not len(errors):
        return result.T
    order = np.argsort(errors)
    errors, groups = errors[order], groups[order]
    # 按块构造累计频数，避免一次为全部重抽样展开所有运动点。
    chunk = max(1, 1_000_000 // len(errors))
    for start in range(0, len(weights), chunk):
        cdf = np.cumsum(weights[start:start+chunk, groups], axis=1)
        n = cdf[:, -1]
        valid = n > 0
        for j, q in enumerate((.50, .95)):
            rank = (n - 1) * q
            floor = np.floor(rank)
            lo = errors[np.argmax(cdf > floor[:, None], axis=1)]
            hi = errors[np.argmax(cdf > np.ceil(rank)[:, None], axis=1)]
            vals = lo + (hi-lo) * (rank-floor)
            result[start:start+len(n), j] = np.where(valid, vals, np.nan)
    return result.T


def evaluate(y, p, groups, weights):
    """与 p0_readout._local_stats 对齐。重抽后合并每条序列的分子和分母再算均值。"""
    length = np.linalg.norm(y, axis=1)
    mag = np.linalg.norm(p, axis=1)
    error = np.linalg.norm(p-y, axis=1)
    moving, positive = length > .5, mag > .5
    still = ~moving
    both = moving & positive
    angle = np.zeros(len(y))
    cos = (y[both]*p[both]).sum(1) / (length[both]*mag[both])
    angle[both] = np.degrees(np.arccos(cos.clip(-1, 1)))

    measures = {
        'large': (length > 2, error),
        'epe_2_4': ((length > 2) & (length <= 4), error),
        'epe_4_8': ((length > 4) & (length <= 8), error),
        'epe_gt8': (length > 8, error),
        'motion': (moving, error),
        'small': (moving & (length <= 2), error),
        'still': (still, error),
        'false_motion': (still, positive),
        'drift': (still, mag),
        'recall': (moving, positive),
        'within1': (moving, error <= 1),
        'angle_deg': (both, angle),
    }
    columns = []
    for mask, value in measures.values():
        idx = groups[mask]
        columns.append(np.bincount(idx, minlength=weights.shape[1]))
        columns.append(np.bincount(idx, weights=value[mask], minlength=weights.shape[1]))
    totals = weights @ np.column_stack(columns)
    counts, sums = totals[:, ::2], totals[:, 1::2]
    means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    sizes = dict(zip(measures, counts.T))
    scores = dict(zip(measures, means.T))
    scores['p50'], scores['p95'] = percentiles(error[moving], groups[moving], weights)
    sizes['p50'] = sizes['p95'] = sizes['motion']
    return scores, sizes


def finite(x):
    return float(x) if np.isfinite(x) else None


def summary(result, i):
    scores, sizes = result
    counts = {name: int(sizes[metric][i]) for name, metric in COUNTS.items()}
    return dict(n=counts['n_motion']+counts['n_still'], **counts,
                **{name: finite(values[i]) for name, values in scores.items()})


def paired_rows(key, ref, n, result, baseline):
    scores, sizes = result
    refs, ref_sizes = baseline
    for metric, values in scores.items():
        delta = values[:REPEATS+1] - refs[metric][:REPEATS+1]
        valid = delta[1:][np.isfinite(delta[1:])]
        lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None)
        yield dict(key=key, baseline=ref, metric=metric, unit=UNITS.get(metric, 'px'),
                   n_traces=n, n_used=int(sizes[metric][0]), n_ref=int(ref_sizes[metric][0]),
                   estimate=finite(values[0]), reference=finite(refs[metric][0]),
                   delta=finite(delta[0]), ci_low=lo, ci_high=hi, n_boot=len(valid))


def write_table(path, rows):
    temporary = path.with_suffix('.partial')
    with temporary.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', default='ep150_3')
    parser.add_argument('--tag', default='holdout')
    args = parser.parse_args()
    tag = args.tag
    if not tag or Path(tag).name != tag or tag in ('.', '..'):
        parser.error('请传入数据集名称，不要包含路径')
    with np.load(ROOT / 'data' / f'{tag}.npz', allow_pickle=False) as data:
        y, ids, xy = data['y'].astype(float), data['ids'].reshape(-1), data['xy']
    if (not len(ids) or y.shape != (len(ids), 2) or len(xy) != len(ids)
            or not np.isfinite(y).all() or not np.isfinite(xy).all()
            or (ids.dtype.kind in 'fc' and not np.isfinite(ids).all())):
        raise ValueError('真值、序列编号、点坐标不对齐或包含无效值')
    seq_ids, groups = np.unique(ids, return_inverse=True)
    paths = {d.name: d/f'{tag}.npy' for d in (ROOT/'runs').iterdir() if (d/f'{tag}.npy').is_file()}
    if args.ref not in paths:
        parser.error(f'未找到参考预测 runs/{args.ref}/{tag}.npy')
    weights = draw_weights(len(seq_ids))
    summaries, pairs, sequences = [], [], []
    for key in [args.ref, *sorted(paths.keys() - {args.ref})]:
        p = np.load(paths[key], allow_pickle=False)
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError(f'预测形状与真值不一致或包含无效值，文件为 {paths[key]}')
        result = evaluate(y, p, groups.ravel(), weights)
        if key == args.ref:
            baseline = result
        summaries.append(dict(key=key, n_sequences=len(seq_ids), **summary(result, 0)))
        pairs.extend(paired_rows(key, args.ref, len(seq_ids), result, baseline))
        for i, seq_id in enumerate(seq_ids, start=REPEATS+1):
            sequences.append(dict(key=key, seq_id=seq_id, **summary(result, i)))
    for name, rows in [('summary', summaries), ('pairs', pairs), ('sequences', sequences)]:
        write_table(ROOT/f'{tag}_{name}.csv', rows)
    print(f'{tag} 共 {len(seq_ids)} 条序列、{len(ids)} 个点、{len(paths)} 个方案，已完成 {REPEATS} 次配对重抽')


if __name__ == '__main__':
    main()
