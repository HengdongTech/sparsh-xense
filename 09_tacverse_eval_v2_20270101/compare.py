"""在 marker_study 工作目录下运行，按背景编号比较相同黑点，并按采集序列重采样。"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
MODES = ['base', 'clip', 'float', 'rgb', 'cond', 'lowclip', 'lowfloat', 'cnn']
COMMON = ['base', 'cnn', 'lowfloat', 'head', 'zero']
B, SEED = 5000, 20270101
COLUMNS = ['sample_id', 'point_id', 'ref_length', 'base', 'cnn', 'lowfloat', 'head']


def read_points(tag, n, heads):
    ids, refs = [], []
    pred = {k: [] for k in MODES + ['head', 'zero']}
    for i in range(n):
        key = f'{tag}_{i}'
        with np.load(OUT / 'pairs' / (key + '.npz')) as data:
            ref, head = data['ref'], heads[key]
            size = len(ref)
            assert ref.shape == (size, 6) and head.shape == (size, 4), key
            assert np.array_equal(ref[:, :2], head[:, :2]), f'{key} 背景点顺序不一致'
            assert np.isfinite(ref).all() and np.isfinite(head).all(), key
            assert np.isin(ref[:, 4], [0, 1]).all(), key
            ids.append(np.column_stack([np.full(size, i), np.arange(size)]))
            refs.append(ref)
            for k in MODES:
                p = data[k]
                assert p.shape == (size, 3) and np.isin(p[:, 2], [0, 1]).all(), (key, k)
                assert np.isfinite(p[p[:, 2] == 1]).all(), (key, k)
                pred[k].append(p)
            pred['head'].append(np.column_stack([head[:, 2:], np.ones(size)]))
            pred['zero'].append(np.column_stack([ref[:, :2], np.ones(size)]))
    return np.vstack(ids), np.vstack(refs), {k: np.vstack(v) for k, v in pred.items()}


def mean(a):
    return float(np.mean(a)) if len(a) else None


def pct(num, den):
    return float(100 * num / den) if den else None


def describe(e):
    e = e[np.isfinite(e)]
    return dict(n=len(e), epe=mean(e), p50=float(np.median(e)) if len(e) else None,
                p95=float(np.percentile(e, 95)) if len(e) else None)


def paired_groups(sample_ids, episodes, groups, errors):
    # 抽取所有序列，包括该子组没有点的序列。每次重算点级均值之差。
    count = int(episodes.max()) + 1
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, count, size=(B, count), dtype=np.int32)
    results = {}
    for name, mask in groups.items():
        keys = COMMON if name.startswith('common') else list(errors)
        mask = mask.copy()
        if name.startswith('common'):
            mask &= np.logical_and.reduce([np.isfinite(errors[k]) for k in COMMON])
        table = {}
        for k in keys:
            if k == 'base':
                continue
            keep = mask & np.isfinite(errors['base']) & np.isfinite(errors[k])
            base, other = errors['base'][keep], errors[k][keep]
            episodes_kept = episodes[sample_ids[keep]]
            sizes = np.bincount(episodes_kept, minlength=count)
            differences = np.bincount(episodes_kept, weights=other - base, minlength=count)
            totals = sizes[draws].sum(axis=1)
            sums = differences[draws].sum(axis=1)
            boot = sums[totals > 0] / totals[totals > 0]
            used = sizes > 0
            seq_diff = differences[used] / sizes[used]
            table[k] = dict(n=len(base), base=mean(base), other=mean(other), delta=mean(other-base),
                            ci95=np.percentile(boot, [2.5, 97.5]).tolist() if len(boot) else None,
                            bootstrap_valid=len(boot), episodes=int(used.sum()),
                            other_wins=int((seq_diff < 0).sum()), base_wins=int((seq_diff > 0).sum()),
                            ties=int((seq_diff == 0).sum()), episode_mean_delta=mean(seq_diff))
        results[name] = table
    return results


def compare(tag, records, heads):
    episode_map = {}
    episodes = []
    for i, r in enumerate(records):
        assert r['id'] == i and r['tag'] == tag
        episodes.append(episode_map.setdefault((r['dataset'], r['episode']), len(episode_map)))
    episodes = np.asarray(episodes)
    ids, ref, pred = read_points(tag, len(records), heads)
    b = ref[:, :2]
    u = ref[:, 2:4] - b
    length = np.linalg.norm(u, axis=1)
    valid = ref[:, 4].astype(bool)
    moving = valid & (length > .5)
    static = valid & ~moving
    small, large = moving & (length <= 2), moving & (length > 2)
    methods, errors = {}, {}
    for k, data in pred.items():
        d = data[:, :2] - b
        drift = np.linalg.norm(d, axis=1)
        ok = data[:, 2].astype(bool)
        e = np.linalg.norm(d-u, axis=1)
        e[~ok] = np.nan
        errors[k] = e
        keep = moving & ok
        a = keep & (drift > .5)
        c = np.sum(u[a] * d[a], axis=1) / (length[a] * drift[a])
        angle = np.degrees(np.arccos(c.clip(-1, 1)))
        s = static & ok
        methods[k] = dict(
            moving=describe(e[moving]), small=describe(e[small]), large=describe(e[large]),
            coverage_pct=pct(keep.sum(), moving.sum()),
            n_angle=len(angle), angle_deg=mean(angle), angle_coverage_pct=pct(len(angle), moving.sum()),
            angle_of_matched_pct=pct(len(angle), keep.sum()),
            static=describe(e[static]), static_drift=mean(drift[s]),
            false_motion_pct=pct((drift[s] > .5).sum(), s.sum()),
            unmatched_moving=ids[moving & ~ok].tolist(), unmatched_static=ids[static & ~ok].tolist())
    groups = dict(all=moving, small=small, large=large)
    if tag == 'test':
        assert len(records) == len(episode_map)
        groups['without115'] = moving & (ids[:, 0] != 115)
        rows = np.column_stack([ids, length] + [errors[k] for k in COMMON[:-1]])[moving]
        np.savez_compressed(OUT / 'test_paired.npz', rows=rows, columns=np.array(COLUMNS))
    groups.update({'common_' + name: mask for name, mask in list(groups.items())})
    pairs = paired_groups(ids[:, 0], episodes, groups, errors)
    return dict(samples=len(records), episodes=len(episode_map), total=len(valid), valid=int(valid.sum()),
                moving=int(moving.sum()), small=int(small.sum()), large=int(large.sum()),
                static=int(static.sum()), methods=methods, pairs=pairs)


def main():
    manifest = json.loads(Path('manifest.json').read_text())
    output = dict(config=dict(seed=SEED, bootstrap=B, common=COMMON, test_paired_columns=COLUMNS,
        units='EPE、漂移与参考位移长度单位为像素。角度为度。pct 为百分比。',
        motion='有效参考位移长度 > 0.5，超过 2 为大运动。各方法自身误差只对有输出的参考点统计。',
        angle='要求预测与参考长度均 > 0.5。角度覆盖率分母为所有运动参考点，另报匹配点内比例。',
        static='静止参考点 EPE 为向量差的模，漂移为预测位移长度。虚动率在匹配静止点内统计。',
        output='head 和 zero 对每个背景点都有输出，不经过检测。失配索引为从 0 开始的 [样本号, 背景点号]。',
        pairs='各组为两两匹配，common_ 前缀要求五种方法全部匹配。delta 为对手减 base，负值表示对手误差较小。',
        uncertainty='按数据集和 episode 整簇有放回抽样，按点汇总差值取百分位区间。无可比点的抽样不计。胜负按各序列内平均误差。'))
    with np.load(OUT / 'head_predictions.npz') as heads:
        for tag, n in [('val', 448), ('test', 192), ('diag', 8)]:
            assert len(manifest[tag]) == n
            output[tag] = compare(tag, manifest[tag], heads)
            print(tag, '运动点', output[tag]['moving'], '共同点上的直接位移头',
                  output[tag]['pairs']['common_all']['head'], flush=True)
    (OUT / 'compare.json').write_text(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
