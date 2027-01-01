"""从原 marker_study 目录运行 python -B ../tacverse_eval_v2/fresh.py。"""

import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
STUDY = Path.cwd().resolve()
OUT = ROOT / 'fresh'
sys.path[:0] = [str(ROOT), str(STUDY)]
import markers as M
import metrics
import compare

SEED = 20270102
MODES = ['base', 'cnn', 'lowfloat']
START = time.monotonic()


def log(*msg):
    text = ' '.join(map(str, [round(time.monotonic() - START, 2), *msg]))
    print(text, flush=True)
    with (OUT / 'progress.log').open('a', encoding='utf8') as f:
        print(text, file=f)


def save(name, obj, fixed=False):
    path = OUT / name
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    if fixed and path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f'已锁定的 {name} 与本次方案不一致')
        return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def select(P):
    groups = json.loads((STUDY / 'manifest.json').read_text())
    used = {(r['dataset'], r['episode']) for rows in groups.values() for r in rows}
    slots = set(P.split['splits']['test'])
    by_family = {}
    # 先均匀抽序列，再在序列内抽一对，避免长视频因可选帧多而更常入选。
    with (P.run / 'pair_index.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if r['slot'] not in slots or r['frame'] < 7:
                continue
            key = (r['dataset'], r['episode'])
            if key in used:
                continue
            family = r['dataset'].split('/')[0]
            by_family.setdefault(family, {}).setdefault(key, []).append(r)
    rng = random.Random(SEED)
    rows = []
    for family, pool in sorted(by_family.items()):
        log(family, '可抽序列', len(pool))
        for key in rng.sample(sorted(pool), 96):
            r = rng.choice(sorted(pool[key], key=lambda x: x['slot']))
            assert r['episode'] in P.split['tasks'][r['dataset']]['episodes']['test']
            rows.append(dict(r, id=len(rows), tag='test'))
    chosen = {(r['dataset'], r['episode']) for r in rows}
    assert len(chosen) == len(rows) == 192 and not chosen & used
    return rows, {k: len(v) for k, v in by_family.items()}


def decode(P, meta, r):
    ds, t = r['dataset'], r['frame']
    fps, table = meta[ds]
    ep = table[r['episode']]
    key = P.data.FINGERS[r['side']][r['finger']]
    prefix = 'videos/' + key + '/'
    path = (P.data.ROOT / ds / 'videos' / key /
            ('chunk-%03d' % ep[prefix+'chunk_index']) / ('file-%03d.mp4' % ep[prefix+'file_index']))
    a = float(ep[prefix+'from_timestamp'])
    take = sorted(set(range(t-6, t+1)) | set(np.linspace(0, t, 13, dtype=int).tolist()))
    inds = [k for k in take if k >= 3]
    times = {k: a+k/fps for k in sorted(set(take) | {k-3 for k in inds})}
    frames = P.data.decode_times(path, list(times.values()), fps)
    bg = frames[a]
    diffs = {k: P.prep(P.compute_diff(frames[v], bg, offset=.5)) for k, v in times.items()}
    x = np.stack([np.concatenate([diffs[k], diffs[k-3]], axis=2).transpose(2, 0, 1) for k in inds])
    if not np.array_equal(x[-1], P.cache[r['slot']]):
        raise ValueError(f"末帧输入与原缓存不符，序列 {r['id']}")
    rgb = {k: P.prep(frames[times[k]]) for k in take}
    arr = np.stack([rgb[0], rgb[t], rgb[t-3]] + [rgb[k] for k in take])
    np.save(OUT / 'test' / ('%04d.npy' % r['id']), arr)
    return rgb[0], x


def score(A, i, predictions):
    b, rt = baseline = A.reftrack('test', i)
    ref, valid = rt[:2]
    length = np.linalg.norm(ref-b, axis=1)
    moving = valid & (length > A.thr)
    columns = [np.full(len(b), i), np.arange(len(b)), length]
    scores = {}
    for mode in MODES:
        scores[mode], pts = A.record('test', i, mode, predictions[mode], baseline)
        err = np.linalg.norm(pts[:, 5:7] - ref, axis=1)
        err[pts[:, 7] == 0] = np.nan
        columns.append(err)
    return scores, np.column_stack(columns)[moving]


def evaluate(P, A, rows, meta):
    import experiment as E
    import torch
    E.enc, E.base = E.load()
    low = E.Probe(E.base, 'float')
    low.load_state_dict(torch.load(STUDY / 'lowfloat_best.pt', map_location='cpu', weights_only=True)['state'])
    low = low.cuda().eval().requires_grad_(False)
    snap = torch.load(STUDY / 'cnn_best.pt', map_location='cpu', weights_only=True)
    assert snap['source'] == 'base'
    cnn = E.Refine().cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    cnn.load_state_dict(snap['state'])
    results = []
    with torch.no_grad(), cf.ThreadPoolExecutor(6) as pool:
        # 每 4 条拼批，32 张一组提取特征。三条路径使用同一份锚点和特征。
        def submit(i):
            return [pool.submit(decode, P, meta, r) for r in rows[i:i+4]]
        jobs = submit(0)
        for i in range(0, len(rows), 4):
            bg, xs = zip(*(j.result() for j in jobs))
            jobs = submit(i+4)
            sizes = list(map(len, xs))
            b = torch.from_numpy(np.stack(bg)).permute(0, 3, 1, 2).cuda()
            b = b[np.repeat(np.arange(4), sizes)].repeat(1, 2, 1, 1).float()/255
            x = torch.from_numpy(np.concatenate(xs)).cuda()
            f = torch.cat([E.features(E.enc, z.float()/255) for z in x.split(32)])
            base = E.predict('base', f, b)
            with E.amp():
                refined = cnn(base).clamp(0, 1)
            rgb = dict(base=base, lowfloat=E.to_rgb(low(f, b), b, 'float'), cnn=refined)
            batch = {k: np.split(E.rgb8(v), np.cumsum(sizes)[:-1]) for k, v in rgb.items()}
            scores = [pool.submit(score, A, i+j, {k: batch[k][j] for k in MODES}) for j in range(4)]
            results.extend(j.result() for j in scores)
            log('完成解码、推理及评分', len(results), '/', len(rows))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    os.chdir(OUT)
    import prepare as P
    assert Path(P.__file__).resolve().parent == STUDY
    assert Path(M.__file__).resolve().parent == ROOT
    assert json.loads((ROOT/'selection.json').read_text())['winner'] == 'lowfloat'
    files = [STUDY / name for name in ('manifest.json', 'lowfloat_best.pt', 'cnn_best.pt')]
    files += [P.run / 'split_manifest.json', ROOT / 'selection.json', ROOT / 'markers.py',
              ROOT / 'metrics.py', ROOT / 'compare.py', Path(__file__).resolve()]
    plan = dict(seed=SEED, primary='lowfloat - base', secondary='cnn - base',
                sampling='原 test 中排除原 manifest 全部数据集与序列号组合，frame ≥ 7。'
                         '每数据族均匀无放回抽 96 条序列，序列内均匀抽一对。',
                protocol='原锚点及 3 帧输入间隔，冻结三组权重，参考邻域残差 ≤ 6 像素。',
                analysis='主要指标为两两共同匹配的运动点 EPE 差，负值有利于对照组。'
                         '运动 > 0.5 像素，另列 > 2 像素及三方共同点。按序列有放回重抽 5000 次，'
                         '取点加权差值百分位 95% 区间，排除无共同点的抽样。胜负按序列均值。',
                sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    save('plan.json', plan, fixed=True)
    rows, pools = select(P)
    save('manifest.json', dict(test=rows), fixed=True)
    log('方案及清单已锁定', len(rows))
    import assess as A
    assert A.track is M.track and Path(A.__file__).resolve().parent == STUDY
    A.thr = .5
    ds = sorted({r['dataset'] for r in rows})
    with cf.ThreadPoolExecutor(6) as pool:
        meta = dict(zip(ds, pool.map(P.loadmeta, ds)))
    results = evaluate(P, A, rows, meta)
    points = np.vstack([p for _, p in results])
    cols = ['sample_id', 'point_id', 'ref_length'] + MODES
    np.savez_compressed(OUT / 'points.npz', rows=points, columns=np.array(cols))
    methods = {k: metrics.summary([r[k] for r, _ in results]) for k in MODES}
    errors = {k: points[:, j+3] for j, k in enumerate(MODES)}
    for k in MODES:
        assert methods[k]['moving'] == len(points)
        assert methods[k]['matched'] == np.isfinite(errors[k]).sum()
    groups = dict(all=points[:, 2] > .5, large=points[:, 2] > 2)
    groups.update({'common_'+k: v for k, v in list(groups.items())})
    compare.COMMON, compare.SEED, compare.B = MODES, SEED, 5000
    pairs = compare.paired_groups(points[:, 0].astype(int), np.arange(len(rows)), groups, errors)
    save('summary.json', dict(samples=len(rows), pools=pools, methods=methods, pairs=pairs, plan=plan))
    log('完成，主要对照', pairs['all']['lowfloat'])


if __name__ == '__main__':
    main()
