"""用 v2 跟踪器复查诊断 03。运行 python dense.py [检测缓存目录]，结果写在本脚本旁。"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

import markers as M


OUT = Path(__file__).resolve().parent
FIRST, LOG_FROM, END, ID = 3, 1388, 1407, 71
MODELS = ('base', 'cnn')


def load_points(folder, name):
    with np.load(folder / f'dense_{name}.npz', allow_pickle=False) as archive:
        points, sizes = archive['pos'], archive['size']
    if (sizes.shape != (END - FIRST + 1,) or np.any(sizes < 0)
            or points.shape != (sizes.sum(), 2) or not np.isfinite(points).all()):
        raise ValueError(f'{name} 的检测缓存与诊断 03 不一致')
    return np.split(points, sizes.cumsum()[:-1])


def step(b, near, previous, d):
    """只为末段跟踪记录二轮中心。最后与完整的 track_detections 核对。"""
    first = M.assign(previous, d, 11)
    if not len(d):
        return b.copy(), first, None
    delta = np.where((first >= 0)[:, None], d[first] - b, previous - b)
    smooth = np.median(delta[near], axis=1)
    center = b + .8 * smooth + .2 * delta
    match = M.assign(center, d, 9.)
    return np.where((match >= 0)[:, None], d[match], b + smooth), match, center


def mean_epe(states, mask):
    ref = states['ref'][0]
    return {k: float(np.linalg.norm(states[k][0][mask] - ref[mask], axis=1).mean())
            if mask.any() else None for k in MODELS}


def replay(b, seq, times):
    near = M.neighbors(b)
    states, rows = {}, {}
    for name, frames in seq.items():
        def track(ids):
            # 原缓存未保留对比度，配对只用坐标。这里不统计强度。
            return M.track_detections(b, ((frames[t - FIRST], None) for t in ids))

        states[name] = track(times)
        p = track(t for t in times if t < LOG_FROM)[0]
        for t in times:
            if t < LOG_FROM:
                continue
            row = rows.setdefault(t, {'t': t})
            previous = p
            p, j, center = step(b, near, previous, frames[t - FIRST])
            matched = j[ID] >= 0
            row[name + '_ok'] = int(matched)
            for axis, label in enumerate('xy'):
                row[f'{name}_{label}'] = float(p[ID, axis]) if matched else None
                row[f'{name}_c{label}'] = float(center[ID, axis]) if center is not None else None
            if name == 'ref':
                residual = np.linalg.norm(p[ID] - b[ID] - np.median((p - b)[near[ID]], axis=0))
                row['ref_residual'] = float(residual) if matched else None
                row['ref_valid'] = int(matched and residual <= 6)
                row['ref_moving'] = int(row['ref_valid'] and np.linalg.norm(p[ID] - b[ID]) > .5)
            else:
                distance = float(np.linalg.norm(p[ID] - [row['ref_x'], row['ref_y']])) \
                    if matched and row['ref_ok'] else None
                row[name + '_distance'] = distance
                row[name + '_epe'] = distance if row['ref_moving'] else None
        np.testing.assert_allclose(p, states[name][0], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(j, states[name][5])
        states[name] = (*states[name], previous)

    ref, detected, residual = states['ref'][:3]
    valid = detected & (residual <= 6)
    moving = valid & (np.linalg.norm(ref - b, axis=1) > .5)
    common = moving & states['base'][1] & states['cnn'][1]
    report = {
        'n_frames': len(times),
        'ref_detected': int(detected.sum()), 'ref_valid': int(valid.sum()),
        'moving': int(moving.sum()), 'common': int(common.sum()),
        'miss_move_count': {k: int((moving & ~states[k][1]).sum()) for k in MODELS},
        'common_epe': mean_epe(states, common),
        'point71': rows[END],
        'history_swap': {},
    }
    for history in MODELS:
        for current in MODELS:
            # 只替换上一帧全体编号的位置状态，保持末帧候选不变。参考坐标只用于事后评分。
            d = seq[current][-1]
            p, j, center = step(b, near, states[history][-1], d)
            ok = j[ID] >= 0
            dist = float(np.linalg.norm(p[ID] - ref[ID])) if ok and detected[ID] else None
            item = dict(matched=bool(ok), xy=p[ID].tolist() if ok else None,
                        distance=dist, epe=dist if moving[ID] else None,
                        center=center[ID].tolist() if center is not None else None,
                        gate_distance=float(np.linalg.norm(p[ID] - center[ID])) if ok else None)
            if len(d) and detected[ID]:
                distances = np.linalg.norm(d - ref[ID], axis=1)
                best = distances.argmin()
                item.update(nearest_ref_distance=float(distances[best]),
                            nearest_gate_distance=float(np.linalg.norm(d[best] - center[ID])))
            report['history_swap'][f'{history}_history_{current}_current'] = item
    return report, states, valid, common, list(rows.values())


def main(folder):
    b = np.load(folder / 'start.npy', allow_pickle=False).astype(float)
    seq = {name: load_points(folder, name) for name in ('ref', *MODELS)}
    anchors = set(np.linspace(0, END, 13, dtype=int)) | set(range(END - 6, END + 1))
    sparse_times = sorted(int(t) for t in anchors if t >= FIRST)
    dense, a, va, ca, rows = replay(b, seq, range(FIRST, END + 1))
    sparse, s, vs, cs, _ = replay(b, seq, sparse_times)
    diff = np.linalg.norm(a['ref'][0] - s['ref'][0], axis=1)
    valid, common = va & vs, ca & cs
    result = {
        '说明': '同一套候选，仅改变跟踪时刻。坐标单位为像素，编号从 0 开始。'
              'distance 要求双方匹配，epe 另要求参考邻域残差 ≤ 6 且位移 > 0.5。'
              '缺失留空。参考来自自动跟踪，不能确认物理身份。',
        'start71': b[ID].tolist(), 'sparse_times': sparse_times,
        'dense': dense, 'sparse': sparse,
        'ref_both_valid': int(valid.sum()),
        'ref_gap_over_10_ids': np.flatnonzero(valid & (diff > 10)).tolist(),
        'ref_gap71': float(diff[ID]) if valid[ID] else None,
        'same_ids': dict(count=int(common.sum()), ids=np.flatnonzero(common).tolist(),
                         dense=mean_epe(a, common), sparse=mean_epe(s, common)),
    }
    with (OUT / 'dense.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (OUT / 'dense.json').write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parent / 'review_marker_20270101_v1')
