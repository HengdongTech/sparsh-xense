#!/usr/bin/env python3
"""冻结编码器评估夹爪开度；严格区分 SSL 已见 episode 与真正未见 episode。"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time

# 限制 CPU 线程，避免诊断占满共享机器。
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '8')
os.environ.setdefault('XFORMERS_DISABLED', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import pyarrow.dataset as ds
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train_head_view_ssl_resilient as training


ROOT = training.ROOT
RUN = training.OUT
OUT = ROOT / 'diag-loss-20261207'
SEED = 20261207
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
EPISODES_PER_TASK = 64
SLOTS_PER_EPISODE = 4


def log(message: str) -> None:
    print(time.strftime('[%H:%M:%S] ') + message, flush=True)


def save_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def group_id(record: dict) -> str:
    return f"{record['dataset']}::{record['episode']}"


def select_records() -> tuple[list[dict], dict]:
    """精确重放实际训练抽样，按 episode 排除编码器已见数据。"""
    state = torch.load(RUN / 'training_state_latest.pt', map_location='cpu', weights_only=True)
    assert state['completed_steps'] == state['target_steps'] == 5000
    assert state['micro_batch'] == 16 and state['accum_steps'] == 2
    rng_training = np.random.default_rng(42)
    sampled = rng_training.integers(0, 42000, size=(5000, 2, 16))
    assert rng_training.bit_generator.state == state['numpy_rng'], '训练随机状态不匹配，不能推断未见 episode。'
    used_slots = np.zeros(42000, dtype=bool)
    used_slots[sampled.ravel()] = True
    del state
    gc.collect()
    manifest = json.loads((RUN / 'pair_manifest.json').read_text())
    rng = np.random.default_rng(SEED)
    records: list[dict] = []
    audit = {'training_rng_exact_match': True, 'actual_used_slots': int(used_slots.sum()),
             'unused_slots': int((~used_slots).sum()), 'per_dataset': {}, 'seed': SEED,
             'sampling': '每任务随机选64个SSL已见episode，每episode至多4个缓存slot；全部真正未见episode的全部缓存slot另作strict_unseen测试。'}
    offset = 0
    for name, revision in training.dataset_names():
        plans = training.plan_dataset(name)
        assert len(plans) == manifest['per_dataset'][name] == 3000
        assert manifest['revisions'][name] == revision
        by_episode: dict[int, list[dict]] = {}
        seen_episodes = set()
        for local_index, item in enumerate(plans):
            record = {key: item[key] for key in ('dataset', 'episode', 'side', 'finger', 'frame')}
            record['slot'] = offset + local_index
            record['used_in_ssl'] = bool(used_slots[record['slot']])
            by_episode.setdefault(record['episode'], []).append(record)
            if record['used_in_ssl']:
                seen_episodes.add(record['episode'])
        unseen = sorted(set(by_episode) - seen_episodes)
        chosen = rng.permutation(sorted(seen_episodes))[:min(EPISODES_PER_TASK, len(seen_episodes))]
        assert len(chosen) >= 5, f'{name} 可用已见episode过少。'
        n_train = int(len(chosen) * 0.6)
        n_dev = int(len(chosen) * 0.2)
        groups = {'train': chosen[:n_train], 'dev': chosen[n_train:n_train+n_dev],
                  'test_encoder_exposed': chosen[n_train+n_dev:], 'strict_unseen': unseen}
        for split, episodes in groups.items():
            for episode in episodes:
                candidates = by_episode[int(episode)]
                if split == 'strict_unseen':
                    selected = candidates
                elif len(candidates) <= SLOTS_PER_EPISODE:
                    selected = candidates
                else:
                    indices = np.sort(rng.choice(len(candidates), SLOTS_PER_EPISODE, replace=False))
                    selected = [candidates[int(index)] for index in indices]
                for record in selected:
                    records.append({**record, 'split': split})
        audit['per_dataset'][name] = {
            'ssl_pool_episodes': len(by_episode), 'ssl_seen_episodes': len(seen_episodes),
            'strict_unseen_episodes': len(unseen),
            'split_episodes': {split: [int(x) for x in episodes] for split, episodes in groups.items()},
        }
        offset += len(plans)
    assert offset == 42000
    assert len({record['slot'] for record in records}) == len(records)
    group_sets = {split: {group_id(r) for r in records if r['split'] == split}
                  for split in ('train', 'dev', 'test_encoder_exposed', 'strict_unseen')}
    for left, groups in group_sets.items():
        for right, other in group_sets.items():
            if left != right:
                assert groups.isdisjoint(other), 'episode划分发生重叠。'
    assert not any(r['used_in_ssl'] for r in records if r['split'] == 'strict_unseen')
    audit['samples_per_split'] = {split: sum(r['split'] == split for r in records) for split in group_sets}
    audit['episodes_per_split'] = {split: len(groups) for split, groups in group_sets.items()}
    return records, audit


def load_labels(records: list[dict]) -> np.ndarray:
    """用投影列和过滤器分批读取，避免将整个多百万行数据集转为Python列表。"""
    labels = np.full(len(records), np.nan, dtype=np.float64)
    for name in sorted({record['dataset'] for record in records}):
        indices = [i for i, record in enumerate(records) if record['dataset'] == name]
        info = json.loads((ROOT / name / 'meta/info.json').read_text())
        fields = info['features']['observation.state']['names']
        positions = {side: fields.index(f'{side}_gripper.pos') for side in ('left', 'right')}
        assert positions == {'left': 9, 'right': 19}, '夹爪字段映射和已检查的schema不同。'
        wanted = {(records[i]['episode'], records[i]['frame']) for i in indices}
        episodes = sorted({key[0] for key in wanted})
        frames = sorted({key[1] for key in wanted})
        dataset = ds.dataset(str(ROOT / name / 'data'), format='parquet', exclude_invalid_files=True)
        predicate = ds.field('episode_index').isin(episodes) & ds.field('frame_index').isin(frames)
        scanner = dataset.scanner(columns=['episode_index', 'frame_index', 'observation.state'],
                                  filter=predicate, batch_size=8192, use_threads=True)
        values = {}
        for batch in scanner.to_batches():
            ep = batch.column('episode_index').to_numpy(zero_copy_only=False)
            fr = batch.column('frame_index').to_numpy(zero_copy_only=False)
            selected = [i for i, key in enumerate(zip(ep, fr)) if (int(key[0]), int(key[1])) in wanted]
            if not selected:
                continue
            # 先筛选目标行，再转换小批量状态向量。
            states = batch.column('observation.state').take(selected).to_pylist()
            for j, state in zip(selected, states):
                key = (int(ep[j]), int(fr[j]))
                pair = tuple(float(state[positions[side]]) for side in ('left', 'right'))
                if key in values:
                    assert np.allclose(values[key], pair, equal_nan=True), f'重复状态不一致：{name} {key}'
                values[key] = pair
        missing = wanted - values.keys()
        assert not missing, f'{name} 缺少 {len(missing)} 个标签，示例={sorted(missing)[:3]}'
        for i in indices:
            record = records[i]
            labels[i] = values[(record['episode'], record['frame'])][0 if record['side'] == 'left' else 1]
        log(f'标签读取完成：{name}，样本={len(indices)}')
    assert np.isfinite(labels).all(), '状态标签包含非有限值。'
    return labels


def extract_features(records: list[dict]) -> dict[str, np.ndarray]:
    """只做前向推理，三个编码器使用相同帧和相同全图池化。"""
    sys.path.insert(0, str(training.SPARSH_SRC))
    sys.path.insert(0, str(ROOT))
    import run_sparsh_xtac_v2_train_20261207 as runner
    runner.install_xformers_stub_if_needed()
    assert torch.cuda.is_available(), 'CUDA不可用，诊断停止。'
    torch.set_num_threads(8)
    pairs = np.load(RUN / 'ssl_pairs_u8.npy', mmap_mode='r')
    assert pairs.shape == (42000, 6, 320, 240)
    slots = np.array([record['slot'] for record in records], dtype=int)
    models = {
        'base': training.BASE_WEIGHTS,
        'student': RUN / 'sparsh_dino_xtac_student_adapted.safetensors',
        'teacher': RUN / 'sparsh_dino_xtac_teacher_adapted.safetensors',
    }
    features: dict[str, np.ndarray] = {}
    for name, weights in models.items():
        log(f'提取冻结特征：{name}，样本数={len(slots)}')
        model = runner.load_sparsh_backbone(weights, 'dino_base' if name == 'base' else 'adapted_dino', 'cuda')
        chunks = []
        pixels = []
        with torch.inference_mode():
            for start in range(0, len(slots), 16):
                xb = torch.from_numpy(np.asarray(pairs[slots[start:start+16]]).copy()).to('cuda', dtype=torch.float32) / 255.0
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    tokens = model(xb)
                assert tokens.shape[1:] == (300, 768) and torch.isfinite(tokens).all(), '特征异常。'
                chunks.append(tokens.float().mean(dim=1).cpu().numpy())
                if name == 'base':
                    pixels.append(F.adaptive_avg_pool2d(xb, (4, 3)).flatten(1).cpu().numpy())
                if (start // 16) % 40 == 0:
                    log(f'{name} 特征进度 {min(start+16,len(slots))}/{len(slots)}')
        features[name] = np.concatenate(chunks)
        if pixels:
            features['pixels'] = np.concatenate(pixels)
        del model, chunks
        gc.collect()
        torch.cuda.empty_cache()
    assert all(np.isfinite(value).all() for value in features.values())
    return features


def metrics(y: np.ndarray, pred: np.ndarray, subset: list[dict]) -> dict:
    if not len(y):
        return {'available': False, 'n': 0}
    errors = np.abs(pred-y)
    per_task = {}
    names = np.array([record['dataset'] for record in subset])
    for name in sorted(set(names)):
        mask = names == name
        target = y[mask]
        task_records = [r for r in subset if r['dataset'] == name]
        n_episodes = len({group_id(r) for r in task_records})
        per_task[name] = {
            'n': int(mask.sum()), 'episodes': n_episodes,
            'mae': float(np.mean(errors[mask])),
            'rmse': float(np.sqrt(np.mean((pred[mask]-target)**2))),
            # 只有一个独立episode时，R²不作为可信的泛化统计输出。
            'r2': float(r2_score(target, pred[mask])) if n_episodes >= 2 and len(target) >= 2 and np.var(target) > 1e-12 else None,
            'target_std': float(np.std(target)),
        }
    return {
        'available': True, 'n': len(y), 'episodes': len({group_id(r) for r in subset}),
        'mae': float(mean_absolute_error(y, pred)),
        'rmse': float(np.sqrt(np.mean((pred-y)**2))),
        'r2': float(r2_score(y, pred)) if len(y) >= 2 and np.var(y) > 1e-12 else None,
        'macro_task_mae': float(np.mean([item['mae'] for item in per_task.values()])),
        'target_std': float(np.std(y)), 'per_dataset': per_task,
    }


def shuffle_within_context(y: np.ndarray, records: list[dict], seed: int) -> np.ndarray:
    result = y.copy()
    rng = np.random.default_rng(seed)
    keys = [(r['dataset'], r['side']) for r in records]
    for key in sorted(set(keys)):
        indices = np.array([i for i, other in enumerate(keys) if other == key], dtype=int)
        result[indices] = rng.permutation(result[indices])
    return result


def evaluate(records: list[dict], labels: np.ndarray, features: dict[str, np.ndarray]) -> dict:
    split = np.array([record['split'] for record in records])
    train = np.flatnonzero(split == 'train')
    dev = np.flatnonzero(split == 'dev')
    train_dev = np.concatenate([train, dev])
    tests = {name: np.flatnonzero(split == name) for name in ('test_encoder_exposed', 'strict_unseen')}
    dataset_names = [name for name, revision in training.dataset_names()]
    context = np.zeros((len(records), len(dataset_names)+4), dtype=np.float32)
    for i, record in enumerate(records):
        context[i, dataset_names.index(record['dataset'])] = 1
        context[i, len(dataset_names)+(0 if record['side']=='left' else 1)] = 1
        context[i, len(dataset_names)+2+record['finger']] = 1
    matrices = {'context_only': context}
    matrices.update({name: np.concatenate([value, context], axis=1) for name, value in features.items()})
    matrices['teacher_shuffled_labels'] = matrices['teacher']
    output = {'protocol': {
        'target': 'observation.state 中对应手的 gripper.pos；数据集原始单位',
        'feature': '单指触觉六通道输入，全图300个patch token平均为768维；冻结模型',
        'context': '所有非恒定模型均加入 dataset、side、finger 的one-hot；context_only作为无图像对照',
        'ridge_alpha_candidates': ALPHAS,
        'selection': '只在train拟合scaler和ridge，以dev跨任务平均MAE选alpha；然后train+dev重拟合一次',
        'test_encoder_exposed': '监督标签按episode隔离，但编码器在SSL适配期间已无标签见过这些episode',
        'strict_unseen': '通过精确重放本次5000步抽样证明未参与本次SSL适配；不是外部新任务/新传感器数据',
        'negative_control': 'teacher_shuffled_labels在dataset+side内打乱训练标签；dev/test仍用真实标签',
        'warning': '小规模单一线性探针不能替代接触力、滑移、操作成功率等任务评估；未评价基座预训练是否见过同类数据。',
    }, 'models': {}}
    all_predictions = {}
    constant = float(np.mean(labels[train_dev]))
    output['models']['constant'] = {'prediction': constant, 'tests': {}}
    all_predictions['constant'] = {}
    for test_name, indices in tests.items():
        predictions = np.full(len(indices), constant)
        output['models']['constant']['tests'][test_name] = metrics(labels[indices], predictions, [records[i] for i in indices])
        all_predictions['constant'][test_name] = predictions
    for model_name, X in matrices.items():
        log(f'线性探针拟合：{model_name}')
        y_train = labels[train]
        y_refit = labels[train_dev]
        if model_name == 'teacher_shuffled_labels':
            y_train = shuffle_within_context(y_train, [records[i] for i in train], SEED+1)
            y_refit = shuffle_within_context(y_refit, [records[i] for i in train_dev], SEED+2)
        candidates = []
        for alpha in ALPHAS:
            reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver='lsqr', tol=1e-7))
            reg.fit(X[train], y_train)
            evaluation = metrics(labels[dev], reg.predict(X[dev]), [records[i] for i in dev])
            candidates.append({'alpha': alpha, 'dev_macro_task_mae': evaluation['macro_task_mae']})
        best = min(candidates, key=lambda row: row['dev_macro_task_mae'])
        final = make_pipeline(StandardScaler(), Ridge(alpha=best['alpha'], solver='lsqr', tol=1e-7))
        final.fit(X[train_dev], y_refit)
        item = {'feature_dim_with_context': int(X.shape[1]), 'chosen_alpha': best['alpha'],
                'dev_selection': candidates, 'tests': {}}
        all_predictions[model_name] = {}
        for test_name, indices in tests.items():
            predictions = final.predict(X[indices]) if len(indices) else np.empty(0)
            item['tests'][test_name] = metrics(labels[indices], predictions, [records[i] for i in indices])
            all_predictions[model_name][test_name] = predictions
        output['models'][model_name] = item
        save_json(OUT / 'probes.partial.json', output)
    # 小样本的严格测试同时给出按episode重采样的配对MAE差，正值表示比Base更差。
    output['strict_unseen_episode_bootstrap_vs_base'] = {}
    indices = tests['strict_unseen']
    groups = np.array([group_id(records[i]) for i in indices])
    unique = sorted(set(groups))
    if len(unique) >= 5:
        rng = np.random.default_rng(SEED+3)
        base_error = np.abs(all_predictions['base']['strict_unseen'] - labels[indices])
        for model_name in ('student', 'teacher'):
            delta = np.abs(all_predictions[model_name]['strict_unseen'] - labels[indices]) - base_error
            per_episode = np.array([np.mean(delta[groups == group]) for group in unique])
            draws = rng.choice(per_episode, size=(2000, len(per_episode)), replace=True).mean(axis=1)
            output['strict_unseen_episode_bootstrap_vs_base'][model_name] = {
                'mean_episode_mae_delta': float(per_episode.mean()),
                'percentile_95_interval': [float(x) for x in np.quantile(draws, [.025, .975])],
                'episodes': len(per_episode), 'resamples': 2000,
                'limitation': '非分层bootstrap，仅代表这批抽到的episode，不能外推到全部14任务。',
            }
    prediction_arrays = {'labels': labels}
    for model_name, tests_for_model in all_predictions.items():
        for test_name, values in tests_for_model.items():
            prediction_arrays[f'{model_name}__{test_name}'] = values
    for test_name, indices in tests.items():
        prediction_arrays[f'indices__{test_name}'] = indices
    np.savez_compressed(OUT / 'probe_predictions.npz', **prediction_arrays)
    return output


def main() -> None:
    OUT.mkdir(exist_ok=True)
    records, audit = select_records()
    save_json(OUT / 'probe_selection.json', {'audit': audit, 'records': records})
    log(f'样本划分：{audit["samples_per_split"]}；episode划分：{audit["episodes_per_split"]}')
    labels = load_labels(records)
    features = extract_features(records)
    np.savez_compressed(OUT / 'probe_features.npz', labels=labels,
                        slots=np.array([r['slot'] for r in records]), **features)
    output = evaluate(records, labels, features)
    output['sampling_audit'] = audit
    save_json(OUT / 'probes.json', output)
    log('PROBES_FINISHED ' + str(OUT / 'probes.json'))
    for name, item in output['models'].items():
        log(name + ' ' + json.dumps({test: {key: value.get(key) for key in ('n', 'episodes', 'mae', 'r2', 'macro_task_mae')}
                                   for test, value in item['tests'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except torch.OutOfMemoryError:
        log('PROBES_FAILED GPU显存不足；未修改任何编码器权重，请减少诊断批量后重试。')
        raise
