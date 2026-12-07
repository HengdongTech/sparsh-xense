#!/usr/bin/env python3
"""只读诊断最终 DINO 模型的损失分解和表征分散程度。"""

from __future__ import annotations

import functools
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

# 限制 CPU 线程，避免诊断干扰其他实验任务。
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '8')
os.environ.setdefault('XFORMERS_DISABLED', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path('/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view')
RUN = ROOT / 'ssl-run-20261207'
OUT = ROOT / 'diag-loss-20261207'
BASE_WEIGHTS = Path('/home/holdon/Projects/Sparsh-当前进度-20261204/01_checkpoints_and_colab_v2/base/dino_vitbase.safetensors')
CHECKPOINT = RUN / 'training_state_latest.pt'
PER_DATASET = 32
BATCH_SIZE = 16
SAMPLE_SEED = 20261207
MASK_SEEDS = (202612071, 202612072)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'sparsh-fee6a05'))
import run_sparsh_xtac_v2_train_20261207 as runner

runner.install_xformers_stub_if_needed()
from tactile_ssl.algorithm.dino import DINOModule
from tactile_ssl.model import vit_base
from tactile_ssl.model.layers import DINOHead


def say(message: str) -> None:
    print(time.strftime('[%H:%M:%S] ') + message, flush=True)


def fresh_module() -> DINOModule:
    """完全复用本次训练的模型和视图配置，不创建训练优化器。"""
    backbone = vit_base(img_size=[320, 240], patch_size=16, in_chans=6,
                        num_register_tokens=1, pos_embed_fn='sinusoidal')
    return DINOModule(
        encoder=backbone,
        dino_head=functools.partial(DINOHead, out_dim=65536),
        optim_cfg=functools.partial(torch.optim.AdamW, lr=1e-5, weight_decay=0.04),
        lr_scheduler_cfg=None, wd_scheduler_cfg=None,
        online_probes=[], online_probes_lrs=[],
        num_global_masks=2, num_local_masks=4,
        global_mask_scale=(0.48, 1.0), local_mask_scale=(0.15, 0.48),
        moving_average_decay=[0.996, 0.999], teacher_temp=[0.04, 0.07],
        teacher_warmup_epochs=1, allow_mask_overlap=True,
    )


def choose_samples(pairs: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """按训练清单的顺序确定缓存分段，再每个任务无放回抽样。"""
    manifest = json.loads((RUN / 'pair_manifest.json').read_text())
    rows = [line.split('\t') for line in (ROOT / 'revisions.tsv').read_text().splitlines() if line.strip()]
    rng = np.random.default_rng(SAMPLE_SEED)
    indices, labels = [], []
    offset = 0
    for _, _, name in rows:
        count = int(manifest['per_dataset'][name])
        assert count >= PER_DATASET
        chosen = offset + rng.choice(count, PER_DATASET, replace=False)
        indices.extend(chosen.tolist())
        labels.extend([name] * PER_DATASET)
        offset += count
    assert offset == len(pairs) == manifest['pairs']
    assert len(indices) == 448 and len(set(indices)) == len(indices)
    # 混合各任务样本，确保批内打乱对照不是纯同任务对照。
    order = rng.permutation(len(indices))
    return np.asarray(indices, dtype=np.int64)[order], [labels[i] for i in order]


def sample_batch(pairs: np.ndarray, indices: np.ndarray) -> torch.Tensor:
    # 显式复制只读 memmap，避免 PyTorch 对不可写数组的警告。
    array = np.array(pairs[indices], dtype=np.uint8, copy=True)
    return torch.from_numpy(array).to('cuda', dtype=torch.float32).div_(255.0)


def loss_components(module: DINOModule, pairs: np.ndarray, indices: np.ndarray,
                    labels: list[str], temperature: float) -> dict:
    sample_records = []
    marginal_sum = torch.zeros(65536, dtype=torch.float64)
    teacher_entropy_sum = 0.0
    teacher_examples = 0
    teacher_argmax_counts = np.zeros(65536, dtype=np.int64)
    max_identity_error = max_reference_error = 0.0
    per_seed = []
    groups = {
        'same_global': [(0, 0), (1, 1)],
        'cross_global': [(0, 1), (1, 0)],
        'local_to_global': [(s, t) for s in range(2, 6) for t in range(2)],
    }
    center_before = module.dino_loss.center.detach().clone()
    assert float(module.dino_loss.student_temp) == 0.1
    for mask_seed in MASK_SEEDS:
        current_seed_records = []
        for start in range(0, len(indices), BATCH_SIZE):
            batch_indices = indices[start:start + BATCH_SIZE]
            batch = sample_batch(pairs, batch_indices)
            size = len(batch_indices)
            module.generator.manual_seed(mask_seed + start // BATCH_SIZE)
            global_masks, local_masks = module.sample_masks(batch)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                sg = module.student_encoder['backbone'].forward_features(batch, global_masks)['x_norm_regtokens']
                sl = module.student_encoder['backbone'].forward_features(batch, local_masks)['x_norm_regtokens']
                sg = sg.reshape(2, size, 1, -1).squeeze(2).permute(1, 0, 2)
                sl = sl.reshape(4, size, 1, -1).squeeze(2).permute(1, 0, 2)
                student = module.student_encoder['dino_head'](torch.cat([sg, sl], dim=1))
                student = student.permute(1, 0, 2).unsqueeze(2)
                teacher = module.teacher_encoder['backbone'].forward_features(batch, global_masks)['x_norm_regtokens']
                teacher = module.teacher_encoder['dino_head'](teacher).reshape(2, size, 1, -1)
            # 不调用 module.forward 或 softmax_center_teacher，以冻结 checkpoint 中的 center。
            logq = F.log_softmax(student.float() / module.dino_loss.student_temp, dim=-1)
            logp = F.log_softmax((teacher.float() - module.dino_loss.center.float()) / temperature, dim=-1)
            p = logp.exp()
            entropy = -(p * logp).sum(dim=-1).squeeze(-1)  # 2 × B
            ce = torch.stack([torch.stack([-(p[t] * logq[s]).sum(-1).squeeze(-1)
                                          for t in range(2)]) for s in range(6)])
            kl = torch.stack([torch.stack([(p[t] * (logp[t] - logq[s])).sum(-1).squeeze(-1)
                                          for t in range(2)]) for s in range(6)])
            error = (ce - entropy.unsqueeze(0) - kl).abs().max().item()
            max_identity_error = max(max_identity_error, error)
            assert error < 1e-4, f'交叉熵分解不一致：{error}'
            assert kl.min().item() > -1e-4
            # 直接调用无副作用的 DINOLoss，验证 12 项求和与生产源码一致。
            reference = module.dino_loss(list(student.float()), list(p))
            ref_error = abs(reference.item() - ce.mean(dim=-1).sum().item())
            max_reference_error = max(max_reference_error, ref_error)
            assert ref_error < 2e-4, f'12 项损失求和与源码不一致：{ref_error}'
            # 确定性循环移位，Teacher 与 Student 从不配到同一个样本。
            shift = max(1, size // 2)
            ps, logps = p.roll(shift, dims=1), logp.roll(shift, dims=1)
            shuffled_ce = torch.stack([torch.stack([-(ps[t] * logq[s]).sum(-1).squeeze(-1)
                                                   for t in range(2)]) for s in range(6)])
            shuffled_kl = torch.stack([torch.stack([(ps[t] * (logps[t] - logq[s])).sum(-1).squeeze(-1)
                                                   for t in range(2)]) for s in range(6)])
            assert torch.isfinite(ce).all() and torch.isfinite(kl).all() and torch.isfinite(shuffled_ce).all()
            marginal_sum += p.sum(dim=(0, 1, 2)).double().cpu()
            teacher_entropy_sum += entropy.double().sum().item()
            teacher_examples += entropy.numel()
            counts = torch.bincount(p.argmax(dim=-1).flatten(), minlength=65536).cpu().numpy()
            teacher_argmax_counts += counts
            ce_np, kl_np = ce.cpu().numpy(), kl.cpu().numpy()
            h_np = entropy.cpu().numpy()
            shuffled_ce_np, shuffled_kl_np = shuffled_ce.cpu().numpy(), shuffled_kl.cpu().numpy()
            for b in range(size):
                record = {
                    'dataset': labels[start + b], 'slot': int(batch_indices[b]), 'mask_seed': mask_seed,
                    'ce': float(ce_np[:, :, b].mean()), 'teacher_entropy': float(h_np[:, b].mean()),
                    'kl': float(kl_np[:, :, b].mean()),
                    'shuffled_ce': float(shuffled_ce_np[:, :, b].mean()),
                    'shuffled_kl': float(shuffled_kl_np[:, :, b].mean()),
                }
                for group, members in groups.items():
                    record[group + '_ce'] = float(np.mean([ce_np[s, t, b] for s, t in members]))
                    record[group + '_kl'] = float(np.mean([kl_np[s, t, b] for s, t in members]))
                    record[group + '_teacher_entropy'] = float(np.mean([h_np[t, b] for s, t in members]))
                sample_records.append(record)
                current_seed_records.append(record)
        per_seed.append({'mask_seed': mask_seed, **aggregate(current_seed_records)})
        say(f'损失分解完成 mask_seed={mask_seed}：{json.dumps(per_seed[-1], ensure_ascii=False)}')
    assert torch.equal(center_before, module.dino_loss.center), '诊断期间 Teacher center 被修改。'
    marginal = marginal_sum.numpy() / teacher_examples
    marginal = marginal / marginal.sum()
    marginal_entropy = float(-np.sum(marginal[marginal > 0] * np.log(marginal[marginal > 0])))
    mean_entropy = teacher_entropy_sum / teacher_examples
    return {
        'mean_per_view_pair': aggregate(sample_records),
        'equivalent_sum_12_view_pairs': {key: value * 12 for key, value in aggregate(sample_records).items()
                                        if key in ['ce', 'teacher_entropy', 'kl', 'shuffled_ce', 'shuffled_kl']},
        'per_mask_seed': per_seed,
        'per_dataset': {name: aggregate([r for r in sample_records if r['dataset'] == name]) for name in sorted(set(labels))},
        'teacher_distribution': {
            'sample_view_observations': teacher_examples,
            'interpretation': '边际分布在抽样输入、全局视图和两组掩码上估计；熵差描述这些观测对应的输出变化，不是人工类别互信息。argmax 数量受观测数上限约束。',
            'mean_conditional_entropy_nats': mean_entropy,
            'marginal_entropy_nats': marginal_entropy,
            'marginal_minus_conditional_entropy_nats': marginal_entropy - mean_entropy,
            'exp_mean_conditional_entropy': math.exp(mean_entropy),
            'exp_marginal_entropy': math.exp(marginal_entropy),
            'unique_argmax_dimensions': int((teacher_argmax_counts > 0).sum()),
            'dominant_argmax_fraction': float(teacher_argmax_counts.max() / teacher_examples),
            'top_marginal_probability': float(marginal.max()),
        },
        'checks': {'max_ce_minus_entropy_minus_kl_error': max_identity_error,
                   'max_source_loss_sum_error': max_reference_error, 'center_unchanged': True},
        'sampling_records': sample_records,
    }


def aggregate(records: list[dict]) -> dict:
    keys = [key for key in records[0] if key not in ('dataset', 'slot', 'mask_seed')]
    return {key: float(np.mean([record[key] for record in records])) for key in keys}


def feature_statistics(features: np.ndarray) -> dict:
    features = features.astype(np.float64)
    assert np.isfinite(features).all()
    norms = np.linalg.norm(features, axis=1)
    unit = features / np.maximum(norms[:, None], 1e-12)
    centered = features - features.mean(axis=0)
    # 用样本 Gram 矩阵求非零协方差特征值，避免高维全矩阵分解。
    eigenvalues = np.linalg.eigvalsh(centered @ centered.T / (len(features) - 1))
    eigenvalues = np.clip(eigenvalues, 0, None)
    trace = float(eigenvalues.sum())
    weights = eigenvalues[eigenvalues > 0] / max(trace, 1e-30)
    effective_rank = float(np.exp(-(weights * np.log(weights)).sum())) if trace > 0 else 0.0
    normalized_variance = unit.var(axis=0, ddof=1)
    n = len(unit)
    mean_cosine = float((np.square(unit.sum(axis=0)).sum() - np.square(unit).sum()) / (n * (n - 1)))
    rng = np.random.default_rng(108)
    first = rng.integers(0, n, 10000)
    second = (first + rng.integers(1, n, 10000)) % n
    cosine = np.einsum('ij,ij->i', unit[first], unit[second])
    return {
        'samples': n, 'dimensions': features.shape[1], 'maximum_sample_rank': min(n - 1, features.shape[1]),
        'mean_feature_norm': float(norms.mean()), 'std_feature_norm': float(norms.std()),
        'centered_covariance_trace': trace,
        'centered_covariance_effective_rank': effective_rank,
        'largest_covariance_eigenvalue_fraction': float(eigenvalues[-1] / trace) if trace > 0 else None,
        'raw_mean_dimension_std': float(features.std(axis=0, ddof=1).mean()),
        'unit_normalized_mean_dimension_variance': float(normalized_variance.mean()),
        'mean_all_distinct_sample_cosine': mean_cosine,
        'sampled_distinct_cosine_p05_p50_p95': np.quantile(cosine, [.05, .5, .95]).tolist(),
    }


def extract_features(model: torch.nn.Module, pairs: np.ndarray, indices: np.ndarray) -> np.ndarray:
    chunks = []
    for start in range(0, len(indices), BATCH_SIZE):
        batch = sample_batch(pairs, indices[start:start + BATCH_SIZE])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tokens = model(batch)
        assert tokens.shape[1:] == (300, 768)
        chunks.append(tokens.float().mean(dim=1).cpu().numpy())
    return np.concatenate(chunks)


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(SAMPLE_SEED)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('需要支持 BF16 的 CUDA GPU；不回退到训练或修改权重。')
    OUT.mkdir(exist_ok=True)
    pairs = np.load(RUN / 'ssl_pairs_u8.npy', mmap_mode='r')
    indices, labels = choose_samples(pairs)
    say('读取最终检查点，开始冻结模型诊断。')
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    assert state['completed_steps'] == 5000 and state['target_steps'] == 5000
    temperature = float(state['teacher_temp'])
    assert abs(temperature - 0.06) < 1e-8
    module = fresh_module()
    # 训练时中心更新的广播会把初始 [1, K] 变为 [1, 1, K]；
    # 按已保存缓冲区的真实形状还原，随后仍严格校验全部模型键。
    saved_center = state['model']['dino_loss.center']
    assert saved_center.shape in (torch.Size([1, 65536]), torch.Size([1, 1, 65536]))
    module.dino_loss.center = saved_center.detach().clone()
    module.load_state_dict(state['model'], strict=True)
    module.current_teacher_temp = temperature
    module = module.cuda().eval().requires_grad_(False)
    del state
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    components = loss_components(module, pairs, indices, labels, temperature)
    feature_results = {}
    features_to_save = {'indices': indices, 'dataset_names': np.asarray(labels)}
    for label, model in [('student', module.student_encoder['backbone']),
                         ('teacher', module.teacher_encoder['backbone'])]:
        values = extract_features(model, pairs, indices)
        features_to_save[label] = values
        feature_results[label] = feature_statistics(values)
        say(f'{label} 表征指标：{json.dumps(feature_results[label], ensure_ascii=False)}')
    del model, module
    gc.collect()
    torch.cuda.empty_cache()
    base = runner.load_sparsh_backbone(BASE_WEIGHTS, 'dino_base', 'cuda')
    values = extract_features(base, pairs, indices)
    features_to_save['base'] = values
    feature_results['base'] = feature_statistics(values)
    say(f'base 表征指标：{json.dumps(feature_results["base"], ensure_ascii=False)}')
    output = {
        'metadata': {
            'checkpoint': str(CHECKPOINT), 'completed_steps': 5000,
            'sample_seed': SAMPLE_SEED, 'mask_seeds': list(MASK_SEEDS), 'sample_count': len(indices),
            'samples_per_dataset': PER_DATASET, 'batch_size': BATCH_SIZE,
            'teacher_temperature': temperature, 'student_temperature': 0.1,
            'student_views': 6, 'teacher_views': 2, 'cross_entropy_terms': 12,
            'probability_dtype': 'float32', 'backbone_autocast': 'bfloat16', 'entropy_unit': 'nats',
            'feature_definition': '完整输入的 300 个 patch token 做均值，得到 768 维特征。',
            'scope': '从参与训练的 42000 对缓存中分层抽样；不是独立验证集。',
            'center_policy': '固定 checkpoint 中保存的 center，不更新 EMA 或任何权重。',
            'loss_replay_limit': '评估最终冻结模型的新掩码损失，不是原训练各步的精确重放。',
            'shuffle_policy': '混合任务批次内循环移位 Teacher 样本，排除同一个样本。',
            'collapse_limit': '熵、有效秩和样本间相似度仅作相对诊断，无通用通过阈值；不能替代下游评估。',
            'peak_cuda_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
        },
        'loss_decomposition': components,
        'feature_statistics': feature_results,
    }
    target = OUT / 'loss_components.json'
    temporary = OUT / 'loss_components.json.tmp'
    temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(target)
    np.savez_compressed(OUT / 'diagnostic_features.npz', **features_to_save)
    say('DIAGNOSTIC_DONE ' + str(target))


if __name__ == '__main__':
    try:
        main()
    except torch.OutOfMemoryError:
        say('显存不足，诊断已停止；没有修改训练权重。')
        raise
