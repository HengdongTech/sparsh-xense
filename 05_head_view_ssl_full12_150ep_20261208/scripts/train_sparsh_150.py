#!/usr/bin/env python3
"""单张 4090 上的 Sparsh DINO 150 epoch 训练与独立重建探针。"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "8")
os.environ.setdefault("XFORMERS_DISABLED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path("/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view")
OLD = ROOT / "ssl-run-20261207"
BASE = Path("/home/holdon/Projects/sparsh-xense/01_checkpoints_and_colab_v2/base/dino_vitbase.safetensors")
DEFAULT_OUT = ROOT / "ssl-run-20261208-full12-150ep"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sparsh-fee6a05"))
import run_sparsh_xtac_v2_train_20261207 as runner
runner.install_xformers_stub_if_needed()
from safetensors.torch import load_file, save_file
from tactile_ssl.algorithm.dino import DINOModule
from tactile_ssl.model import vit_base
from tactile_ssl.model.layers import DINOHead
from tactile_ssl.model.layers.attention import Attention, MemEffAttention
from tactile_ssl.probe.reconstruction import DecoderImage
from tactile_ssl.utils import patchify_image, patches_to_image
from tactile_ssl.utils.ema import update_moving_average

STOP = False


def say(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S%z] ") + message, flush=True)


def write_json(path, value):
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sdpa_attention(self, x, attn_bias=None):
    """使用相同参数和缩放的 SDPA，减少注意力矩阵显存。"""
    assert attn_bias is None
    b, n, c = x.shape
    q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0, scale=self.scale)
    return self.proj_drop(self.proj(y.transpose(1, 2).reshape(b, n, c)))


def setup_attention():
    # 先比较前向输出，防止替换注意力时重复施加缩放。
    torch.manual_seed(42)
    sample = Attention(96, num_heads=3).eval()
    x = torch.randn(2, 17, 96)
    with torch.no_grad():
        expected = sample(x)
        actual = sdpa_attention(sample, x)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    Attention.forward = sdpa_attention
    MemEffAttention.forward = sdpa_attention


def prepare(out):
    """按任务分别固定 episode 划分，同一个 episode 的所有手指属于同一集合。"""
    out.mkdir(parents=True, exist_ok=True)
    target = out / "split_manifest.json"
    if target.exists():
        return json.loads(target.read_text())
    import train_head_view_ssl_resilient as data
    manifest = json.loads((OLD / "pair_manifest.json").read_text())
    cache = np.load(OLD / "ssl_pairs_u8.npy", mmap_mode="r")
    assert cache.shape == (42000, 6, 320, 240) and cache.dtype == np.uint8
    rows = data.dataset_names()
    assert {name: revision for name, revision in rows} == manifest["revisions"]
    splits = {name: [] for name in ("train", "val", "test")}
    tasks, records = {}, []
    offset = 0
    for name, revision in rows:
        plan = data.plan_dataset(name)
        assert len(plan) == manifest["per_dataset"][name]
        episodes = sorted({item["episode"] for item in plan})
        assert len(episodes) >= 3
        seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) + 20261208
        order = np.random.default_rng(seed).permutation(episodes).tolist()
        count = max(1, round(len(order) * 0.1))
        ep = {"test": order[:count], "val": order[count:2*count], "train": order[2*count:]}
        lookup = {int(e): key for key, values in ep.items() for e in values}
        counts = {key: 0 for key in splits}
        for local, item in enumerate(plan):
            slot = offset + local
            split = lookup[item["episode"]]
            splits[split].append(slot)
            counts[split] += 1
            records.append({"slot": slot, "dataset": name, "episode": item["episode"],
                            "side": item["side"], "finger": item["finger"], "frame": item["frame"], "split": split})
        tasks[name] = {"revision": revision, "episodes": ep, "samples": counts}
        offset += len(plan)
    assert offset == 42000
    assert sorted(sum(splits.values(), [])) == list(range(42000))
    summary = {"seed": 20261208, "cache": str(OLD / "ssl_pairs_u8.npy"),
               "cache_shape": list(cache.shape), "cache_bytes": (OLD / "ssl_pairs_u8.npy").stat().st_size,
               "original_manifest_sha256": sha256(OLD / "pair_manifest.json"),
               "epoch_definition": "训练缓存按固定 episode 划分后，每 epoch 无放回遍历训练集合；每任务原缓存最多 3000 对。",
               "splits": splits, "tasks": tasks, "counts": {key: len(value) for key, value in splits.items()}}
    write_json(out / "sample_manifest.json", records)
    write_json(target, summary)
    say("数据划分完成：" + json.dumps(summary["counts"]))
    return summary


def build():
    torch.manual_seed(20261208)
    random.seed(20261208)
    np.random.seed(20261208)
    backbone = vit_base(img_size=[320, 240], patch_size=16, in_chans=6,
                        num_register_tokens=1, pos_embed_fn="sinusoidal")
    backbone.load_state_dict(load_file(str(BASE)), strict=True)
    backbone.requires_grad_(False)
    for block in backbone.blocks:
        block.requires_grad_(True)
    backbone.norm.requires_grad_(True)
    module = DINOModule(encoder=backbone, dino_head=functools.partial(DINOHead, out_dim=65536),
                        optim_cfg=functools.partial(torch.optim.AdamW, lr=1e-4),
                        lr_scheduler_cfg=None, wd_scheduler_cfg=None, online_probes=[], online_probes_lrs=[],
                        num_global_masks=2, num_local_masks=4, global_mask_scale=(0.48, 1.0),
                        local_mask_scale=(0.15, 0.48), allow_mask_overlap=True,
                        moving_average_decay=0.998, teacher_temp=[0.04, 0.07], teacher_warmup_epochs=10)
    module.teacher_encoder["dino_head"].load_state_dict(module.student_encoder["dino_head"].state_dict())
    module.dino_loss.center = torch.zeros(1, 1, 65536)
    decoder = DecoderImage(in_chans=6, img_size=[320, 240], patch_size=16,
                           input_embed_dim=768, embed_dim=192, depth=4)
    module.to("cuda")
    decoder.to("cuda")
    # 仅 Student 使用激活检查点；Teacher 本身不保留反向图。
    for block in module.student_encoder["backbone"].blocks:
        original = block.forward
        def checked(x, _forward=original):
            return checkpoint(_forward, x, use_reentrant=False)
        block.forward = checked
    parameters = [p for p in module.student_encoder.parameters() if p.requires_grad]
    decay = [p for p in parameters if p.ndim >= 2]
    nodecay = [p for p in parameters if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.04},
                                   {"params": nodecay, "weight_decay": 0.0}], lr=1e-4, foreach=False)
    probe_optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-4, weight_decay=0.04, foreach=False)
    module.train()
    module.teacher_encoder.eval()
    decoder.train()
    return module, decoder, optimizer, probe_optimizer


def get_batch(cache, indices):
    return torch.from_numpy(np.array(cache[indices], copy=True)).to("cuda", dtype=torch.float32).div_(255.0)


def masks_for(module, x, step, worst=False):
    module.generator.manual_seed(20261208 + step)
    if not worst:
        return module.sample_masks(x)
    # 上游方形块在 20×15 网格上的最大尺寸：17×15 和 12×12。
    grid = torch.arange(300, device=x.device).reshape(20, 15)
    g = grid[:17, :15].flatten().expand(len(x), -1)
    l = grid[:12, :12].flatten().expand(len(x), -1)
    return [g, g], [l, l, l, l]


def dino_forward(module, x, step, temperature, worst=False):
    gm, lm = masks_for(module, x, step, worst)
    b = len(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sg = module.student_encoder["backbone"].forward_features(x, gm)["x_norm_regtokens"]
        sl = module.student_encoder["backbone"].forward_features(x, lm)["x_norm_regtokens"]
        sg = sg.reshape(2, b, 768).permute(1, 0, 2)
        sl = sl.reshape(4, b, 768).permute(1, 0, 2)
        z = module.student_encoder["dino_head"](torch.cat([sg, sl], dim=1))
        with torch.no_grad():
            t = module.teacher_encoder["backbone"].forward_features(x, gm)["x_norm_regtokens"]
            t = module.teacher_encoder["dino_head"](t).float()
    with torch.no_grad():
        logp = F.log_softmax((t - module.dino_loss.center) / temperature, dim=-1).reshape(2, b, 65536)
        p = logp.exp()
        target = p.mean(0)
        entropy = -(p * logp).sum(-1).mean()
        center = t.mean(0, keepdim=True)
    # 对 Teacher 概率取平均后乘 2，与 6×2 项 CE 求和严格等价，减少重复计算图。
    logq = F.log_softmax(z.float() / 0.1, dim=-1)
    loss = -(target[:, None, :] * logq).sum(-1).mean() * 12.0
    ce = loss.detach() / 12
    stats = {"ssl_loss_sum12": loss.detach().item(), "ce_per_pair": ce.item(),
             "teacher_entropy": entropy.item(), "kl_per_pair": (ce - entropy).item(),
             "global_tokens": gm[0].shape[1], "local_tokens": lm[0].shape[1]}
    return loss, center, stats


def probe_forward(module, decoder, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        features = module.teacher_encoder["backbone"].forward_features(x)["x_norm_patchtokens"]
        features = F.layer_norm(features, (features.shape[-1],))
    assert not features.requires_grad
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = decoder(features.detach(), img_shape=x.shape)
    return F.mse_loss(prediction.float(), patchify_image(x, 16)), prediction


def schedules(step, steps_per_epoch):
    total, warm = 150 * steps_per_epoch, 30 * steps_per_epoch
    if step < warm:
        lr = 1e-5 + (1e-4 - 1e-5) * step / max(1, warm - 1)
    else:
        phase = (step - warm) / max(1, total - warm - 1)
        lr = 1e-6 + 0.5 * (1e-4 - 1e-6) * (1 + math.cos(math.pi * phase))
    progress = step / max(1, total - 1)
    wd = 0.4 - 0.5 * (0.4 - 0.04) * (1 + math.cos(math.pi * progress))
    temp = 0.04 + 0.03 * min(1.0, step / max(1, 10 * steps_per_epoch))
    return lr, wd, temp


def train_step(module, decoder, optimizer, probe_optimizer, x, step, steps_per_epoch, worst=False):
    lr, wd, temp = schedules(step, steps_per_epoch)
    for i, group in enumerate(optimizer.param_groups):
        group["lr"] = lr
        group["weight_decay"] = wd if i == 0 else 0.0
    for group in probe_optimizer.param_groups:
        group["lr"] = lr
        group["weight_decay"] = wd
    optimizer.zero_grad(set_to_none=True)
    probe_optimizer.zero_grad(set_to_none=True)
    loss, center, stats = dino_forward(module, x, step, temp, worst)
    assert torch.isfinite(loss), "DINO loss 非有限值"
    loss.backward()
    params = [p for p in module.student_encoder.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    assert torch.isfinite(norm), "DINO 梯度非有限值"
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    # 在更新 EMA 前提取特征，保证重建与本步 DINO 使用同一个 Teacher。
    probe_loss, prediction = probe_forward(module, decoder, x)
    assert torch.isfinite(probe_loss), "重建 loss 非有限值"
    probe_loss.backward()
    assert all(p.grad is None for p in module.student_encoder.parameters()), "重建梯度泄漏到编码器"
    probe_norm = torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
    assert torch.isfinite(probe_norm), "重建梯度非有限值"
    probe_optimizer.step()
    probe_optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        update_moving_average(module.teacher_encoder, module.student_encoder, 0.998)
        module.dino_loss.center.mul_(0.9).add_(center, alpha=0.1)
    stats.update(reconstruction_mse=probe_loss.item(), grad_norm=norm.item(),
                 lr=lr, weight_decay=wd, ema=0.998, teacher_temp=temp, samples=len(x))
    return stats


def save_state(out, objects, step, batch, steps_per_epoch, best):
    module, decoder, optimizer, probe_optimizer = objects
    state = {"step": step, "batch": batch, "steps_per_epoch": steps_per_epoch,
             "model": module.state_dict(), "decoder": decoder.state_dict(),
             "optimizer": optimizer.state_dict(), "probe_optimizer": probe_optimizer.state_dict(),
             "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
             "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
             "mask_rng": module.generator.get_state(), "best_val_mse": best,
             "split_sha256": sha256(out / "split_manifest.json"), "version": 1}
    temp = out / "training_state_latest.pt.tmp"
    torch.save(state, temp)
    temp.replace(out / "training_state_latest.pt")
    say(f"已保存可恢复检查点：step={step}")


def restore(out, objects, batch, steps_per_epoch):
    module, decoder, optimizer, probe_optimizer = objects
    path = out / "training_state_latest.pt"
    if not path.exists():
        return 0, float("inf")
    # 仅载入本次运行自己生成的检查点。
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["batch"] == batch and state["steps_per_epoch"] == steps_per_epoch
    assert state["split_sha256"] == sha256(out / "split_manifest.json")
    module.load_state_dict(state["model"], strict=True)
    decoder.load_state_dict(state["decoder"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    probe_optimizer.load_state_dict(state["probe_optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    module.generator.set_state(state["mask_rng"])
    say(f"已恢复模型、两个优化器和随机状态：step={state['step']}")
    return state["step"], state["best_val_mse"]


@torch.no_grad()
def validate(objects, cache, split, out, step, temperature):
    module, decoder, _, _ = objects
    module.student_encoder.eval()
    decoder.eval()
    # 使用固定的均匀采样验证面板；测试集合完全保留。
    indices = split["splits"]["val"]
    chosen = np.asarray(indices)[np.linspace(0, len(indices)-1, min(448, len(indices)), dtype=int)]
    totals, count = {}, 0
    image = None
    for start in range(0, len(chosen), 8):
        x = get_batch(cache, chosen[start:start+8])
        _, _, stats = dino_forward(module, x, 9000000 + start, temperature)
        mse, prediction = probe_forward(module, decoder, x)
        stats["reconstruction_mse"] = mse.item()
        for key in ("ce_per_pair", "teacher_entropy", "kl_per_pair", "reconstruction_mse"):
            totals[key] = totals.get(key, 0.0) + stats[key] * len(x)
        count += len(x)
        if image is None:
            pred = patches_to_image(prediction[:4].float(), 16, (320, 240)).clamp(0, 1)
            # 六通道的两帧分别展示：每行依次是真值当前、重建当前、真值过去、重建过去。
            rows = [torch.cat([x[i, :3], pred[i, :3], x[i, 3:], pred[i, 3:]], dim=2) for i in range(len(pred))]
            image = torch.cat(rows, dim=1).permute(1, 2, 0).mul(255).byte().cpu().numpy()
    result = {key: value/count for key, value in totals.items()}
    result.update(step=step, samples=count, reconstruction_psnr=-10*math.log10(max(result["reconstruction_mse"], 1e-15)))
    from PIL import Image
    Image.fromarray(image).save(out / "reconstruction_latest.png")
    write_json(out / "validation_latest.json", result)
    with (out / "validation.jsonl").open("a") as stream:
        stream.write(json.dumps(result) + "\n")
    module.student_encoder.train()
    decoder.train()
    say("验证完成：" + json.dumps(result))
    return result


def trial(args):
    setup_attention()
    objects = build()
    cache = np.load(OLD / "ssl_pairs_u8.npy", mmap_mode="r")
    x = get_batch(cache, np.arange(args.batch))
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    before = objects[0].student_encoder["backbone"].blocks[0].attn.qkv.weight.detach().clone()
    first, last = None, None
    for step in range(args.trial_steps):
        last = train_step(*objects, x, step, 100, worst=True)
        first = first or last
    torch.cuda.synchronize()
    assert not torch.equal(before, objects[0].student_encoder["backbone"].blocks[0].attn.qkv.weight)
    free, total = torch.cuda.mem_get_info()
    result = {"ok": True, "batch": args.batch, "steps": args.trial_steps,
              "elapsed_seconds": time.monotonic()-start, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
              "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
              "free_end_gib": free/2**30, "total_gib": total/2**30,
              "block0_updated": True, "probe_encoder_grad_isolated": True, "first": first, "last": last}
    write_json(args.result, result)
    say("BATCH_TRIAL " + json.dumps(result))


def benchmark(args):
    prepare(args.out)
    reports = []
    def run(batch, steps=3):
        path = args.out / f"batch_trial_{batch}.json"
        logfile = args.out / f"batch_trial_{batch}.log"
        command = [sys.executable, __file__, "trial", "--batch", str(batch), "--trial-steps", str(steps), "--result", str(path)]
        say(f"实测 batch={batch}，最大视图尺寸，完整前向/反向/AdamW/重建探针，共 {steps} 步")
        with logfile.open("w") as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        result = json.loads(path.read_text()) if process.returncode == 0 else {"batch": batch, "ok": False, "returncode": process.returncode, "log": str(logfile)}
        if not result["ok"] and "out of memory" not in logfile.read_text().lower():
            raise RuntimeError(f"batch={batch} 非 OOM 错误：\n" + logfile.read_text()[-6000:])
        result["safe"] = result["ok"] and result["free_end_gib"] >= 1.25
        reports.append(result)
        write_json(args.out / "batch_benchmark.json", {"trials": reports})
        say("batch 实测结果：" + json.dumps(result))
        return result["safe"]
    low, high = 0, 32
    while run(high):
        low, high = high, high*2
        assert high <= 2048, "batch 搜索异常，请检查显存测量"
    while high-low > 8:
        middle = ((low+high)//16)*8
        if middle <= low:
            break
        if run(middle):
            low = middle
        else:
            high = middle
    assert low >= 8
    # 边界下留出约 10% batch 余量，并进行更长的最终压力测试。
    selected = max(8, int(low*0.9)//8*8)
    assert run(selected, 12)
    result = {"micro_batch": selected, "accumulation_steps": 1, "effective_batch": selected,
              "largest_safe_tested_batch": low, "next_unsafe_or_oom_batch": high,
              "safety_policy": "最大视图与完整优化器实测；保留至少 1.25 GiB 空闲，再预留约 10% batch；最终 12 步压力测试。",
              "activation_checkpointing": True, "attention": "PyTorch SDPA", "trials": reports}
    write_json(args.out / "batch_selection.json", result)
    say("BATCH_SELECTED " + json.dumps({k:v for k,v in result.items() if k != "trials"}))


def train(args):
    global STOP
    def stop(signum, frame):
        global STOP
        STOP = True
        say("收到退出信号，本步完成后保存检查点。")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    split = prepare(args.out)
    batch = args.batch or json.loads((args.out / "batch_selection.json").read_text())["micro_batch"]
    steps_per_epoch = math.ceil(len(split["splits"]["train"])/batch)
    total = 150*steps_per_epoch
    setup_attention()
    objects = build()
    cache = np.load(OLD / "ssl_pairs_u8.npy", mmap_mode="r")
    config = {"epochs": 150, "warmup_epochs": 30, "batch": batch, "effective_batch": batch,
              "accumulation_steps": 1, "steps_per_epoch": steps_per_epoch, "total_steps": total,
              "train_samples": split["counts"]["train"], "split_counts": split["counts"],
              "optimizer": "AdamW", "lr_peak": 1e-4, "lr_start": 1e-5, "lr_final": 1e-6,
              "weight_decay_cosine": [0.04, 0.4], "ema": 0.998,
              "teacher_temp": [0.04, 0.07], "teacher_temp_warmup_epochs": 10,
              "architecture": "ViT-B/16, 6×320×240, 1 register token, 768 dim, 65536 DINO outputs",
              "unfrozen_blocks": list(range(12)), "train_final_norm": True, "patch_embed_and_register_frozen": True,
              "global_views": 2, "local_views": 4, "loss_reduction": "12 项交叉熵之和，含相同 global 视图配对",
              "probe": "上游 DecoderImage：ViT，192 dim，4 blocks，6 通道重建，独立 AdamW，Teacher 特征 detach",
              "validation_panel_samples": min(448, split["counts"]["val"]),
              "base_weights": str(BASE), "base_weights_sha256": sha256(BASE),
              "initialization": "从官方预训练基座重新适配；随机新建 DINO head 并复制至 Teacher，不接续旧 5000 步模型。",
              "differences_from_paper": ["单 RTX 4090；保留兼容预训练权重的 ViT-B/16；用户接受 ViT 重建 decoder。",
                                          "沿用现有 2 global + 4 local 视图；batch 由本机实测确定。",
                                          "150 epoch 针对固定 episode 划分后的缓存样本，而非全部原始视频帧。"],
              "epoch_definition": split["epoch_definition"], "amp": "bfloat16", "activation_checkpointing": True,
              "attention": "SDPA（已验证与上游缩放注意力前向一致）", "script_sha256": sha256(Path(__file__)),
              "upstream_commit": "fee6a05a97330eca014b59c71ac41596fe3974a7"}
    old_config = args.out / "config.json"
    if old_config.exists():
        previous = json.loads(old_config.read_text())
        assert previous == config, "恢复时配置发生变化"
    else:
        write_json(old_config, config)
    step, best = restore(args.out, objects, batch, steps_per_epoch)
    start_step = step
    start_time = time.monotonic()
    module, decoder, optimizer, probe_optimizer = objects
    ref = {i: module.student_encoder["backbone"].blocks[i].attn.qkv.weight.detach().clone() for i in range(12)}
    say(f"TRAIN_STARTED pid={os.getpid()} step={step}/{total} batch={batch} steps_per_epoch={steps_per_epoch}")
    if step == 0:
        validate(objects, cache, split, args.out, 0, 0.04)
    train_indices = np.asarray(split["splits"]["train"], dtype=np.int64)
    stop_at = min(total, args.limit_steps) if args.limit_steps else total
    while step < stop_at:
        epoch, offset = divmod(step, steps_per_epoch)
        order = np.random.default_rng(20261208 + epoch).permutation(train_indices)
        for within in range(offset, steps_per_epoch):
            begin = time.monotonic()
            indices = order[within*batch:(within+1)*batch]
            x = get_batch(cache, indices)
            stats = train_step(*objects, x, step, steps_per_epoch)
            step += 1
            stats.update(step=step, epoch=epoch+1, batch_in_epoch=within+1,
                         step_seconds=time.monotonic()-begin, elapsed_seconds=time.monotonic()-start_time,
                         peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            with (args.out / "training.jsonl").open("a") as stream:
                stream.write(json.dumps(stats)+"\n")
            progress = dict(stats, target_steps=total, target_epochs=150, micro_batch=batch,
                            effective_batch=batch, pid=os.getpid(), start_step=start_step,
                            average_seconds_per_step=(time.monotonic()-start_time)/max(1,step-start_step),
                            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            write_json(args.out / "training_progress.json", progress)
            if step <= start_step+3 or step % 25 == 0:
                say(f"step={step}/{total} epoch={epoch+1}/150 CE={stats['ce_per_pair']:.4f} H={stats['teacher_entropy']:.4f} KL={stats['kl_per_pair']:.4f} recon={stats['reconstruction_mse']:.6f} lr={stats['lr']:.3e} sec={stats['step_seconds']:.2f}")
            if step == start_step+1:
                changed = {str(i): not torch.equal(value, module.student_encoder["backbone"].blocks[i].attn.qkv.weight) for i, value in ref.items()}
                assert all(changed.values()), "并非全部 12 个 block 都更新"
                write_json(args.out / "gradient_update_check.json", {"step": step, "blocks_updated": changed,
                           "teacher_requires_grad": any(p.requires_grad for p in module.teacher_encoder.parameters()),
                           "probe_encoder_grad_isolated": all(p.grad is None for p in module.student_encoder.parameters())})
                ref.clear()
            epoch_end = within+1 == steps_per_epoch
            if epoch_end or step % 250 == 0 or step >= stop_at or STOP:
                if epoch_end:
                    result = validate(objects, cache, split, args.out, step, stats["teacher_temp"])
                    if result["reconstruction_mse"] < best:
                        best = result["reconstruction_mse"]
                        for label, encoder in (("student", module.student_encoder), ("teacher", module.teacher_encoder)):
                            save_file({k:v.detach().cpu().contiguous() for k,v in encoder["backbone"].state_dict().items()}, str(args.out/f"best_{label}_backbone.safetensors"))
                        write_json(args.out / "best_validation.json", result)
                save_state(args.out, objects, step, batch, steps_per_epoch, best)
            if step >= stop_at or STOP:
                break
        if STOP:
            break
    if step == total:
        write_json(args.out / "COMPLETED.json", {"step": step, "epochs": 150, "best_val_mse": best})
        say("TRAIN_COMPLETED")
    else:
        say(f"已安全停止：step={step}，可从检查点继续。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "trial", "benchmark", "train"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--trial-steps", type=int, default=3)
    parser.add_argument("--result", type=Path, default=Path("batch_trial.json"))
    parser.add_argument("--limit-steps", type=int, default=0)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA 不可用"
    torch.set_num_threads(8)
    if args.mode == "prepare":
        prepare(args.out)
    elif args.mode == "trial":
        trial(args)
    elif args.mode == "benchmark":
        benchmark(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
