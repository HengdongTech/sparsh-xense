#!/usr/bin/env python3
"""单张 4090 上的 Sparsh DINO 150 epoch 训练与独立重建探针（支持 NVMe 缓存覆盖与异步预取）。"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import signal
import subprocess
import sys
import threading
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
    torch.manual_seed(42)
    sample = Attention(96, num_heads=3).eval()
    x = torch.randn(2, 17, 96)
    with torch.no_grad():
        expected = sample(x)
        actual = sdpa_attention(sample, x)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    Attention.forward = sdpa_attention
    MemEffAttention.forward = sdpa_attention


def prepare_from_index(out, cache_dir, index_path):
    """按 TacVerse 缓存里的样本索引划分。episode 少于 3 个的任务全部进入训练。"""
    grouped = {}
    n = 0
    with index_path.open() as stream:
        for line in stream:
            item = json.loads(line)
            grouped.setdefault(item["dataset"], []).append(item)
            n += 1
    splits = {name: [] for name in ("train", "val", "test")}
    tasks = {}
    for name, items in grouped.items():
        episodes = sorted({int(item["episode"]) for item in items})
        if len(episodes) < 3:
            lookup = {episode: "train" for episode in episodes}
            ep = {"test": [], "val": [], "train": episodes}
        else:
            seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) + 20261208
            order = np.random.default_rng(seed).permutation(episodes).tolist()
            count = max(1, round(len(order) * 0.1))
            ep = {"test": order[:count], "val": order[count:2 * count], "train": order[2 * count:]}
            lookup = {int(episode): key for key, values in ep.items() for episode in values}
        counts = {key: 0 for key in splits}
        for item in items:
            split = lookup[int(item["episode"])]
            splits[split].append(int(item["slot"]))
            counts[split] += 1
        tasks[name] = {"episodes": ep, "samples": counts}
    assert sum(len(value) for value in splits.values()) == n
    assert sorted(sum(splits.values(), [])) == list(range(n))
    assert splits["train"] and splits["val"]
    summary = {"seed": 20261208, "cache": str(cache_dir / "ssl_pairs_u8.npy"),
               "source": "/home/holdon/Projects/TacVerse-full",
               "datasets": len(grouped), "pairs": n,
               "epoch_definition": "TacVerse 全部任务按 episode 划分；每任务最多 3000 对。150 epoch 无放回遍历训练集。",
               "splits": splits, "tasks": tasks, "counts": {key: len(value) for key, value in splits.items()}}
    write_json(out / "split_manifest.json", summary)
    say("数据划分完成：" + json.dumps(summary["counts"]))
    return summary


def prepare(out, cache_dir=None):
    """按任务分别固定 episode 划分，同一个 episode 的所有手指属于同一集合。"""
    out.mkdir(parents=True, exist_ok=True)
    target = out / "split_manifest.json"
    if target.exists():
        return json.loads(target.read_text())
    cache_dir = Path(cache_dir) if cache_dir else OLD
    index_path = cache_dir / "pair_index.jsonl"
    if index_path.exists():
        return prepare_from_index(out, cache_dir, index_path)
    raise RuntimeError(f"缺少 split_manifest.json 且未找到 {index_path}")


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
    return torch.from_numpy(np.array(cache[indices], copy=True)).to("cuda").float().div_(255.0)


class EpochPrefetcher:
    """后台线程预取当前 epoch 剩余 batch，按磁盘偏移升序读取后严格还原原始顺序。"""

    def __init__(self, cache, order, batch_size, start_within, steps_per_epoch, buffer_pool):
        self.cache = cache
        self.order = order
        self.batch_size = batch_size
        self.start_within = start_within
        self.steps_per_epoch = steps_per_epoch
        self.free_q = buffer_pool
        self.ready_q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="batch-prefetch", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for within in range(self.start_within, self.steps_per_epoch):
                if self.stop_event.is_set():
                    break
                buf = None
                while not self.stop_event.is_set():
                    try:
                        buf = self.free_q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                if buf is None or self.stop_event.is_set():
                    if buf is not None:
                        self.free_q.put(buf)
                    break
                indices = self.order[within * self.batch_size:(within + 1) * self.batch_size]
                n = len(indices)
                arr = buf[:n].numpy()
                for orig_pos in np.argsort(indices):
                    arr[orig_pos] = self.cache[indices[orig_pos]]
                while not self.stop_event.is_set():
                    try:
                        self.ready_q.put((within, buf, n), timeout=0.2)
                        break
                    except queue.Full:
                        continue
                else:
                    self.free_q.put(buf)
                    break
        except BaseException as exc:
            self.error = exc
        finally:
            self.ready_q.put(None)

    def next_batch(self):
        item = self.ready_q.get()
        if item is None:
            if self.error is not None:
                raise self.error
            return None
        within, buf, n = item
        try:
            # 仅传 uint8（约 95MB）到 GPU 再转为 float32，传输完成后立即归还 pinned 缓冲。
            x = buf[:n].to("cuda", non_blocking=False).float().div_(255.0)
        finally:
            self.free_q.put(buf)
        return within, x

    def close(self):
        self.stop_event.set()
        while True:
            try:
                item = self.ready_q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                _, buf, _ = item
                self.free_q.put(buf)
        self.thread.join(timeout=10.0)
        # 排空线程退出前可能放入的残留缓冲，确保缓冲池完整归还。
        while True:
            try:
                item = self.ready_q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                _, buf, _ = item
                self.free_q.put(buf)


def masks_for(module, x, step, worst=False):
    module.generator.manual_seed(20261208 + step)
    if not worst:
        return module.sample_masks(x)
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
    indices = split["splits"]["val"]
    chosen = np.asarray(indices)[np.linspace(0, len(indices) - 1, min(448, len(indices)), dtype=int)]
    totals, count = {}, 0
    image = None
    for start in range(0, len(chosen), 8):
        x = get_batch(cache, chosen[start:start + 8])
        _, _, stats = dino_forward(module, x, 9000000 + start, temperature)
        mse, prediction = probe_forward(module, decoder, x)
        stats["reconstruction_mse"] = mse.item()
        for key in ("ce_per_pair", "teacher_entropy", "kl_per_pair", "reconstruction_mse"):
            totals[key] = totals.get(key, 0.0) + stats[key] * len(x)
        count += len(x)
        if image is None:
            pred = patches_to_image(prediction[:4].float(), 16, (320, 240)).clamp(0, 1)
            rows = [torch.cat([x[i, :3], pred[i, :3], x[i, 3:], pred[i, 3:]], dim=2) for i in range(len(pred))]
            image = torch.cat(rows, dim=1).permute(1, 2, 0).mul(255).byte().cpu().numpy()
    result = {key: value / count for key, value in totals.items()}
    result.update(step=step, samples=count, reconstruction_psnr=-10 * math.log10(max(result["reconstruction_mse"], 1e-15)))
    from PIL import Image
    Image.fromarray(image).save(out / "reconstruction_latest.png")
    write_json(out / "validation_latest.json", result)
    with (out / "validation.jsonl").open("a") as stream:
        stream.write(json.dumps(result) + "\n")
    module.student_encoder.train()
    decoder.train()
    say("验证完成：" + json.dumps(result))
    return result


def train(args):
    global STOP
    def stop(signum, frame):
        global STOP
        STOP = True
        say("收到退出信号，本步完成后保存检查点。")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    epoch_file = args.out / "target_epochs.txt"
    if epoch_file.exists():
        args.epochs = int(epoch_file.read_text().strip())
    split = prepare(args.out, args.cache)
    batch = args.batch or json.loads((args.out / "batch_selection.json").read_text())["micro_batch"]
    epochs = args.epochs
    steps_per_epoch = math.ceil(len(split["splits"]["train"]) / batch)
    total = epochs * steps_per_epoch
    setup_attention()
    objects = build()
    orig_cache_file = Path(args.cache) / "ssl_pairs_u8.npy"
    data_cache_file = args.data_cache_file if args.data_cache_file else orig_cache_file
    assert data_cache_file.exists(), f"缓存文件不存在：{data_cache_file}"
    if args.data_cache_file and orig_cache_file.exists():
        assert data_cache_file.stat().st_size == orig_cache_file.stat().st_size, "NVMe 缓存字节数与原缓存不一致"
    cache = np.load(data_cache_file, mmap_mode="r")
    assert cache.ndim == 4 and cache.shape[1:] == (6, 320, 240) and cache.dtype == np.uint8, f"缓存形状异常：{cache.shape} {cache.dtype}"
    if "pairs" in split:
        assert cache.shape[0] == split["pairs"], f"缓存条数 {cache.shape[0]} != {split['pairs']}"
    config = {"epochs": epochs, "warmup_epochs": 30, "batch": batch, "effective_batch": batch,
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
    if epochs != 150 or Path(args.cache) != OLD:
        config["schedule_reference_epochs"] = 150
        config["data_cache"] = str(orig_cache_file)
        config["run_note"] = "优化步按本轮 epochs 停止；schedules() 里的学习率、权重衰减和 Teacher 温度仍按 150 epoch 计算。"
    old_config = args.out / "config.json"
    if old_config.exists():
        previous = json.loads(old_config.read_text())
        prev_cmp = {k: v for k, v in previous.items() if k != "script_sha256"}
        curr_cmp = {k: v for k, v in config.items() if k != "script_sha256"}
        assert prev_cmp == curr_cmp, "恢复时训练配置发生变化"
    else:
        write_json(old_config, config)
    step, best = restore(args.out, objects, batch, steps_per_epoch)
    write_json(args.out / "fast_io_runtime.json", {
        "script": str(Path(__file__)),
        "script_sha256": config["script_sha256"],
        "data_cache_file": str(data_cache_file),
        "prefetch_buffers": args.prefetch_buffers,
        "resumed_at_step": step,
        "pid": os.getpid(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    start_step = step
    start_time = time.monotonic()
    module, decoder, optimizer, probe_optimizer = objects
    ref = {i: module.student_encoder["backbone"].blocks[i].attn.qkv.weight.detach().clone() for i in range(12)}
    say(f"TRAIN_STARTED_FAST pid={os.getpid()} step={step}/{total} batch={batch} steps_per_epoch={steps_per_epoch} data_cache={data_cache_file} prefetch={args.prefetch_buffers}")
    if step == 0:
        validate(objects, cache, split, args.out, 0, 0.04)
    train_indices = np.asarray(split["splits"]["train"], dtype=np.int64)
    stop_at = min(total, args.limit_steps) if args.limit_steps else total
    buffer_pool: queue.Queue = queue.Queue()
    for _ in range(args.prefetch_buffers):
        buffer_pool.put(torch.empty((batch, 6, 320, 240), dtype=torch.uint8, pin_memory=True))
    while step < stop_at:
        epoch, offset = divmod(step, steps_per_epoch)
        order = np.random.default_rng(20261208 + epoch).permutation(train_indices)
        prefetcher = EpochPrefetcher(cache, order, batch, offset, steps_per_epoch, buffer_pool)
        try:
            while step < stop_at:
                begin = time.monotonic()
                fetched = prefetcher.next_batch()
                if fetched is None:
                    break
                within, x = fetched
                stats = train_step(*objects, x, step, steps_per_epoch)
                step += 1
                stats.update(step=step, epoch=epoch + 1, batch_in_epoch=within + 1,
                             step_seconds=time.monotonic() - begin, elapsed_seconds=time.monotonic() - start_time,
                             peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
                with (args.out / "training.jsonl").open("a") as stream:
                    stream.write(json.dumps(stats) + "\n")
                progress = dict(stats, target_steps=total, target_epochs=epochs, micro_batch=batch,
                                effective_batch=batch, pid=os.getpid(), start_step=start_step,
                                average_seconds_per_step=(time.monotonic() - start_time) / max(1, step - start_step),
                                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
                write_json(args.out / "training_progress.json", progress)
                if step <= start_step + 5 or step % 25 == 0:
                    say(f"step={step}/{total} epoch={epoch+1}/{epochs} CE={stats['ce_per_pair']:.4f} H={stats['teacher_entropy']:.4f} KL={stats['kl_per_pair']:.4f} recon={stats['reconstruction_mse']:.6f} lr={stats['lr']:.3e} sec={stats['step_seconds']:.2f}")
                if step == start_step + 1:
                    changed = {str(i): not torch.equal(value, module.student_encoder["backbone"].blocks[i].attn.qkv.weight) for i, value in ref.items()}
                    assert all(changed.values()), "并非全部 12 个 block 都更新"
                    write_json(args.out / "gradient_update_check.json", {"step": step, "blocks_updated": changed,
                               "teacher_requires_grad": any(p.requires_grad for p in module.teacher_encoder.parameters()),
                               "probe_encoder_grad_isolated": all(p.grad is None for p in module.student_encoder.parameters())})
                    ref.clear()
                epoch_end = within + 1 == steps_per_epoch
                if epoch_end or step % 250 == 0 or step >= stop_at or STOP:
                    if epoch_end:
                        result = validate(objects, cache, split, args.out, step, stats["teacher_temp"])
                        if result["reconstruction_mse"] < best:
                            best = result["reconstruction_mse"]
                            for label, encoder in (("student", module.student_encoder), ("teacher", module.teacher_encoder)):
                                save_file({k: v.detach().cpu().contiguous() for k, v in encoder["backbone"].state_dict().items()}, str(args.out / f"best_{label}_backbone.safetensors"))
                            write_json(args.out / "best_validation.json", result)
                    save_state(args.out, objects, step, batch, steps_per_epoch, best)
                if step >= stop_at or STOP:
                    break
        finally:
            prefetcher.close()
        if STOP:
            break
    if step == total:
        write_json(args.out / "COMPLETED.json", {"step": step, "epochs": epochs, "best_val_mse": best})
        say("TRAIN_COMPLETED")
    else:
        say(f"已安全停止：step={step}，可从检查点继续。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train",))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--limit-steps", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--cache", type=Path, default=OLD)
    parser.add_argument("--data-cache-file", type=Path, default=None)
    parser.add_argument("--prefetch-buffers", type=int, default=3)
    args = parser.parse_args()
    assert args.epochs >= 1
    assert args.prefetch_buffers >= 2
    assert torch.cuda.is_available(), "CUDA 不可用"
    torch.set_num_threads(8)
    train(args)


if __name__ == "__main__":
    main()
