"""在 holdon2 的既有缓存上训练双分支位移融合头。只加载 train、val。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
import numpy as np
import torch
from fusion import FusionHead, loss_fn, marker_features, metrics


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_models(root):
    # 复用已验证的位移窗口变换和 C 组编码器。原工程按工作目录查找样本清单。
    sys.path.insert(0, str(root / "deformation_20270102"))
    old = Path.cwd()
    try:
        os.chdir(root / "marker_study_20270101")
        import centered
        import prepare
    finally:
        os.chdir(old)
    file = root / "deformation_20270102/runs/window32/model.pt"
    if digest(file) != "2467bcfd1671eb2dd3d4ff4cded83cdbd8e5aa7481cdb588f0d97df9e4ff834c":
        raise ValueError("局部模型摘要不匹配")
    # prepare.encoder 内部检查 C 组第 3720 步 Teacher 的摘要。
    backbone = prepare.encoder().eval().requires_grad_(False)
    cnn = centered.load(file, "cuda").eval().requires_grad_(False)
    return backbone, cnn, centered


@torch.no_grad()
def features(data, split, models, smoke):
    if split not in ("train", "val"):
        raise ValueError("拟合和选轮仅允许使用训练集与验证集")
    backbone, cnn, centered = models
    with np.load(data / f"{split}.npz", allow_pickle=False) as z:
        ids, xy, targets, slots = (z[k] for k in ("ids", "xy", "y", "slots"))
    frames = np.load(data / f"{split}_tokens.npy", mmap_mode="c")
    windows = np.load(data / f"{split}_windows.npy", mmap_mode="c")
    meta = json.loads((data / f"{split}.json").read_text())
    slots_hash = hashlib.sha256(slots.astype(np.int64).tobytes()).hexdigest()
    if (slots_hash != meta["slots_digest"] or len(slots) != len(frames)
            or len(windows) != len(ids) or targets.shape != xy.shape or xy.shape != (len(ids), 2)
            or not len(ids) or ids.min() < 0 or ids.max() >= len(slots) or (np.diff(ids) < 0).any()
            or not np.isfinite(xy).all() or not np.isfinite(targets).all()):
        raise ValueError(f"{split} 的缓存、索引或标注未对齐")
    # 冒烟测试只读取前 32 帧。正式训练不按标签筛选帧。
    limit = min(len(slots), 32) if smoke else len(slots)
    end = int(np.searchsorted(ids, limit))
    if end == 0:
        raise ValueError("输入没有有效黑点")
    arrays = [torch.empty((end, width), device="cuda") for width in (768, 1540, 256, 2)]
    for i in range(0, limit, 8):
        j = min(i + 8, limit)
        a, b = np.searchsorted(ids, [i, j])
        if a == b:
            continue
        hidden = torch.from_numpy(frames[i:j]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for block in list(backbone.blocks)[8:]:
                hidden = block(hidden)
            patches = torch.nn.functional.layer_norm(backbone.norm(hidden)[:, 1:], (768,))
        scene, marker = marker_features(patches, torch.from_numpy(ids[a:b] - i).cuda(),
                                        torch.from_numpy(xy[a:b]).cuda())
        crop = torch.from_numpy(windows[a:b]).cuda()
        with centered._amp(crop.device):
            _, logits = cnn(crop)
        # 热图取原方向，基线位移保留既有的八视图平均。
        delta = centered._infer(cnn, crop, cnn.views)
        for dst, value in zip(arrays, (scene, marker, logits.float().softmax(-1), delta)):
            dst[a:b] = value
    print(f"{split} 已提取 {limit} 帧、{end} 个点", flush=True)
    return arrays, torch.from_numpy(targets[:end]).float().cuda(), set(slots.tolist())


def criterion(m):
    if m["large"] is None or m["false_motion"] is None:
        raise ValueError("正式验证集必须包含大位移点和近静止点")
    return m["large"] + .3 * m["motion"] + 20 * max(0., m["false_motion"] - .0121)


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("使用 holdon2 训练缓存需要 CUDA")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = args.project.resolve()
    models = load_models(root)
    data = root / "deformation_20270102/data"
    train_x, y, tr = features(data, "train", models, args.smoke)
    val_x, z, va = features(data, "val", models, args.smoke)
    if tr & va:
        raise ValueError("训练和验证帧重叠")
    torch.manual_seed(args.seed)
    model = FusionHead().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    epochs = 1 if args.smoke else args.epochs
    baseline = metrics(val_x[-1], z)
    record = dict(seed=args.seed, lr=args.lr, epochs=epochs, smoke=args.smoke,
                  baseline=baseline, history=[])
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(y), device=y.device).split(1024):
            optimizer.zero_grad(set_to_none=True)
            pred = model(*(x[idx] for x in train_x))
            loss = loss_fn(pred, y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        if any(t.grad is not None for m in models[:2] for t in m.parameters()):
            raise RuntimeError("冻结分支出现梯度")
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(*batch) for batch in zip(*(x.split(2048) for x in val_x))])
        m = metrics(pred, z)
        score = 0. if args.smoke else criterion(m)
        record["history"].append(dict(epoch=epoch, metrics=m))
        if score < best:
            best = score
            record["selected"] = epoch
            torch.save(model.state_dict(), out / "head.pt")
        (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        print(f"轮次 {epoch}  验证指标 {m}", flush=True)
    if args.smoke:
        if model.readout[-1].weight.count_nonzero() == 0:
            raise RuntimeError("融合头没有更新")
        restored = FusionHead().cuda().eval()
        restored.load_state_dict(torch.load(out / "head.pt", weights_only=True))
        with torch.no_grad():
            batch = [a[:128] for a in val_x]
            torch.testing.assert_close(restored(*batch), model(*batch), rtol=0, atol=0)
        print("冒烟测试通过，融合头已更新，冻结分支无梯度，重载结果一致")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="TacVerse 原始工程目录")
    parser.add_argument("--output", type=Path, required=True, help="新建的运行目录")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or not 0 < args.lr < float("inf"):
        parser.error("轮数和学习率必须为正且有限")
    train(args)
