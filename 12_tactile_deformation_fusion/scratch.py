"""TacVerse 六通道差分图端到端训练，不读取预训练模型或旧特征。"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("XFORMERS_DISABLED", "1")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from fusion import FusionHead, loss_fn, marker_features, metrics


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write(file, obj):
    temp = file.with_suffix(".part")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(file)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_state(file, value):
    temp = file.with_suffix(".part")
    torch.save(value, temp)
    temp.replace(file)


def flip_and_crop(images, ids, xy, y, horizontal=False, vertical=False):
    # 整帧、起点和向量做同一变换。局部窗口只看背景起点，绝不使用终点。
    if horizontal or vertical:
        dims = ([2] if vertical else []) + ([3] if horizontal else [])
        images = images.flip(dims)
        sign = xy.new_tensor([-1 if horizontal else 1, -1 if vertical else 1])
        xy = xy * sign + xy.new_tensor([239 if horizontal else 0, 319 if vertical else 0])
        y = y * sign.to(y.dtype)
    axis = torch.arange(-16, 16, device=xy.device)
    center = xy.round().long()
    x = (center[:, 0, None] + axis).clamp(0, 239)
    row = (center[:, 1, None] + axis).clamp(0, 319)
    crop = images.permute(0, 2, 3, 1)[ids[:, None, None], row[:, :, None], x[:, None, :]]
    return images, crop, ids, xy.float(), y


class Samples:
    def __init__(self, project, tag, limit=None):
        data = project / "deformation_20270102/data"
        root = project / "ssl-run-20261212-tacverse-2ep"
        source = root / "ssl_pairs_u8.npy"
        labels = data / (tag + ".npz")
        meta = json.loads((data / (tag + ".json")).read_text())
        with np.load(labels, allow_pickle=False) as z:
            slots, ids, xy, y = [z[k] for k in ("slots", "ids", "xy", "y")]
        split = json.loads((root / "split_manifest.json").read_text())["splits"]
        source_split = tag if tag in ("train", "val") else "test"
        require(set(slots) <= set(split[source_split]), "样本不属于预定划分")
        require(hashlib.sha256(slots.astype(np.int64).tobytes()).hexdigest() == meta["slots_digest"],
                "样本顺序与既有标注不一致")
        require(len(y) == len(ids) == meta["valid"] and xy.shape == y.shape == (len(ids), 2)
                and np.isfinite(y).all() and np.isfinite(xy).all(), "标注缺失或非有限")
        require(ids.min() >= 0 and ids.max() < len(slots) and not (np.diff(ids) < 0).any(),
                "点到帧的映射无效")
        cache = np.load(source, mmap_mode="r")
        require(cache.dtype == np.uint8 and cache.shape[1:] == (6, 320, 240), "输入图像格式异常")
        self.slots = slots[:limit]
        self.size = len(self.slots)
        self.bounds = np.searchsorted(ids, np.arange(self.size + 1))
        end = self.bounds[-1]
        require((np.diff(self.bounds) > 0).all(), "发现没有有效点的训练帧")
        self.xy = torch.from_numpy(xy[:end]).cuda()
        self.y = torch.from_numpy(y[:end]).float().cuda()
        self.ids = ids[:end]
        # 对机械盘按位置读回再还原原序，避免每轮重复随机读盘。
        frames = np.empty((self.size, 6, 320, 240), dtype=np.uint8)
        for i in np.argsort(self.slots):
            frames[i] = cache[self.slots[i]]
        self.images = torch.from_numpy(frames).cuda()
        self.info = dict(tag=tag, pairs=self.size, points=int(end), labels_sha256=sha(labels),
                         images_sha256=hashlib.sha256(frames).hexdigest())
        print("已就绪", self.info, flush=True)

    def batch(self, indices, augment=None):
        starts, ends = self.bounds[indices], self.bounds[indices + 1]
        take = np.concatenate([np.arange(a, b) for a, b in zip(starts, ends)])
        ids = np.repeat(np.arange(len(indices)), ends - starts)
        ii = torch.from_numpy(take).cuda()
        frames = self.images[torch.from_numpy(indices).cuda()]
        flips = (False, False) if augment is None else augment.integers(0, 2, 2).tolist()
        return flip_and_crop(frames, torch.from_numpy(ids).cuda(), self.xy[ii], self.y[ii], *flips)


class DualEncoder(nn.Module):
    def __init__(self, vit, cnn):
        super().__init__()
        self.vit = vit
        self.cnn = cnn
        self.fusion = FusionHead()
        # 冻结版的末层全零会阻断首步骨干梯度。这里改用小幅随机初始化。
        nn.init.normal_(self.fusion.readout[-1].weight, std=.002)

    def forward(self, images, crop, ids, xy):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.vit.forward_features(images.float() / 255.)
            patches = F.layer_norm(out["x_norm_patchtokens"], (768,))
            delta, logits = self.cnn(crop)
        scene, marker = marker_features(patches, ids, xy)
        pred = self.fusion(scene, marker, logits.float().softmax(-1), delta.float())
        return pred, delta.float(), logits.float()


def build(project, seed):
    sys.path[:0] = [str(project / "deformation_20270102"), str(project)]
    import centered
    import train_sparsh_150_fast as sparsh
    sparsh.setup_attention()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    vit = sparsh.vit_base(img_size=[320, 240], patch_size=16, in_chans=6,
                          num_register_tokens=1, pos_embed_fn="sinusoidal")
    model = DualEncoder(vit, centered.Centered())
    model.cnn.to(memory_format=torch.channels_last)
    require(len(vit.blocks) == 12, "全局编码器应有 12 个块")
    return model.cuda()


def objective(model, batch):
    target = batch[-1]
    pred, local, logits = model(*batch[:-1])
    # 直接监督局部热图和亚像素位移，避免把所有拟合压力交给融合头。
    heat = -((model.cnn.grid[None] - target[:, None]).square().sum(-1)) / (2 * .85 ** 2)
    ce = -(heat.softmax(1) * logits.log_softmax(1)).sum(1).mean()
    return loss_fn(pred, target) + .5 * loss_fn(local, target) + .15 * ce


def optimizer_for(model):
    groups = []
    for layer, lr in [(model.vit, 1e-4), (model.cnn, .002), (model.fusion, .0006)]:
        for decay in [False, True]:
            params = [p for p in layer.parameters() if p.requires_grad and (p.ndim > 1) == decay]
            if params:
                groups.append(dict(params=params, lr=lr, peak=lr, weight_decay=.01 if decay else 0.))
    return torch.optim.AdamW(groups, fused=True)


def probes(model):
    return {"patch": model.vit.patch_embed.proj.weight, "local": model.cnn.stem[0][0].weight,
            "fusion": model.fusion.readout[-1].weight, "scene": model.fusion.scene[1].weight,
            **{f"block{i+1}": b.attn.qkv.weight for i,b in enumerate(model.vit.blocks)}}


def step(model, opt, batch, ratio, inspect=False):
    for group in opt.param_groups:
        group["lr"] = group["peak"] * ratio
    opt.zero_grad(set_to_none=True)
    tracked = probes(model) if inspect else {}
    previous = {k:v.detach().clone() for k,v in tracked.items()}
    loss = objective(model, batch)
    require(bool(torch.isfinite(loss)), "损失非有限")
    loss.backward()
    norms = {}
    for name in ("vit", "cnn", "fusion"):
        norms[name] = float(nn.utils.clip_grad_norm_(getattr(model,name).parameters(), 1., error_if_nonfinite=True))
        require(norms[name] > 0, f"{name} 没有梯度")
    opt.step()
    for k, v in tracked.items():
        require(v.grad is not None and v.grad.norm().item() > 0 and not torch.equal(v, previous[k]),
                f"{k} 未通过梯度和参数更新检查")
    return dict(loss=loss.item(), gradients=norms, checked=list(tracked))


@torch.no_grad()
def evaluate(model, data, batch_size):
    model.eval()
    pred, local = [], []
    for i in range(0, data.size, batch_size):
        batch = data.batch(np.arange(i, min(i+batch_size, data.size)))
        y, z, _ = model(*batch[:-1])
        pred.append(y)
        local.append(z)
    y, z = torch.cat(pred), torch.cat(local)
    return dict(fusion=metrics(y, data.y), local=metrics(z, data.y)), y, z


def selection(m):
    return m["large"] + .3 * m["motion"] + 20 * max(0., m["false_motion"] - .0121)


def run(args):
    root, out = args.project.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    limit = 32 if args.smoke else None
    tr = Samples(root, "train", limit)
    val = Samples(root, "val", limit)
    require(not set(tr.slots) & set(val.slots), "训练和验证有相同输入")
    model = build(root,args.seed)
    initial = {k:hashlib.sha256(v.detach().cpu().contiguous().numpy()).hexdigest()
               for k,v in probes(model).items()}
    cfg = dict(scratch=True, pretrained=False, seed=args.seed, batch=args.batch,
               epochs=args.epochs, smoke=args.smoke, train=tr.info, val=val.info,
               initial=initial, script_sha256=sha(Path(__file__)),
               parameters={n:sum(p.numel() for p in getattr(model,n).parameters() if p.requires_grad)
                           for n in ("vit","cnn","fusion")})
    write(out/"config.json",cfg)
    print("可训练参数",cfg["parameters"],flush=True)
    opt = optimizer_for(model)
    if args.smoke:
        batch = tr.batch(np.arange(args.batch))
        history = [step(model.train(), opt, batch, .3, inspect=i in (0,7)) for i in range(8)]
        require(history[-1]["loss"] < history[0]["loss"],"短测固定批次损失未降低")
        result, pred, _ = evaluate(model,val,args.batch)
        save_state(out/"check.pt",model.state_dict())
        fresh = build(root, args.seed + 1)
        fresh.load_state_dict(torch.load(out/"check.pt",map_location="cpu",weights_only=True,mmap=True))
        _, again, _ = evaluate(fresh,val,args.batch)
        torch.testing.assert_close(pred, again, rtol=0, atol=0)
        write(out/"passed.json",dict(ok=True, steps=history, val=result,
              peak_gib=torch.cuda.max_memory_allocated()/2**30, reload_exact=True))
        print("短测通过",history[0]["loss"],history[-1]["loss"],flush=True)
        return
    rng = np.random.default_rng(args.seed)
    steps = math.ceil(tr.size/args.batch)
    warmup = max(1, round(steps*args.epochs*.1))
    best = math.inf
    start = time.monotonic()
    for epoch in range(1,args.epochs+1):
        order = rng.permutation(tr.size)
        losses = []
        model.train()
        for j in range(steps):
            n = (epoch-1)*steps + j+1
            ratio = (.1+.9*n/warmup if n<=warmup else
                     .05+.475*(1+math.cos(math.pi*(n-warmup)/(steps*args.epochs-warmup))))
            batch = tr.batch(order[j*args.batch:(j+1)*args.batch],rng)
            rec = step(model,opt,batch,ratio,inspect=j==0)
            losses.append(rec["loss"])
            if j == 0 or n%25 == 0:
                write(out/"progress.json",dict(epoch=epoch,step=n,total=steps*args.epochs,
                      elapsed=time.monotonic()-start,**rec))
            if j == 0:
                with (out/"updates.jsonl").open("a") as f:
                    print(json.dumps(dict(epoch=epoch,**rec)), file=f)
        result, _, _ = evaluate(model,val,args.batch)
        score = selection(result["fusion"])
        if score < best:
            best, winner = score, epoch
            save_state(out/"best.pt",dict(epoch=epoch,model=model.state_dict()))
        if epoch%5==0 or epoch==args.epochs:
            save_state(out/"latest.pt",dict(epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
                       generator=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all()))
        row = dict(epoch=epoch,loss=float(np.mean(losses)),val=result,score=score,best_epoch=winner,
                   elapsed=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        with (out/"epochs.jsonl").open("a") as f:
            print(json.dumps(row,allow_nan=False),file=f)
        print("完成轮次",epoch,"验证大位移",round(result["fusion"]["large"],4),"最佳轮次",winner,flush=True)
    write(out/"trained.json",dict(best_epoch=winner,steps=n,elapsed=time.monotonic()-start,
                                   weights_sha256=sha(out/"best.pt")))
    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True,mmap=True)["model"])
    for tag in ("holdout","independent"):
        data=Samples(root,tag)
        require(not (set(tr.slots)|set(val.slots)) & set(data.slots),"评估输入重叠")
        result, pred, local = evaluate(model,data,args.batch)
        np.savez_compressed(out/(tag+".npz"),fusion=pred.cpu().numpy(),local=local.cpu().numpy())
        write(out/(tag+".json"),result)
        print(tag,result,flush=True)
    write(out/"completed.json",dict(best_epoch=winner,seconds=time.monotonic()-start))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20270102)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    require(1<=args.batch<=32 and args.epochs>0,"批量或轮数超出范围")
    run(args)
