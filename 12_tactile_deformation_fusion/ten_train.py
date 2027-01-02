"""在固定的 TacVerse 十分之一训练样本上训练十轮，冻结 C 组全局骨干。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import math
from pathlib import Path
import time

from whole_train import (initialize, update, trainable, restore, digest, BATCH, SEED,
                         BACKBONE, read, log, save_state, require, write, sha,
                         evaluate, Samples, selection, group_paths)
from scratch import flip_and_crop
from ten_data import lock_selection, SHAPE
import numpy as np
import torch

EPOCHS = 10


def wait_for(path, seconds=7200):
    if not path.is_file():
        log("等待", path)
    start = time.monotonic()
    while not path.is_file():
        require(time.monotonic()-start < seconds, f"等待超时 {path}")
        time.sleep(5)


def gather(folder, tasks, slots):
    """训练点按抽样索引重排，每一帧保留原标注顺序。"""
    by_slot = {int(s): i for i,s in enumerate(slots)}
    pieces = [None] * len(slots)
    for p in group_paths(folder, tasks):
        with np.load(p, allow_pickle=False) as z:
            source, n = z["slots"], z["n"]
            selected = [(i,by_slot[s]) for i,s in enumerate(source) if s in by_slot]
            if not selected:
                continue
            bounds = np.r_[0,n.cumsum()]
            values = z["values"]
            require(len(n)==len(source) and bounds[-1]==len(values) and np.all(n>=0), "标注长度错误")
            for i,j in selected:
                require(pieces[j] is None, "重复的训练标注")
                pieces[j] = values[bounds[i]:bounds[i+1]].copy()
    require(all(x is not None for x in pieces), "有训练帧未找到标注")
    counts = np.array([len(x) for x in pieces], dtype=np.int64)
    values = np.concatenate(pieces)
    require(values.shape==(counts.sum(),4) and np.isfinite(values).all(), "点标签无效")
    return counts,values


def targets(labels,work,slots):
    wait_for(labels/"completed.json")
    status = read(labels/"completed.json")
    spec = read(labels/"plan.json")
    sample = read(work/"sample.json")
    require(status["pairs"]==sample["total"] and status["failed"]==0 and
            spec["index"]==sample["index"] and spec["split"]==sample["split"],"标注和抽样不一致")
    counts, values = gather(labels, spec["tasks"], slots)
    require(counts.min()>0, f"有 {(counts==0).sum()} 帧没有有效监督点")
    radius = np.linalg.norm(values[:,2:],axis=1)
    info = dict(pairs=len(slots), points=len(values), min_points=int(counts.min()),
                large=int((radius>2).sum()), gt8=int((radius>8).sum()), gt12=int((radius>12).sum()),
                counts=hashlib.sha256(counts).hexdigest(), values=hashlib.sha256(values).hexdigest(),
                tracker=spec["tracker"])
    write(work/"targets.json",info)
    log("训练标注就绪", info)
    return counts, values


def pixels(work,slots):
    from compression import zstd
    wait_for(work/"pixels.json")
    frames = np.empty((len(slots), *SHAPE), dtype=np.uint8)
    cursor = 0
    for item in read(work/"pixels.json"):
        size = item["size"]
        require(item["start"]==cursor and size>0,"像素分块索引错误")
        data = (work/"pixels"/f"{cursor:05}.zst").read_bytes()
        require(hashlib.sha256(data).hexdigest()==item["sha256"], "像素分块校验失败")
        frames[cursor:cursor+size] = np.frombuffer(zstd.decompress(data), np.uint8).reshape(size,*SHAPE)
        cursor += size
        if cursor%10240==0:
            log("载入像素",cursor)
    require(cursor==len(frames), "缺少像素分块")
    log("像素就绪",cursor)
    return torch.from_numpy(frames)


class Subset:
    def __init__(self, images, counts, values):
        self.images = images
        self.bounds = np.r_[0,counts.cumsum()]
        self.xy = torch.from_numpy(values[:,:2].copy()).cuda()
        self.y = torch.from_numpy(values[:,2:].astype(np.float32)).cuda()

    def batch(self, indices, rng):
        starts, ends = self.bounds[indices], self.bounds[indices+1]
        take = np.concatenate([np.arange(a,b) for a,b in zip(starts,ends)])
        ids = np.repeat(np.arange(len(indices)), ends-starts)
        ii = torch.from_numpy(take).cuda()
        frames = torch.index_select(self.images,0,torch.from_numpy(indices)).cuda()
        flips = rng.integers(0,2,2).tolist()
        return flip_and_crop(frames,torch.from_numpy(ids).cuda(),self.xy[ii],self.y[ii],*flips)


def schedule(step,steps):
    warm = max(1,int(.05*steps))
    if step<=warm:
        return .1+.9*step/warm
    return .05+.475*(1+math.cos(math.pi*(step-warm)/(steps-warm)))


def run(project,work,labels):
    torch.set_num_threads(4)
    lock = (work/"train.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out = work/"train"
    out.mkdir(exist_ok=True)
    initial_check = read(work/"smoke/passed.json")
    require(all(initial_check[x] for x in ("ok","frozen_verified","reload_exact")), "短测未通过")
    slots = lock_selection(project,work)
    size = len(slots)
    per_epoch = math.ceil(size/BATCH)
    steps = EPOCHS*per_epoch
    with ThreadPoolExecutor(2) as pool:
        packed = pool.submit(pixels,work,slots)
        marked = pool.submit(targets,labels,work,slots)
        val = Samples(project,"val")
        require(not set(slots).intersection(val.slots),"训练和验证重叠")
        counts, values = marked.result()
        frames = packed.result()
    data = Subset(frames,counts,values)
    del values
    model,opt,initial = initialize(project)
    require(initial==initial_check["initial"],"随机初值与短测不一致")
    cfg = dict(epochs=EPOCHS, pairs=size, steps=steps, batch=BATCH, seed=SEED, initial=initial,
               source=BACKBONE, slots=read(work/"sample.json")["slots"], targets=read(work/"targets.json"),
               pixels=sha(work/"pixels.json"), val=val.info,
               code={p:sha(work/p) for p in ("ten_train.py","whole_train.py","fusion.py","scratch.py","ten_data.py")},
               params={k:sum(p.numel() for p in getattr(model,k).parameters() if p.requires_grad)
                       for k in ("vit","cnn","fusion")})
    if (out/"config.json").exists():
        require(read(out/"config.json")==cfg, "训练配置变化")
    else:
        write(out/"config.json",cfg)
    history = []
    elapsed = 0
    if (out/"latest.pt").exists():
        state = torch.load(out/"latest.pt",map_location="cpu",weights_only=True)
        require(state["cfg"]==cfg, "断点与配置不一致")
        restore(model,state["model"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
        elapsed = history[-1]["seconds"]
    log("开始训练",len(history),"轮已完成",steps,"总步数",cfg["params"])
    start = time.monotonic()-elapsed
    for epoch in range(len(history)+1,EPOCHS+1):
        rng = np.random.default_rng(SEED+epoch)
        order = rng.permutation(size)
        seen = np.zeros(size,dtype=bool)
        losses = []
        points = 0
        for j in range(0,size,BATCH):
            indices = order[j:j+BATCH]
            require(not seen[indices].any(),"重复帧")
            seen[indices] = True
            step = (epoch-1)*per_epoch+j//BATCH+1
            batch = data.batch(indices,rng)
            ratio = schedule(step,steps)
            stats = update(model,opt,batch,ratio,inspect=j==0)
            losses.append(stats["loss"])
            points += len(batch[-1])
            if j==0 or step%50==0:
                write(out/"progress.json",dict(epoch=epoch,step=step,total=steps,pairs=int(seen.sum()),
                      points=points,seconds=time.monotonic()-start,**stats))
        require(seen.all() and points==len(data.y) and step==epoch*per_epoch, "轮次覆盖不完整")
        require(digest(model.vit)==initial["vit"],"冻结骨干发生变化")
        scores,_,_ = evaluate(model,val,BATCH)
        record = dict(epoch=epoch,step=step,total=steps,pairs=size,points=points,
                      seconds=time.monotonic()-start, loss=float(np.mean(losses)),frozen=True,
                      order=hashlib.sha256(order).hexdigest(),score=selection(scores["fusion"]),
                      validation=scores,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        history.append(record)
        save_state(out/f"epoch_{epoch:02}.pt",trainable(model))
        save_state(out/"latest.pt",dict(cfg=cfg,model=trainable(model),opt=opt.state_dict(),history=history))
        write(out/"history.json",history)
        write(out/"progress.json",record)
        log("已完成",epoch,"轮",step,"步","验证",scores["fusion"])
    winner = min(history,key=lambda h:h["score"])["epoch"]
    for name,epoch in (("best",winner),("final",EPOCHS)):
        source = out/f"epoch_{epoch:02}.pt"
        tmp = out/f"{name}.part"
        tmp.write_bytes(source.read_bytes())
        tmp.replace(out/f"{name}.pt")
    require(len(history)==len({h["order"] for h in history})==EPOCHS and
            all(h["step"]==i*per_epoch and h["points"]==len(data.y) and h["pairs"]==size and h["frozen"]
                for i,h in enumerate(history,1)), "训练记录检查失败")
    require(sha(project/"encoder_p0_20270101/runs/C/teacher_step003720.safetensors")==BACKBONE,
            "原骨干文件变化")
    write(out/"trained.json",dict(winner=winner,elapsed=history[-1]["seconds"],step=steps,pairs=size,
          pair_visits=EPOCHS*size,points_per_epoch=len(data.y),frozen=digest(model.vit)==initial["vit"],
          final_sha256=sha(out/"final.pt"),best_sha256=sha(out/"best.pt")))
    del data,frames,val,opt
    log("验证集已选定第",winner,"轮，开始留出评估")
    for tag in ("holdout","independent"):
        test = Samples(project,tag)
        require(not set(slots).intersection(test.slots),"训练和评估重叠")
        for key in ("final","best"):
            restore(model,torch.load(out/f"{key}.pt",weights_only=True,map_location="cpu"))
            scores,pred,local = evaluate(model,test,BATCH)
            write(out/f"{tag}_{key}.json",scores)
            np.savez_compressed(out/f"{tag}_{key}.npz",fusion=pred.cpu().numpy(),local=local.cpu().numpy())
            log(tag,key,scores["fusion"])
    from whole_check import evaluate_candidates
    evaluate_candidates(project,work,model,initial)
    write(out/"complete.json",dict(done=True,epochs=EPOCHS,time=time.ctime()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("project","work","labels"):
        p.add_argument("--"+arg,type=Path,required=True)
    args = p.parse_args()
    run(args.project.resolve(),args.work.resolve(),args.labels.resolve())
