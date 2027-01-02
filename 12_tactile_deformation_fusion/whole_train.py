"""冻结 C 组全局 ViT，使用 TacVerse 全部训练帧对训练随机初始化的局部 CNN 和融合头。"""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

from scratch import (Samples, build, evaluate, require, save_state, selection, sha, write)
from fusion import loss_fn
from whole_labels import ANCHOR, SPLIT
from safetensors.torch import load_file
import numpy as np
import torch

BACKBONE = "4f8a3f8c0db766c9d9ca567d29028a1cff7d6c4b0ee0180bc7a55245c52de091"
SEED = 20270102
GROUP = 4
BATCH = 32


def read(file):
    return json.loads(file.read_text())


def log(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def digest(module):
    h = hashlib.sha256()
    for name, t in module.state_dict().items():
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def initialize(project):
    model = build(project, SEED)
    source = project / "encoder_p0_20270101/runs/C/teacher_step003720.safetensors"
    require(sha(source) == BACKBONE, "C 组原始 Teacher 摘要不匹配")
    model.vit.load_state_dict(load_file(str(source)), strict=True)
    model.vit.eval().requires_grad_(False)
    # 只给新的局部 CNN 和融合头分配优化器状态。
    groups = []
    for module, peak in [(model.cnn, .002), (model.fusion, .0006)]:
        for decay in (True,False):
            params = [t for t in module.parameters() if (t.ndim > 1) == decay]
            groups.append(dict(params=params, peak=peak, lr=peak, weight_decay=.01 if decay else 0.))
    require({id(t) for g in groups for t in g["params"]} ==
            {id(t) for t in model.parameters() if t.requires_grad}, "优化器接入错误")
    opt = torch.optim.AdamW(groups, fused=True)
    hashes = {k: digest(getattr(model,k)) for k in ("vit","cnn","fusion")}
    return model, opt, hashes


def update(model,opt,batch,scale,inspect=False):
    model.cnn.train()
    model.fusion.train()
    require(not model.vit.training,"全局编码器必须保持评估模式")
    for g in opt.param_groups:
        g["lr"] = g["peak"] * scale
    opt.zero_grad(set_to_none=True)
    refs=[model.cnn.stem[0][0].weight, model.fusion.scene[1].weight,
          model.fusion.marker[1].weight, model.fusion.readout[-1].weight]
    prior=[x.detach().clone() for x in refs] if inspect else []
    y=batch[-1]
    pred, local, logits = model(*batch[:-1])
    heat = -((model.cnn.grid[None] - y[:, None]).square().sum(-1)) / (2 * .85 ** 2)
    ce = -(heat.softmax(1)*logits.log_softmax(1)).sum(1)
    r=y.norm(dim=1)
    weights=1.+4*(r>.5)+11*(r>2)+8*(r>4)
    loss=loss_fn(pred,y)+.5*loss_fn(local,y)+.15*(weights*ce).sum()/weights.sum()
    require(torch.isfinite(loss).item(),"训练损失非有限")
    loss.backward()
    norms={k:float(torch.nn.utils.clip_grad_norm_(getattr(model,k).parameters(),
                                                  1.,error_if_nonfinite=True)) for k in ("cnn","fusion")}
    require(min(norms.values())>0,"局部分支或融合头没有梯度")
    if inspect:
        require(all(x.grad is None for x in model.vit.parameters()),"冻结骨干出现梯度")
        require(all(x.grad is not None and x.grad.norm().item()>0 for x in refs),"分支投影无梯度")
    opt.step()
    if inspect:
        require(all(not torch.equal(a,b) for a,b in zip(prior,refs)),"预期权重没有更新")
    return dict(loss=float(loss.detach()),gradients=norms,checked=inspect)


def group_paths(folder,tasks):
    return [folder/(f+".npz") for t in tasks for f in t["files"]]


def loaded(project,folder,tasks,allowed):
    # 标注与训练流水执行，等待时不丢弃慢分片。
    paths=group_paths(folder,tasks)
    start=time.monotonic()
    while any(not f.exists() for f in paths):
        if (folder/"problems.json").exists():
            failed={a for a,b in read(folder/"problems.json")}
            require(not any(f.stem in failed and not f.exists() for f in paths),"标注分片失败，请修复后续跑")
        require(time.monotonic()-start<7200,"本组等待标注超过两小时")
        time.sleep(5)
    slots=[]; counts=[]; labels=[]
    for f in paths:
        with np.load(f,allow_pickle=False) as z:
            slots.append(z["slots"])
            counts.append(z["n"])
            labels.append(z["values"])
    slots=np.concatenate(slots)
    counts=np.concatenate(counts)
    values=np.concatenate(labels)
    require(len(slots)==len(counts)==sum(t["count"] for t in tasks)
            and len(np.unique(slots))==len(slots) and set(slots)<=allowed, "分组索引错误")
    require(int(counts.sum())==len(values) and values.shape[1]==4 and np.isfinite(values).all(),
            "标注格式错误")
    require(np.all(counts>0),"存在没有有效监督点的训练帧，请先核查")
    order=np.argsort(slots)
    slots=slots[order]
    bounds=np.r_[0,counts.cumsum()]
    index=np.concatenate([np.arange(bounds[i],bounds[i+1]) for i in order])
    values=values[index]
    counts=counts[order]
    cache=np.load(project/ANCHOR/"ssl_pairs_u8.npy",mmap_mode="r")
    imgs=cache[slots]
    return slots,counts,values,imgs


def on_device(raw):
    slots,counts,values,imgs=raw
    data=Samples.__new__(Samples)
    data.size=len(slots)
    data.slots=slots
    data.bounds=np.r_[0,counts.cumsum()]
    data.xy=torch.as_tensor(values[:,:2],device="cuda")
    data.y=torch.as_tensor(values[:,2:],device="cuda",dtype=torch.float32)
    data.images=torch.from_numpy(imgs).cuda()
    return data


def trainable(model):
    return dict(cnn=model.cnn.state_dict(),fusion=model.fusion.state_dict(),backbone=BACKBONE)


def restore(model,state):
    require(state["backbone"]==BACKBONE,"骨干不一致")
    model.cnn.load_state_dict(state["cnn"],strict=True)
    model.fusion.load_state_dict(state["fusion"],strict=True)


def smoke(project,work):
    out=work/"smoke"
    out.mkdir(exist_ok=False)
    model,opt,initial=initialize(project)
    train=Samples(project,"train",BATCH)
    val=Samples(project,"val",32)
    batch=train.batch(np.arange(BATCH))
    history=[update(model,opt,batch,.3,True) for _ in range(8)]
    require(history[-1]["loss"]<history[0]["loss"],"固定批次短测未下降")
    result,pred,_=evaluate(model,val,16)
    require(digest(model.vit)==initial["vit"],"短测骨干权重漂移")
    save_state(out/"check.pt",trainable(model))
    second,_,repeat=initialize(project)
    require(initial==repeat,"无法复现初始参数")
    restore(second,torch.load(out/"check.pt",weights_only=True,map_location="cpu"))
    _,check,_=evaluate(second,val,16)
    torch.testing.assert_close(check,pred,atol=0,rtol=0)
    result=dict(ok=True,history=history,initial=initial,backbone=BACKBONE,validation=result,
                frozen_verified=True,reload_exact=True,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    write(out/"passed.json",result)
    log("短测通过",history[0]["loss"],history[-1]["loss"],initial)


def validate_locks(project,work):
    labels=work/"labels"
    plan=read(labels/"plan.json")
    require(sha(project/ANCHOR/"split_manifest.json")==plan["split"]==SPLIT,"训练划分已变化")
    require(sha(project/ANCHOR/"pair_index.jsonl")==plan["index"],"帧对索引已变化")
    split=read(project/ANCHOR/"split_manifest.json")["splits"]
    allowed=set(split["train"])
    tasks=plan["tasks"]
    require(len(allowed)==401759==sum(t["count"] for t in tasks) and len(tasks)==168,
            "总帧对或任务不符")
    require(not allowed.intersection(split["val"]+split["test"]),"划分有重叠")
    return [tasks[i:i+GROUP] for i in range(0,len(tasks),GROUP)],allowed


def run(project,work):
    import fcntl
    lock=(work/"train.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    labels=work/"labels"
    checks=read(work/"smoke/passed.json")
    require(checks["ok"] and checks["frozen_verified"] and checks["reload_exact"],"短测未通过")
    groups,allowed=validate_locks(project,work)
    steps=sum(math.ceil(sum(t["count"] for t in group)/BATCH) for group in groups)
    out=work/"train"
    out.mkdir(exist_ok=True)
    model,opt,initial=initialize(project)
    require(initial==checks["initial"],"正式训练未从同样的随机初值开始")
    val=Samples(project,"val")
    cfg=dict(seed=SEED,source=BACKBONE,initial=initial,steps=steps,batch=BATCH,groups=len(groups),
             tasks=168,pairs=len(allowed),plan=sha(labels/"plan.json"),script=sha(Path(__file__)),
             params={n:sum(t.numel() for t in getattr(model,n).parameters() if t.requires_grad)
                     for n in ("vit","cnn","fusion")})
    if (out/"config.json").exists():require(read(out/"config.json")==cfg,"已有运行配置不同")
    else:write(out/"config.json",cfg)
    index=step=elapsed=points=0
    seen=set()
    history=[]
    best=math.inf
    if (out/"latest.pt").exists():
        state=torch.load(out/"latest.pt",map_location="cpu",weights_only=True)
        require(state["cfg"]==cfg,"恢复配置不一致")
        restore(model,state["model"])
        opt.load_state_dict(state["opt"])
        seen=set(state["slots"])
        history=state["history"]
        index=len(history)
        step=history[-1]["step"]
        elapsed=history[-1]["seconds"]
        points=history[-1]["points"]
        best=min(r["score"] for r in history)
        require(seen<=allowed and len(seen)==history[-1]["pairs"],"断点帧对清单错误")
        log("从完整组恢复",index,step)
    start=time.monotonic()-elapsed
    def fetch(i):
        return loaded(project,labels,groups[i],allowed)
    log("全量运行",cfg)
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(fetch,index) if index<len(groups) else None
        for i in range(index,len(groups)):
            data=on_device(future.result())
            future=pool.submit(fetch,i+1) if i+1<len(groups) else None
            require(not seen.intersection(data.slots),"检测到重复帧对")
            rng=np.random.default_rng(SEED+i)
            order=rng.permutation(data.size)
            losses=[]
            for j in range(0,data.size,BATCH):
                indices=order[j:j+BATCH]
                batch=data.batch(indices,rng)
                step+=1
                warm=int(.05*steps)
                ratio=(.1+.9*step/warm if step<=warm else
                       .05+.475*(1+math.cos(math.pi*(step-warm)/(steps-warm))))
                record=update(model,opt,batch,ratio,inspect=j==0)
                losses.append(record["loss"])
                points+=len(batch[-1])
                seen.update(map(int,data.slots[indices]))
                if j==0 or step%50==0:
                    write(out/"progress.json",dict(group=i+1,pairs=len(seen),points=points,
                          step=step,total=steps,seconds=time.monotonic()-start,**record))
            require(digest(model.vit)==initial["vit"],"全局模型摘要变化")
            scores,_,_=evaluate(model,val,32)
            score=selection(scores["fusion"])
            hist=dict(group=i+1,pairs=len(seen),points=points,step=step,loss=float(np.mean(losses)),
                      seconds=time.monotonic()-start,score=score,validation=scores,frozen=True,
                      peak_gib=torch.cuda.max_memory_allocated()/2**30)
            history.append(hist)
            # 每个已完成组保留独立的轻量权重。最优候选只看验证集，最终组始终单列。
            save_state(out/f"group_{i+1:02d}.pt",trainable(model))
            if score<best:
                best=score
                save_state(out/"best.pt",trainable(model))
            save_state(out/"latest.pt",dict(cfg=cfg,model=trainable(model),opt=opt.state_dict(),
                       slots=sorted(seen),history=history))
            write(out/"history.json",history)
            write(out/"progress.json",hist)
            log("已完成组",i+1,"帧对",len(seen),"步数",step,"验证大位移",scores["fusion"]["large"])
            del data
    require(seen==allowed and step==steps,"未完整覆盖训练划分")
    summary=read(labels/"completed.json")
    require(points==summary["valid"] and len(seen)==summary["pairs"],"总点数或帧数与标注不一致")
    winner=min(history,key=lambda r:r["score"])["group"]
    save_state(out/"final.pt",trainable(model))
    write(out/"trained.json",dict(winner=winner,elapsed=time.monotonic()-start,step=step,pairs=len(seen),
          points=points,final_sha256=sha(out/"final.pt"),best_sha256=sha(out/"best.pt"),
          frozen=digest(model.vit)==initial["vit"]))
    for tag in ("holdout","independent"):
        test=Samples(project,tag)
        require(not seen.intersection(test.slots),"训练和评估重叠")
        for key in ("final","best"):
            restore(model,torch.load(out/f"{key}.pt",weights_only=True,map_location="cpu"))
            scores,pred,local=evaluate(model,test,32)
            write(out/f"{tag}_{key}.json",scores)
            np.savez_compressed(out/f"{tag}_{key}.npz",fusion=pred.cpu().numpy(),local=local.cpu().numpy())
            log(tag,key,scores)
    write(out/"complete.json",dict(done=True,groups=len(history),time=time.ctime()))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--project",type=Path,required=True)
    a.add_argument("--work",type=Path,required=True)
    a.add_argument("--smoke",action="store_true")
    args=a.parse_args()
    (smoke if args.smoke else run)(args.project.resolve(),args.work.resolve())
