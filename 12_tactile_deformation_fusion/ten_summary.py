"""将完成的训练记录转成逐轮指标，并从原始参考和逐点预测独立复算平均误差。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from whole_labels import require, sha


def table(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    return json.loads(path.read_text())


def verify_training(work):
    out = work/"train"
    history = read(out/"history.json")
    summary = read(out/"trained.json")
    config = read(out/"config.json")
    split = read(work/"split_audit.json")
    require(not any(split["overlaps"].values()), "有重复序列")
    require(config["initial"]==read(work/"smoke/passed.json")["initial"] and config["params"]["vit"]==0,
            "初始参数或冻结状态错误")
    ids = np.load(work/"slots.npy")
    require(config["slots"]==hashlib.sha256(ids).hexdigest() and len(np.unique(ids))==len(ids)==40176,
            "抽样序号不符")
    require(len(history)==10 and summary["pair_visits"]==401760 and summary["frozen"],"训练未完成")
    winner = min(history,key=lambda x:x["score"])["epoch"]
    require(winner==summary["winner"],"选轮不符")
    for name, number in (("best",winner),("final",10)):
        require(sha(out/f"{name}.pt")==sha(out/f"epoch_{number:02}.pt")==summary[name+"_sha256"],
                "选出的权重与保存轮次不一致")
    rows = []
    for i,h in enumerate(history,1):
        rng = np.random.default_rng(config["seed"]+i)
        require(h["frozen"] and h["step"]==1256*i and h["pairs"]==40176 and h["epoch"]==i and
                h["points"]==summary["points_per_epoch"] and
                h["order"]==hashlib.sha256(rng.permutation(len(ids))).hexdigest(), "轮次或顺序有误")
        row = {k:h[k] for k in ("epoch","step","pairs","points","seconds","loss","score","frozen")}
        row["selected"] = i==winner
        for name,metrics in h["validation"].items():
            row.update({name+"_"+k:v for k,v in metrics.items()})
        rows.append(row)
    table(work/"epochs.csv",rows)


def verify_results(project,work):
    out = work/"train"
    with (out/"comparison.csv").open(encoding="utf-8-sig") as f:
        data = {(r["tag"],r["key"]):r for r in csv.DictReader(f)}
    points, strata = [], []
    for tag in ("holdout","independent"):
        with np.load(project/"deformation_20270102/data"/(tag+".npz")) as z:
            y,xy,ids,slots = (z[k] for k in ("y","xy","ids","slots"))
        r = np.linalg.norm(y,axis=1)
        masks = {"large":r>2,"motion":r>.5,"epe_gt8":r>8,"epe_gt12":r>12,
                 "epe_2_4":(r>2)&(r<=4),"epe_4_8":(r>4)&(r<=8),"epe_8_12":(r>8)&(r<=12)}
        with np.load(out/(tag+"_all.npz")) as z:
            preds = {k:z[k] for k in z.files}
        errors = {}
        for k,p in preds.items():
            e = np.linalg.norm(y-p,axis=1)
            errors[k] = e
            scores = {m:e[mask].mean() for m,mask in masks.items()}
            scores["false_motion"] = (np.linalg.norm(p[r<=.5],axis=1)>.5).mean()
            scores["hit1"] = (e[r>2]<=1).mean()
            for metric,v in scores.items():
                np.testing.assert_allclose(float(data[tag,k][metric]),v,atol=1e-6,rtol=1e-6)
            for m,mask in masks.items():
                strata.append(dict(tag=tag,key=k,metric=m,points=int(mask.sum()),traces=len(set(ids[mask])),
                                   mean=scores[m],median=np.median(e[mask]),p95=np.percentile(e[mask],95),
                                   within1=(e[mask]<=1).mean(),over4=int((e[mask]>4).sum())))
        for i in np.flatnonzero(r>2):
            row = dict(tag=tag,seq=ids[i],slot=slots[ids[i]],idx=i,x=xy[i,0],y=xy[i,1],
                       dx=y[i,0],dy=y[i,1],magnitude=r[i])
            for k in ("baseline","best_8","best_local8","final_8","guarded"):
                row.update({k+"_dx":preds[k][i,0],k+"_dy":preds[k][i,1],k+"_epe":errors[k][i]})
            points.append(row)
    table(work/"strata.csv",strata)
    table(work/"points_large.csv",points)
    print("逐轮检查、逐点指标复算通过，大位移点数",len(points))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    args = p.parse_args()
    verify_training(args.work)
    verify_results(args.project,args.work)
