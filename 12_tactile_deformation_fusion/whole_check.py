"""核对完整训练覆盖，独立比较原 CNN、全量融合及按起点预测选择的保守方案。"""
import argparse
import csv
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch
from torch.nn import functional as F
from fusion import marker_features
from whole_train import initialize, read, restore, validate_locks, BACKBONE, digest, BATCH
from scratch import Samples, evaluate, require, sha, write

LOCAL = "2467bcfd1671eb2dd3d4ff4cded83cdbd8e5aa7481cdb588f0d97df9e4ff834c"


def conservative(old, candidate):
    """只允许更正原模型已判为大位移的点。判断不访问参考位移。"""
    mask = np.linalg.norm(old, axis=1) > 2.
    return np.where(mask[:, None], candidate, old)


@torch.no_grad()
def multiview(model, data, centered):
    # 局部 CNN 做同基线的八视图平均。全局图块与热图保持原坐标系。
    outputs = []
    locals_ = []
    model.eval()
    for i in range(0, data.size, BATCH):
        x, crop, ids, xy, _ = data.batch(np.arange(i, min(i+BATCH, data.size)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok = model.vit.forward_features(x.float()/255.)["x_norm_patchtokens"]
            tok = F.layer_norm(tok, (768,))
            _, logits = model.cnn(crop)
        scene, patch = marker_features(tok, ids, xy)
        delta = centered._infer(model.cnn, crop, 8)
        outputs.append(model.fusion(scene, patch, logits.float().softmax(-1), delta))
        locals_.append(delta)
    return torch.cat(outputs).cpu().numpy(), torch.cat(locals_).cpu().numpy()


def verification(project, work):
    out = work/"train"
    groups, allowed = validate_locks(project,work)
    main = read(out/"trained.json")
    config = read(out/"config.json")
    labels = read(work/"labels/completed.json")
    history = read(out/"history.json")
    state = torch.load(out/"latest.pt", weights_only=True, map_location="cpu")
    require(len(groups)==len(history)==len(state["history"]), "检查点不完整")
    require(len(state["slots"])==len(allowed) and set(state["slots"])==allowed, "训练集合不符")
    require(all(h["frozen"] for h in history) and main["frozen"] and config["params"]["vit"]==0,
            "骨干冻结核验不符")
    require(main["points"]==labels["valid"] and labels["pairs"]==len(allowed), "使用的标记点不符")
    require(main["step"]==config["steps"] and main["winner"]==min(history,key=lambda h:h["score"])["group"],
            "总步数或选模不一致")
    for k in ("best","final"):
        require(sha(out/(k+".pt"))==main[k+"_sha256"],"检查点摘要错误")
    model, _, hashes = initialize(project)
    require(hashes==config["initial"] and hashes==read(work/"smoke/passed.json")["initial"],"初始状态不符")
    evaluate_candidates(project, work, model, hashes)


def evaluate_candidates(project, work, model, hashes):
    """训练审计完成后，按相同口径比较各候选与原始基线。"""
    out = work / "train"
    config = read(out / "config.json")
    reference = project/"deformation_20270102"
    model_dir = reference/"runs/window32"
    require(sha(model_dir/"model.pt")==LOCAL and config["source"]==BACKBONE,"旧权重变化")
    # 这些是已保存的迁移结果，不作为新的训练样本或新的迁移测量。
    prior = project/"encoder_p0_20270101/scores/C_3720"
    controls = {}
    for key in ("avg12","avg9","avgmix"):
        p = prior/("gel_"+key+".json")
        before = read(p)["test"]
        controls[key] = dict(f1=before["slip"]["f1"],force=before["force"]["vector_mae"],sha256=sha(p))
    sys.path.insert(0,str(reference))
    import centered
    import summarize_points as tables
    rows, comparisons, indicators = [], [], {}
    for tag in ("holdout","independent"):
        data = Samples(project, tag)
        with np.load(reference/"data"/(tag+".npz")) as f:
            truth = f["y"]
        with np.load(out/(tag+"_final.npz")) as f:
            results = {"final": f["fusion"],"final_local": f["local"]}
        results["baseline"] = np.load(model_dir/(tag+".npy"))
        results["best"] = np.load(out/(tag+"_best.npz"))["fusion"]
        for kind in ("best","final"):
            saved = torch.load(out/(kind+".pt"),weights_only=True,map_location="cpu")
            restore(model,saved)
            require(digest(model.vit)==hashes["vit"],"重载后骨干变化")
            _, again, _ = evaluate(model,data,BATCH)
            np.testing.assert_allclose(again.cpu().numpy(),results[kind],rtol=1e-5,atol=2e-5)
            multi, local = multiview(model,data,centered)
            results[kind+"_8"] = multi
            results[kind+"_local8"] = local
        results["guarded"] = conservative(results["baseline"], results["final_8"])
        np.savez_compressed(out/(tag+"_all.npz"), **results)
        weights = tables.draw_weights(data.size)
        stats = {}
        for name, pred in results.items():
            require(pred.shape==truth.shape and np.isfinite(pred).all(),"预测数目或内容无效")
            scores, counts = tables.evaluate(truth, pred, data.ids, weights)
            error = np.linalg.norm(pred-truth,axis=1)
            radius = np.linalg.norm(truth,axis=1)
            for metric,mask in {"epe_gt12":radius>12,"epe_8_12":(radius>8)&(radius<=12)}.items():
                numer=weights@np.bincount(data.ids[mask],weights=error[mask],minlength=data.size)
                denom=weights@np.bincount(data.ids[mask],minlength=data.size)
                scores[metric]=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>0)
                counts[metric]=denom
            stats[name] = scores, counts
            row = tables.summary(stats[name],0)
            rows.append(dict(tag=tag,key=name,n_gt12=int((radius>12).sum()),
                             hit1=float((error[radius>2]<=1).mean()),**row))
        for name in results:
            if name=="baseline": continue
            for row in tables.paired_rows(name,"baseline",data.size,stats[name],stats["baseline"]):
                comparisons.append(dict(tag=tag,**row))
        for name in ("final","best"):
            for row in tables.paired_rows(name+"_8",name+"_local8",data.size,stats[name+"_8"],stats[name+"_local8"]):
                comparisons.append(dict(tag=tag,**row))
        indicators[tag] = {}
        for name in ("final_8","best_8","guarded"):
            delta={r["metric"]:r for r in comparisons if r["key"]==name and r["baseline"]=="baseline" and r["tag"]==tag}
            indicators[tag][name] = dict(large_lower=bool(delta["large"]["ci_high"]<0),
                                         motion_no_worse=bool(delta["motion"]["delta"]<=0),
                                         false_no_worse=bool(delta["false_motion"]["delta"]<=0),
                                         extreme_no_worse=bool(delta["epe_gt8"]["delta"]<=0 and delta["epe_gt12"]["delta"]<=0))
        require(indicators[tag]["guarded"]["false_no_worse"],"保守选择出现额外虚动")
    tables.write_table(out/"comparison.csv",rows)
    tables.write_table(out/"paired.csv",comparisons)
    write(out/"audit.json",dict(coverage=True,original_cnn=LOCAL,original_vit=BACKBONE,prior_gel=controls,
                                indicators=indicators,automatically_replaced=False))
    print("训练、权重与配对审计完成",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    a=p.parse_args()
    verification(a.project.resolve(),a.work.resolve())
