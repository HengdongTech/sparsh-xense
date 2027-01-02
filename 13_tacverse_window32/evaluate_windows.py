"""用与历史实验相同的黑点和完整序列重抽评估原 CNN、10% 独立 CNN 和已有融合预测。"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:False')
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='4'
from pathlib import Path
import sys
import numpy as np
import centered as c
import summarize_points as tables
from prepare_windows import ROOT, check, read, write, sha


def bootstrap(y,pred,ids,weights):
    r=np.linalg.norm(y,axis=1)
    e=np.linalg.norm(pred-y,axis=1)
    scores,counts=tables.evaluate(y,pred,ids,weights)
    for name,mask in [('epe_gt12',r>12),('epe_8_12',(r>8)&(r<=12)),('hit1',r>2)]:
        val=e if name!='hit1' else (e<=1)
        den=weights@np.bincount(ids[mask],minlength=weights.shape[1])
        num=weights@np.bincount(ids[mask],weights=val[mask],minlength=weights.shape[1])
        scores[name]=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
        counts[name]=den
    return scores,counts


def run(project,out):
    old=project/'deformation_20270102'
    prior=old/'runs/window32'
    fusion=project/'tenpct-fusion-20270102/train'
    fit=read(out/'fit.json')
    check(sha(prior/'model.pt')=='2467bcfd1671eb2dd3d4ff4cded83cdbd8e5aa7481cdb588f0d97df9e4ff834c','旧权重不一致')
    check(sha(out/'model.pt')==fit['sha256'] and fit['reload_exact'] and len(fit['curve'])==24,'训练未完成')
    check(fit['epoch']==min(fit['curve'],key=lambda r:r['criterion'])['epoch'] and
          fit['views']==min(fit['inference_candidates'],key=lambda r:r['criterion'])['views'],'选模错误')
    tables.write_table(out/'epochs.csv',fit['curve'])
    before=c.load(prior/'model.pt')
    model=c.load(out/'model.pt')
    check(model.views==fit['views'] and before.views==8,'视图个数错误')
    with np.load(ROOT/'targets.npz') as z:
        train=set(z['slots'])
    summaries=[]
    pairs=[]
    points=[]
    audit={}
    tables.UNITS['hit1']='fraction'
    for tag in ('independent','holdout'):
        data=old/'data'
        with np.load(data/(tag+'.npz')) as z:
            y=z['y'].astype(float)
            ids=z['ids']
            slots=z['slots']
        n=len(slots)
        check(not train.intersection(slots) and np.array_equal(np.unique(ids),np.arange(n)),'训练测试交叉或点编号有误')
        x=np.load(data/(tag+'_windows.npy'),mmap_mode='c')
        oldpred=c.predict(before,x)
        saved=np.load(prior/(tag+'.npy'))
        np.testing.assert_allclose(oldpred,saved,atol=1e-5,rtol=1e-5)
        pred={'old':saved,'new':c.predict(model,x)}
        if model.views!=8:
            model.views=8
            pred['new8']=c.predict(model,x)
            model.views=fit['views']
        with np.load(fusion/(tag+'_all.npz')) as z:
            np.testing.assert_array_equal(z['baseline'],saved)
            pred.update(fusion=z['best_8'],joint_local=z['best_local8'])
        np.savez_compressed(out/(tag+'.npz'),**pred)
        w=tables.draw_weights(n)
        stats={}
        r=np.linalg.norm(y,axis=1)
        for key,p in pred.items():
            check(p.shape==y.shape and np.isfinite(p).all(),'预测形状或数值错误')
            stats[key]=bootstrap(y,p,ids,w)
            row=tables.summary(stats[key],0)
            summaries.append(dict(tag=tag,key=key,n_gt12=int((r>12).sum()),**row))
            print(tag,key,'大位移',row['large'],'运动点',row['motion'],'虚动率',row['false_motion'],'极端',row['epe_gt12'],flush=True)
        for candidate in ('new','new8'):
            if candidate not in pred:
                continue
            for base in ('old','fusion','joint_local'):
                for line in tables.paired_rows(candidate,base,n,stats[candidate],stats[base]):
                    pairs.append(dict(tag=tag,**line))
        for i in np.flatnonzero(r>2):
            row=dict(tag=tag,slot=slots[ids[i]],idx=i,dx=y[i,0],dy=y[i,1],magnitude=r[i])
            for key in ('old','new','fusion'):
                row[key+'_epe']=np.linalg.norm(pred[key][i]-y[i])
            points.append(row)
        audit[tag]=dict(traces=n,large_traces=len(set(ids[r>2])),gt12_traces=len(set(ids[r>12])),
                        old_max_diff=float(np.abs(oldpred-saved).max()),old_sha256=sha(prior/'model.pt'),
                        targets=sha(data/(tag+'.npz')),train_overlap=0)
    check(len(points)==2066,'大位移覆盖错误')
    tables.write_table(out/'comparison.csv',summaries)
    tables.write_table(out/'paired.csv',pairs)
    tables.write_table(out/'points_large.csv',points)
    write(out/'audit.json',dict(done=True,seed=fit['seed'],test=audit,bootstraps=tables.REPEATS,
                                weights=sha(out/'model.pt'),original_replaced=False))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),ROOT/sys.argv[2])
