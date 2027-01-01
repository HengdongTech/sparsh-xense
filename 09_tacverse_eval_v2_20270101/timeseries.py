"""从逐帧检测缓存提取每个初始编号的末帧状态，比较固定锚点时补回中间帧的影响。"""
import csv
import json
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
import sys
if '--fresh' in sys.argv:
    OUT=OUT/'fresh'
SRC=OUT/'continuous'
MODES=['base','cnn','lowfloat']

def gather():
    ids=json.loads((SRC/'ids.json').read_text())
    assert len(ids)==len(set(ids))==(54 if "--fresh" in sys.argv else 56)
    blocks=[]
    total=0
    for i in sorted(ids):
        sides=[]
        for m in ['ref']+MODES:
            with np.load(SRC/f'{i}_{m}.npz') as data:
                if m=='ref':
                    b=data['b']
                    sizes=len(data['sizes'])
                    total+=sizes
                else:
                    assert np.array_equal(b,data['b']) and sizes==len(data['sizes'])
                sides.append(np.stack([data['sparse'],data['full']],1))
        states=np.stack(sides,2)
        old=states[:,0]
        with np.load(OUT/'pairs'/f'test_{i}.npz') as z:
            for j,k in enumerate(['ref']+MODES):
                np.testing.assert_allclose(old[:,j],z[k][:,2:5] if k=='ref' else z[k],atol=1e-7,rtol=0)
        blocks.append((i,sizes,b,states))
    length=np.array([len(b) for i,t,b,state in blocks])
    return dict(ids=np.repeat([i for i,t,b,s in blocks],length), pid=np.concatenate([np.arange(n) for n in length]),
                frames=np.array([t for i,t,b,s in blocks]), b=np.vstack([b for i,t,b,s in blocks]),
                states=np.concatenate([s for i,t,b,s in blocks]),total=np.array(total))

def describe(ids,err,mask):
    # 自助抽样以本批全部有运动的序列为单位，每次汇总共同点。
    idx=np.unique(ids,return_inverse=True)[1].ravel()
    n=idx.max()+1
    sample=np.random.default_rng(20270101).integers(0,n,(5000,n))
    counts=np.bincount(idx[mask],minlength=n)
    size=counts[sample].sum(1)
    counts_used=counts>0
    out={'n':int(mask.sum()),'sequences':int(counts_used.sum())}
    for j,k in enumerate(MODES):
        e=err[:,j]
        d=e-err[:,0]
        sums=np.bincount(idx[mask],weights=d[mask],minlength=n)
        boot=sums[sample].sum(1)
        dist=boot[size>0]/size[size>0]
        out[k]=dict(mean=float(e[mask].mean()) if mask.any() else None,
                    delta=float(d[mask].mean()) if mask.any() else None,
                    ci=np.percentile(dist,[2.5,97.5]).tolist() if len(dist) else None,
                    wins=int((sums<0).sum()))
    return out

def compare(d):
    s,b,ids,pid=[d[k] for k in ('states','b','ids','pid')]
    valid=s[:,:,0,2].astype(bool)
    ref=s[:,:,0,:2]
    length=np.linalg.norm(ref-b[:,None],axis=-1)
    moving=valid&(length>.5)
    ok=s[:,:,1:,2].astype(bool)
    err=np.linalg.norm(s[:,:,1:,:2]-ref[:,:,None],axis=-1)
    sep=np.linalg.norm(ref[:,0]-ref[:,1],axis=1)
    both=valid.all(1)
    same=both&(sep<1e-6)
    fixed=same&moving.all(1)&ok.all((1,2))
    result=dict(n_seq=len(np.unique(ids)),n_frames=int(d['total']),valid_both=int(both.sum()),
                valid_flip=int((valid[:,0]!=valid[:,1]).sum()),different_ref=int((both&~same).sum()),
                different_motion=int((moving[:,0]!=moving[:,1]).sum()))
    rows=[]
    for j,label in enumerate(['sparse','full']):
        mask=moving[:,j]
        common=mask&ok[:,j].all(1)
        item={'moving':int(mask.sum()),'methods':{},'common':describe(ids,err[:,j],common),
              'fixed':describe(ids,err[:,j],fixed),'fixed_large':describe(ids,err[:,j],fixed&(length[:,0]>2))}
        for n,m in enumerate(MODES):
            keep=mask&ok[:,j,n]
            missing=mask&~ok[:,j,n]
            item['methods'][m]=dict(n=int(keep.sum()),epe=float(err[keep,j,n].mean()) if keep.any() else None,
                                    missed=int(missing.sum()),missed_ids=np.column_stack([ids,pid])[missing].tolist())
        result[label]=item
        for i in sorted(np.unique(ids)):
            t=ids==i
            subset=t&common
            row=dict(idx=i,mode=label,motion=int((mask&t).sum()),common=int(subset.sum()))
            for n,m in enumerate(MODES):
                row[m+'_miss']=int((mask&t&~ok[:,j,n]).sum())
                row[m+'_common_epe']=float(err[subset,j,n].mean()) if subset.any() else None
            rows.append(row)
    result['changes']={}
    for n,m in enumerate(MODES):
        good=same&moving.all(1)&ok[:,:,n].all(1)
        delta=np.linalg.norm(s[:,0,n+1,:2]-s[:,1,n+1,:2],axis=1)
        result['changes'][m]=np.column_stack([ids,pid])[good&(delta>1)].tolist()
    with (OUT/'continuous.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT/'continuous.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return result

if __name__=='__main__':
    if SRC.exists():
        data=gather()
        # 仅压缩保存本次控制实验的全部端点，可在没有原视频的环境中复算。
        np.savez_compressed(OUT/'endpoints.npz',**data)
    else:
        data=dict(np.load(OUT/'endpoints.npz'))
    r=compare(data)
    print(r['n_seq'],r['n_frames'],r['full']['common'])
