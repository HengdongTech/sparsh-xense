"""从原始测试划分抽出未参与前两批评估的新采集序列，并制作位移读出参考。"""
import sys
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
import random
import hashlib

import numpy as np

D=Path(__file__).resolve().parent
V=D.parent/'marker_eval_v2_20270101'
sys.path[:0]=[str(V),str(Path.cwd())]
import fresh
import prepare as P
import head
import markers as M
import models as E
assert M.track is head.M.track
assert Path(M.__file__).resolve()==V/'markers.py'

def save(name,value):
    p=D/name
    if p.exists():
        assert json.loads(p.read_text())==value
    else:
        p.write_text(json.dumps(value,ensure_ascii=False,indent=2))

def key(r):
    return r['dataset'],r['episode']

def select():
    old={**E.manifest,'fresh':json.loads((V/'fresh/manifest.json').read_text())['test']}
    excluded={key(r) for group in old.values() for r in group}
    valid=set(P.split['splits']['test'])
    groups={}
    for line in (P.run/'pair_index.jsonl').open():
        r=json.loads(line)
        if r['slot'] not in valid or key(r) in excluded or r['frame']<7:
            continue
        groups.setdefault(r['dataset'].split('/')[0],{}).setdefault(key(r),[]).append(r)
    rng=random.Random(20270103)
    rows=[]
    for family,pool in sorted(groups.items()):
        for k in rng.sample(sorted(pool),192):
            r=rng.choice(sorted(pool[k],key=lambda r:r['slot']))
            assert r['episode'] in P.split['tasks'][r['dataset']]['episodes']['test']
            rows.append(dict(r,id=len(rows),tag='holdout'))
    assert len(set(map(key,rows)))==len(rows)==384 and not set(map(key,rows))&excluded
    old['holdout']=rows
    indices={k:set(map(key,v)) for k,v in old.items()}
    overlaps={a+'-'+b:len(indices[a]&indices[b]) for a in indices for b in indices if a<b}
    assert not any(overlaps.values())
    save('split_check.json',dict(overlap=overlaps,eligible={k:len(v) for k,v in groups.items()},
         holdout_tasks=len(set(r['dataset'] for r in rows)),samples={k:len(v) for k,v in old.items()},
         split_sha256=E.tr.sha256(P.run/'split_manifest.json')))
    save('holdout.json',rows)
    return rows

def one(tag,i,r):
    if tag!='holdout':
        return head.reference(tag,i)
    a=np.load(D/'raw'/'test'/('%04d.npy'%i),mmap_mode='r')
    b,_=M.detect(a[0])
    t=r['frame']
    times=sorted(set([t,t-3]+list(range(max(0,t-6),t+1))+np.linspace(0,t,13,dtype=int).tolist()))
    assert len(a)==len(times)+3
    p,ok,res,*_=M.track(b,a[3:][np.array(times)>=3])
    u=p-b
    u[~ok|(res>6)]=np.nan
    return b,u

def main():
    spec=dict(seed=20270103,groups='原训练与验证组，另从原测试划分抽取每个数据族192条未用序列，每条一对帧',
              methods=['teacher','random_1','random_2','random_3','coordinates','raw_patches','raw_centered','zero'],
              primary='冻结特征标准化线性岭回归预测二维位移，对全部有效运动点逐点平均EPE，按采集序列重抽5000次',
              weights='运动点权重5，其余1，正则系数仅按验证运动EPE加0.25倍静止EPE选择',
              secondary='用同宽度的非线性位移头对照，并用全局特征分类运动点占比是否至少5%',
              motion_threshold=.5,large_threshold=2,regularization=[.0001,.001,.01,.1,1,10,100],
              teacher='第150轮，冻结，6通道差分图，输入间隔3帧',
              markers_sha256=E.tr.sha256(V/'markers.py'),manifest_sha256=E.tr.sha256(Path('manifest.json')))
    save('protocol.json',spec)
    rows=select()
    print('已锁定',len(rows),'条新测试序列',flush=True)
    fresh.OUT=D/'raw'
    (fresh.OUT/'test').mkdir(parents=True,exist_ok=True)
    datasets=sorted(set(r['dataset'] for r in rows))
    with ThreadPoolExecutor(6) as pool:
        meta=dict(zip(datasets,pool.map(P.loadmeta,datasets)))
        def decode(r):
            fresh.decode(P,meta,r)
        for i,_ in enumerate(pool.map(decode,rows),start=1):
            if i%96==0:print('已核对原始输入',i,flush=True)
        outputs={}
        for tag,records in [('train',E.manifest['train']),('val',E.manifest['val']),('holdout',rows)]:
            arr=list(pool.map(lambda t:one(tag,*t),enumerate(records)))
            xy,delta=zip(*arr)
            outputs[tag+'_xy']=np.vstack(xy)
            outputs[tag+'_n']=np.array(list(map(len,xy)))
            outputs[tag+'_delta']=v=np.vstack(delta)
            print(tag,len(v),np.isfinite(v[:,0]).sum(),(np.linalg.norm(v,axis=1)>.5).sum(),flush=True)
    np.savez(D/'targets.npz',**outputs)
    print('参考完成',flush=True)

if __name__=='__main__':
    main()
