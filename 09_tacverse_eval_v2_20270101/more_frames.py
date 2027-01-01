"""扩展检验。原始 fresh 结果保持不变，重放新增样本，复核全部含运动点序列。"""
from pathlib import Path
import sys
import os
import json
import hashlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import fresh

ROOT=Path(__file__).resolve().parent
STUDY=Path.cwd()
OUT=ROOT/'fresh'
os.chdir(OUT)

def prepare():
    import prepare as P
    import assess as A
    import torch
    import experiment as E
    import continuous as C
    assert A.track is C.M.track
    A.thr=.5
    rows=C.rows
    previous=np.load('points.npz')['rows']
    ids=sorted(set(previous[:,0].astype(int)))
    sets=sorted(set(i//4 for i in ids))
    subset=[r for r in rows if r['id']//4 in sets]
    ds=sorted({r['dataset'] for r in subset})
    # 解码副本写入专用目录，只核对已锁定的原始帧。
    fresh.OUT=OUT/'replay'
    (fresh.OUT/'test').mkdir(parents=True,exist_ok=True)
    Path('anchors').mkdir(exist_ok=True)
    Path('pairs').mkdir(exist_ok=True)
    E.enc,E.base=E.load()
    E.cnn=E.Refine().cuda().to(memory_format=torch.channels_last).eval()
    E.cnn.load_state_dict(torch.load(STUDY/'cnn_best.pt',weights_only=True)['state'])
    E.low=E.Probe(E.base,'float').cuda().eval()
    E.low.load_state_dict(torch.load(STUDY/'lowfloat_best.pt',weights_only=True)['state'])
    with torch.no_grad(),ThreadPoolExecutor(6) as pool:
        meta=dict(zip(ds,pool.map(P.loadmeta,ds)))
        def get(r):
            _,x=fresh.decode(P,meta,r)
            i=r['id']
            fname='test/%04d.npy'%i
            assert np.array_equal(np.load(fresh.OUT/fname),np.load(fname))
            np.save(f'anchors/test_{i}.npy',x)
        list(pool.map(get,subset))
        print('锚点解码完毕',len(subset),flush=True)
        for i in ids:
            b,ref=A.reftrack('test',i)
            l=np.linalg.norm(ref[0]-b,axis=1)
            mov=ref[1]&(l>.5)
            prior=previous[previous[:,0]==i]
            np.testing.assert_array_equal(np.flatnonzero(mov),prior[:,1])
            np.testing.assert_allclose(l[mov],prior[:,2])
            data={'ref':np.column_stack([b,ref[0],ref[1],ref[2]])}
            for j,(m,y) in enumerate(zip(C.methods,C.infer_anchors(E,torch,i))):
                q,w,*_=C.M.track(b,y)
                e=np.linalg.norm(q-ref[0],axis=1)
                e[~w]=np.nan
                np.testing.assert_allclose(e[mov],prior[:,3+j],atol=1e-7,rtol=0,equal_nan=True)
                data[m]=np.column_stack([q,w])
                data[m+'_sha']=np.array(hashlib.sha256(y[-1].tobytes()).hexdigest())
            np.savez_compressed(f'pairs/test_{i}.npz',**data)
    print('抽帧运动点误差与缺失已核对',len(previous),flush=True)

if __name__=='__main__':
    prepare()
