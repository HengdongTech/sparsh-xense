"""仅跟随真实图像纹理，独立检查起始 71 号附近的连续位移和往返漂移。"""
import cv2
import json
from pathlib import Path
import sys
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(1,str(Path.cwd()))
from dense03 import build
from markers import detect

def forward(gray,xy,w):
    pts=[xy.reshape(-1,1,2).astype('float32')]
    steps=[]
    for a,b in zip(gray[:-1],gray[1:]):
        p,ok,_=cv2.calcOpticalFlowPyrLK(a,b,pts[-1],None,winSize=(w,w),maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.001))
        steps.append(ok.ravel().astype(bool))
        pts.append(p)
    return np.array(pts)[:,:,0,:],np.stack(steps)

if __name__=='__main__':
    cv2.setNumThreads(1)
    frames,_=build()
    gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in frames]
    b,_=detect(frames[0])
    full=json.loads((OUT/'dense.json').read_text())
    target=np.array([[full[mode]['point71']['ref_'+c] for c in 'xy'] for mode in ['dense','sparse']])
    np.testing.assert_allclose(b[71],full['start71'])
    endpoint=detect(frames[-1])[0]
    result={}
    traces={}
    for w in [9,13,17,21]:
        pts,valid=forward(gray,b,w)
        back,bvalid=forward(gray[::-1],pts[-1],w)
        end=pts[-1,71]
        rb=float(np.linalg.norm(back[-1,71]-b[71]))
        gaps=np.linalg.norm(end-target,axis=1)
        closest=int(np.argmin(np.linalg.norm(endpoint-end,axis=1)))
        result[w]=dict(xy=end.tolist(),roundtrip=rb,fail=int((~valid[:,71]).sum()),reverse_fail=int((~bvalid[:,71]).sum()),
                    max_jump=float(np.linalg.norm(np.diff(pts[:,71],axis=0),axis=1).max()),to_dense=float(gaps[0]),
                    to_sparse=float(gaps[1]),nearest=endpoint[closest].tolist(),
                    to_nearest=float(np.linalg.norm(endpoint[closest]-end)))
        traces['forward_'+str(w)]=pts[:,71]
        traces['backward_'+str(w)]=back[::-1,71]
        print(w,result[w],flush=True)
    np.savez_compressed(OUT/'lk_tracks.npz',**traces)
    (OUT/'optical.json').write_text(json.dumps(result,indent=2,allow_nan=False))
