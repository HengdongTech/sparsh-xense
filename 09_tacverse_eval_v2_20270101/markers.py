"""独立编号跟踪。对称地在真实帧和预测帧中检测标记，匹配阶段不读取另一条轨迹。"""
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
cv2.setNumThreads(1)
def detect(im):
    g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    contrast=cv2.subtract(cv2.GaussianBlur(g,(13,13),3),g)
    n,labels,stats,_=cv2.connectedComponentsWithStats((contrast>=28).astype(np.uint8))
    yy,xx=np.nonzero(labels)
    L=labels[yy,xx]
    w=contrast[yy,xx].astype(float)
    total=np.bincount(L,w,minlength=n)
    centers=np.stack([np.bincount(L,z*w,minlength=n)/np.maximum(total,1) for z in [xx,yy]],1)
    x,y,a,b,s=stats.T
    ok=(s>=5)&(s<=85)&(a<=15)&(b<=15)&(x>0)&(y>0)&(x+a<240)&(y+b<320)
    ok[0]=False
    return centers[ok],total[ok]/s[ok]
def assign(pred,d,gate):
    if not len(d):return np.full(len(pred),-1)
    cost=cdist(pred,d)
    # 每个编号均可支付门限代价放弃匹配，严格排除门限外及边界点。
    matrix=np.full((len(pred),len(d)+len(pred)),float(gate),dtype=np.float64)
    matrix[:,:len(d)]=np.where(cost < gate, cost, np.inf)
    rows,cols=linear_sum_assignment(matrix)
    return np.where(cols<len(d),cols,-1)
def neighbors(b):
    dist=cdist(b,b)
    return np.argsort(dist,axis=1)[:,1:7]
def track(b,seq):
    return track_detections(b, (detect(im) for im in seq))

def track_detections(b, detections):
    b=np.asarray(b,dtype=float)
    near=neighbors(b)
    j=np.full(len(b),-1)
    d,c=np.empty((0,2)),np.empty(0)
    last=b.copy()
    for d,c in detections:
        if not len(d):
            last=b.copy()
            j=np.full(len(b),-1)
            continue
        # 邻域中位数预测局部形变，用于校正大跳变与丢点后的重捕获。
        j=assign(last,d,11)
        delta=np.where((j>=0)[:,None],d[j]-b,last-b)
        smooth=np.median(delta[near],axis=1) if len(b)>1 else delta
        j=assign(b+.8*smooth+.2*delta,d,9.)
        last=np.where((j>=0)[:,None],d[j],b+smooth)
    ok=j>=0
    err=np.linalg.norm(last-b-np.median((last-b)[near],axis=1),axis=1) if len(b)>1 else np.zeros(len(b))
    return last,ok,err,d,c,j
def score(b,ref,out,thr):
    p,v,_,_,_,_=ref
    q,w,_,d,contrast,j=out
    u=p-b; z=q-b
    l=np.linalg.norm(u,axis=1);l2=np.linalg.norm(z,axis=1)
    good=v&w
    moving=v&(l>thr);still=v&~moving
    e=np.linalg.norm(z-u,axis=1)
    angle=np.degrees(np.arccos(np.clip((u*z).sum(1)/np.maximum(l*l2,1e-9),-1,1)))
    keep=good&moving
    validangle=keep&(l2>thr)
    res=dict(visible=int(v.sum()),total=len(b),miss=int((v&~w).sum()),motion=int(moving.sum()),matched=int(keep.sum()),
             extra=len(d)-int(w.sum()),n_det=len(d),static=int((still&w).sum()),false_motion=int(((l2>thr)&still&w).sum()),
             move_errors=e[keep].tolist(),zero_errors=l[moving].tolist(),static_displ=l2[still&w].tolist(),angles=angle[validangle].tolist(),
             strength=contrast.mean().item() if len(d) else None)
    return res
def summarize(rows):
    total=lambda k:sum(r[k] for r in rows)
    array=lambda k:np.array([v for r in rows for v in r[k]])
    e=array('move_errors')
    pct=lambda x,y:100*x/y if y else None
    avg=lambda a:float(np.mean(a)) if len(a) else None
    return dict(n=len(rows),total=total('total'),valid=total('visible'),moving=total('motion'),matched=total('matched'),
       epe=avg(e),p50=float(np.median(e)) if len(e) else None,p95=float(np.percentile(e,95)) if len(e) else None,
       miss=pct(total('miss'),total('visible')),miss_move=pct(total('motion')-total('matched'),total('motion')),
       extra=pct(total('extra'),total('n_det')),static=avg(array('static_displ')),false_motion=pct(total('false_motion'),total('static')),
       angle=avg(array('angles')),n_angle=len(array('angles')),zero=avg(array('zero_errors')),strength=avg([r['strength'] for r in rows if r['strength'] is not None]))
