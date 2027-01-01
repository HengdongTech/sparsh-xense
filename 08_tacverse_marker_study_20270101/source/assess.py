"""位移与 RGB 指标。参考和预测独立跟踪，未匹配的点单独记账。"""
import json,sys,time
from pathlib import Path
import numpy as np
from markers import *
def samples(tag,i):
    return np.load(Path(tag)/('%04d.npy'%i),mmap_mode='r')
def refs(tag,i):
    a=samples(tag,i)
    t=meta[tag][i]['frame']
    inds=sorted(set([t,t-3]+list(range(max(0,t-6),t+1))+np.linspace(0,t,13,dtype=int).tolist()))
    assert len(a)==len(inds)+3
    return a[0],a[1],a[3:][np.array(inds)>=3]
def calibrate():
    # 用起始三帧的低运动样本估计静止噪声，以半像素为阈值下限。
    errors=[]
    for i,r in enumerate(meta['val']):
        if r['frame']!=3:continue
        bg,_,seq=refs('val',i)
        b,_=detect(bg)
        p,ok,*_=track(b,seq)
        z=np.linalg.norm(p-b,axis=1)[ok]
        if len(z) and np.median(z)<.25:errors.append(z)
    z=np.concatenate(errors)
    report=dict(n=len(errors),points=len(z),p95=float(np.percentile(z,95)),threshold=max(.5,float(np.percentile(z,95))))
    Path('noise.json').write_text(json.dumps(report))
    print(report,flush=True)
def reftrack(tag,i):
    bg,ref,seq=refs(tag,i)
    b,c=detect(bg)
    p,v,err,d,contrast,j=track(b,seq)
    # 剔除偏离邻域明显且无法可靠解释的参考点，报告参考覆盖率。
    v &= (err<=6)
    return b,(p,v,err,d,contrast,j)
def jumps(im):
    a=im.astype(np.int16)
    diffs=[np.abs(np.diff(a,axis=i)).swapaxes(i,0) for i in [0,1]]
    vals=[]
    for border in [True,False]:
        xs=[d[((np.arange(len(d))+1)%16==0)==border] for d in diffs]
        vals.append(float(sum(x.sum() for x in xs)/sum(x.size for x in xs)))
    return vals[0]/max(1e-8,vals[1])
def record(tag,i,kind,seq,baseline):
    bg,ref,_=refs(tag,i)
    b,rt=baseline
    p,v=rt[:2]
    pred=seq[-1]
    ot=track(b,seq) if kind!='zero' else (b,np.ones(len(b),bool),None,b,detect(bg)[1],np.arange(len(b)))
    q,w=ot[:2]
    row=score(b,rt,ot,thr)
    e=np.linalg.norm(q-p,axis=1)
    length=np.linalg.norm(p-b,axis=1)
    moving=v&(length>thr)
    # 在相同参考运动点周围划分半径 5 像素的窗口。
    mask=np.zeros(ref.shape[:2],np.uint8)
    for x,y in np.rint(p[moving]).astype(int):
        cv2.circle(mask,(x,y),5,1,-1)
    error=np.abs(ref.astype(np.float32)-pred)
    local=error[mask>0]
    row.update(id=i,mae=float(error.mean()),mse=float(np.mean(error**2)),
               roi_n=local.size,roi_sum=float(local.sum()),roi_sse=float(np.sum(local**2,dtype=np.float64)),
               seam=jumps(pred),seam_ref=jumps(ref),seam_gap=abs(jumps(pred)-jumps(ref)),
               extra_positions=ot[3][~np.isin(np.arange(len(ot[3])),ot[5])].round(2).tolist())
    for group,cond in [('small',length<=2),('large',length>2)]:
        row[group]=[int((moving&cond).sum()),int((moving&cond&w).sum()),float(e[moving&cond&w].sum())]
    points=np.column_stack([b,p,v,q,w])
    return row,points
def summary(rows):
    res=summarize(rows)
    for key in ['mae','seam','seam_gap','seam_ref']:res[key]=float(np.mean([r[key] for r in rows]))
    total=lambda k:sum(r[k] for r in rows)
    res['psnr']=float(-10*np.log10(total('mse')/len(rows)/255**2))
    res['roi_mae']=total('roi_sum')/max(1,total('roi_n'))
    res['roi_psnr']=float(-10*np.log10(max(1,total('roi_sse'))/max(1,total('roi_n'))/255**2))
    for group in ['small','large']:
        n,m,s=np.sum([r[group] for r in rows],0)
        res[group]=[int(n),int(m),float(s/max(1,m))]
    return res
def run_one(arg):
    tag,i,kinds=arg
    ref=reftrack(tag,i)
    results={}
    for kind in kinds:
        if kind=='zero':seq=[samples(tag,i)[0]]
        else:seq=np.load(f'pred/{tag}_{i}_{kind}.npy',mmap_mode='r')
        row,points=record(tag,i,kind,seq,ref)
        if tag=='diag':
            np.save(f'points/{tag}_{kind}_{i}.npy',points)
        results[kind]=(row,points.astype('float32'))
    return results
def evaluate(tag,kinds):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    Path('points').mkdir(exist_ok=True)
    args=[(tag,i,kinds) for i in range(len(meta[tag]))]
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('fork')) as pool:
        output=list(pool.map(run_one,args,chunksize=3))
    for kind in kinds:
        rows=[r[kind][0] for r in output]
        vecs=[r[kind][1] for r in output]
        np.savez_compressed(f'points/{tag}_{kind}.npz',*vecs)
        Path(f'points/{tag}_{kind}.json').write_text(json.dumps(rows))
        sums={'all':summary(rows)}
        for name in ['xtac','taccap']:
            part=[r for r,s in zip(rows,meta[tag]) if s['dataset'].startswith(name)]
            if part:sums[name]=summary(part)
        if tag=='diag':
            sums['individual']=[summary([r]) for r in rows]
        Path(f'{tag}_{kind}_scores.json').write_text(json.dumps(sums))
        print(tag,kind,{k:round(v,4) if isinstance(v,float) else v for k,v in sums['all'].items() if k in ['epe','p95','miss_move','extra','zero','psnr','matched','moving','seam','roi_mae']},flush=True)
meta=json.loads(Path('manifest.json').read_text()) if Path('manifest.json').exists() else {}
if __name__=='__main__':
    if not Path('noise.json').exists():calibrate()
    thr=json.loads(Path('noise.json').read_text())['threshold']
    for tag in sys.argv[1].split(','):evaluate(tag,sys.argv[2:])
