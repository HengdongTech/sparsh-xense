"""在原始 marker_study 工作目录启动。只写入脚本所在的独立目录。"""
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(OUT),str(Path.cwd())]
import markers as M
import assess as A
from metrics import summary
assert A.track is M.track and Path(M.__file__).resolve().parent == OUT
assert Path(A.__file__).resolve().parent==Path.cwd()
MODES=['base','clip','float','rgb','cond','lowclip','lowfloat','cnn']
A.thr=.5
start=time.monotonic()

def sha(path):
    with Path(path).open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()

def write(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))

def log(*msg):
    print(round(time.monotonic()-start,1),*msg,flush=True)

def evaluate_one(tag,i,filename,left,right):
    arrays=np.load(filename,mmap_mode='r')
    bg,frame,seq=A.refs(tag,i)
    assert np.array_equal(seq[-1],frame) and len(seq)==right-left
    baseline=A.reftrack(tag,i)
    ref=baseline[1]
    data={'ref':np.column_stack((baseline[0],ref[0],ref[1],ref[2]))}
    for k,mode in enumerate(MODES):
        pred=arrays[k,left:right]
        row,points=A.record(tag,i,mode,pred,baseline)
        data[mode]=points[:,5:]
        data[mode+'_stat']=np.array(json.dumps(row,allow_nan=False))
        data[mode+'_sha']=np.array(hashlib.sha256(pred[-1].tobytes()).hexdigest())
        if tag=='diag' or (tag=='test' and i==115):
            np.save(OUT/'examples'/f'{tag}_{i}_{mode}.npy',pred)
    np.savez_compressed(OUT/'pairs'/f'{tag}_{i}.npz',**data)

def calibrate():
    noise=[]
    for i,r in enumerate(A.meta['val']):
        if r['frame']!=3:
            continue
        bg,_,seq=A.refs('val',i)
        b=M.detect(bg)[0]
        p,ok,*_=M.track(b,seq)
        z=np.linalg.norm(p-b,axis=1)[ok]
        if len(z) and np.median(z)<.25:
            noise.append(z)
    p95=float(np.percentile(np.concatenate(noise),95))
    assert max(.5,p95)==A.thr
    return {'n':len(noise),'points':sum(map(len,noise)),'p95':p95,'threshold':A.thr}

def aggregate(tag):
    stats={k:[] for k in MODES}
    for i in range(len(A.meta[tag])):
        with np.load(OUT/'pairs'/f'{tag}_{i}.npz') as z:
            for k in MODES:
                stats[k].append(json.loads(str(z[k+'_stat'])))
    result={}
    for group in ['all','xtac','taccap']:
        ids=[i for i,r in enumerate(A.meta[tag]) if group=='all' or r['dataset'].startswith(group)]
        if ids:
            result[group]={k:summary([stats[k][i] for i in ids]) for k in MODES}
    write(f'{tag}_scores.json',result)
    if tag=='val':
        scores=result['all']
        eligible=[k for k,d in scores.items() if d['epe'] is not None and
                  all(d[key]<=scores['base'][key] for key in ('miss_move','extra'))]
        write('selection.json',dict(eligible=eligible,winner=min(eligible,key=lambda k:scores[k]['epe'])))
    for k,v in result['all'].items():
        log(tag,k,v['matched'],v['moving'],v['epe'],v['extra'],v['psnr'])

def render(pool,tmp):
    import experiment as E
    import torch
    E.enc,E.base=E.load()
    E.nets={k:E.loadprobe(k) for k in ('clip','float','rgb','cond')}
    for k in ['lowclip','lowfloat']:
        net=E.Probe(E.base,k[3:])
        net.load_state_dict(torch.load(k+'_best.pt',map_location='cpu',weights_only=True)['state'])
        E.nets[k]=net.cuda().eval().requires_grad_(False)
    snap=torch.load('cnn_best.pt',map_location='cpu',weights_only=True)
    E.winner=snap['source']
    assert E.winner=='base'
    E.cnn=E.Refine().cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    E.cnn.load_state_dict(snap['state'])
    def finish(item):
        path,jobs=item
        for j in jobs:
            j.get()
        path.unlink()
    with torch.no_grad():
        for tag,n in [('val',448),('test',192),('diag',8)]:
            assert len(E.manifest[tag])==n
            pending=[]
            allbg=torch.from_numpy(np.stack([E.getframes(tag,i)[0].copy() for i in range(n)])).permute(0,3,1,2).cuda()
            for i in range(0,n,4):
                ids=list(range(i,i+4))
                xs=[E.ready(tag,j) for j in ids]
                sizes=list(map(len,xs))
                b=allbg[np.repeat(ids,sizes)].repeat(1,2,1,1).float()/255
                x=torch.from_numpy(np.concatenate(xs)).cuda()
                f=torch.cat([E.features(E.enc,z.float()/255) for z in x.split(32)])
                path=Path(tmp)/f'{tag}_{i}.npy'
                arr=np.lib.format.open_memmap(path,mode='w+',dtype='uint8',shape=(len(MODES),len(x),320,240,3))
                for k,m in enumerate(MODES):
                    pred=E.to_rgb(E.nets[m](f,b),b,m[3:]) if m.startswith('low') else E.predict(m,f,b)
                    arr[k]=E.rgb8(pred)
                del arr
                ends=np.cumsum([0]+sizes)
                jobs=[pool.apply_async(evaluate_one,(tag,j,path,ends[h],ends[h+1])) for h,j in enumerate(ids)]
                pending.append((path,jobs))
                if len(pending)>=4:
                    finish(pending.pop(0))
                if i%40==0:
                    log(tag,'已推理',i+4,'/',n)
            for item in pending:
                finish(item)
            aggregate(tag)

if __name__=='__main__':
    paths=[Path('manifest.json'),Path('assess.py'),Path('models.py'),Path('experiment.py'),
           OUT/'markers.py',OUT/'metrics.py',OUT/'rerun.py'] + [Path(k+'_best.pt') for k in MODES if k!='base']
    for sub in ['pairs','examples']:
        (OUT/sub).mkdir(exist_ok=True)
    hashes={f.name:sha(f) for f in paths}
    write('run_config.json',dict(sha256=hashes,methods=MODES,noise=calibrate(),gate=[11,9],
          policy='严格小于门限。验证集运动点漏检率和未配对候选比例均不高于原探针，再取各自匹配运动点 EPE 最小者'))
    log('开始复测')
    # 在加载 CUDA 前启动 CPU 进程。每批只在内存文件系统短暂存放图像。
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp,mp.get_context('fork').Pool(6) as pool:
        render(pool,tmp)
    assert hashes=={f.name:sha(f) for f in paths}
    log('全部完成')
