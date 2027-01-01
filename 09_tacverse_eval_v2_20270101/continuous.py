"""对所有抽帧参考有运动的测试序列做控制实验。共用锚点像素，只补回中间帧。"""
import json
import sys
from pathlib import Path
import multiprocessing as mp
import tempfile
import time
import os
import hashlib

import numpy as np
import markers as M

OUT=Path(__file__).resolve().parent
STUDY=Path.cwd()
sys.path.insert(1,str(STUDY))
fresh_run='--fresh' in sys.argv
if fresh_run:
    OUT=OUT/'fresh'
    os.chdir(OUT)
rows=json.loads(Path('manifest.json').read_text())['test']
methods=['base','cnn','lowfloat']
dest=OUT/'continuous'
start=time.monotonic()

def anchors(t):
    return sorted(v for v in set(range(t-6,t+1))|set(np.linspace(0,t,13,dtype=int)) if v>=3)

def decode(i,tmp):
    import av
    from prepare import loadmeta,prep,data,compute_diff,cache
    r=rows[i]
    ds,t=r['dataset'],r['frame']
    fps,meta=loadmeta(ds)
    ep=meta[r['episode']]
    key=data.FINGERS[r['side']][r['finger']]
    pref='videos/'+key+'/'
    path=data.ROOT/ds/'videos'/key/('chunk-%03d'%ep[pref+'chunk_index'])/('file-%03d.mp4'%ep[pref+'file_index'])
    a=float(ep[pref+'from_timestamp'])
    diff=np.lib.format.open_memmap(tmp/f'{i}_diff.npy','w+',dtype='uint8',shape=(t+1,320,240,3))
    ref=np.lib.format.open_memmap(tmp/f'{i}_ref.npy','w+',dtype='uint8',shape=(t-2,320,240,3))
    with av.open(str(path)) as c:
        s=c.streams.video[0]
        s.thread_count=1
        c.seek(max(0,int((a-.1)/float(s.time_base))),stream=s,backward=True)
        prev=-1
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            k=round((float(frame.pts*s.time_base)-a)*fps)
            if k<0:
                continue
            assert k==prev+1,(i,k,prev)
            prev=k
            x=frame.to_ndarray(format='rgb24')
            if k==0:
                bg=x
            if k>=3:
                ref[k-3]=prep(x)
            diff[k]=prep(compute_diff(x,bg,.5))
            if k==t:
                break
        assert prev==t
    from assess import refs
    orig,_,seq=refs('test',i)
    assert np.array_equal(prep(bg),orig)
    sel=np.asarray(anchors(t))
    assert np.array_equal(seq,ref[sel-3])
    packed=np.concatenate([diff[sel],diff[sel-3]],axis=3).transpose(0,3,1,2)
    assert np.array_equal(packed[-1],cache[r['slot']])
    assert np.array_equal(packed,np.load(f'anchors/test_{i}.npy')),(i,'输入对不一致')
    return t

def infer_anchors(E,torch,i):
    # 保持原分批推理的批次顺序，避免批次差异污染时序比较。
    ids=list(range(i//4*4,i//4*4+4))
    xs=[E.ready('test',j) for j in ids]
    sizes=list(map(len,xs))
    bg=torch.from_numpy(np.stack([E.getframes('test',j)[0].copy() for j in ids])).permute(0,3,1,2).cuda()
    b=bg[np.repeat(range(4),sizes)].repeat(1,2,1,1).float()/255
    x=torch.from_numpy(np.concatenate(xs)).cuda()
    f=torch.cat([E.features(E.enc,z.float()/255) for z in x.split(32)])
    pred=predict(E,f,b)
    return [np.split(y,np.cumsum(sizes)[:-1])[i%4] for y in pred]

def predict(E,f,b):
    p=E.predict('base',f,b)
    with E.amp():
        q=E.cnn(p).clamp(0,1)
    z=E.to_rgb(E.low(f,b),b,'float')
    return [E.rgb8(v) for v in [p,q,z]]

def infer(E,torch,i,tmp):
    d=np.load(tmp/f'{i}_diff.npy',mmap_mode='r')
    target=[np.lib.format.open_memmap(tmp/f'{i}_{m}.npy','w+',dtype='uint8',shape=d[3:].shape) for m in methods]
    fixed=infer_anchors(E,torch,i)
    sel=np.asarray(anchors(len(d)-1))-3
    with np.load(OUT/'pairs'/f'test_{i}.npz') as orig:
        for m,a in zip(methods,fixed):
            assert hashlib.sha256(a[-1].tobytes()).hexdigest()==str(orig[m+'_sha']),(i,m)
    bg=torch.tensor(E.getframes('test',i)[0],device='cuda').permute(2,0,1)[None].float()/255
    for j in range(3,len(d),32):
        end=min(j+32,len(d))
        x=torch.tensor(np.concatenate([d[j:end],d[j-3:end-3]],3),device='cuda').permute(0,3,1,2).contiguous().float()/255
        for arr,values in zip(target,predict(E,E.features(E.enc,x),bg.repeat(end-j,2,1,1))):
            arr[j-3:end-3]=values
    for arr,orig in zip(target,fixed):
        arr[sel]=orig
    del d
    (tmp/f'{i}_diff.npy').unlink()

def track(i,tmp,m):
    path=tmp/f'{i}_{m}.npy'
    arr=np.load(path,mmap_mode='r')
    ds=[M.detect(x)[0] for x in arr]
    del arr
    path.unlink()
    with np.load(OUT/'pairs'/f'test_{i}.npz') as raw:
        b=raw['ref'][:,:2]
        old=raw['ref'][:,2:5] if m=='ref' else raw[m]
    def end(ids):
        p,v,err,*_=M.track_detections(b,((ds[k],None) for k in ids))
        if m=='ref':
            v &= err<=6
        return np.column_stack([p,v])
    sparse=end(np.asarray(anchors(rows[i]['frame']))-3)
    np.testing.assert_allclose(sparse,old,atol=1e-7,rtol=0)
    full=end(range(len(ds)))
    np.savez(dest/f'{i}_{m}.npz',pos=np.concatenate(ds),sizes=np.array(list(map(len,ds))),
             full=full,sparse=sparse,b=b)
    return int(np.count_nonzero(sparse[:,2]!=full[:,2])),int(np.count_nonzero(
        (sparse[:,2]>0)&(full[:,2]>0)&(np.linalg.norm(sparse[:,:2]-full[:,:2],axis=1)>1)))

def run(tmp,decoders,trackers,ids):
    import torch
    import experiment as E
    E.enc,E.base=E.load()
    E.cnn=E.Refine().cuda().to(memory_format=torch.channels_last).eval()
    E.cnn.load_state_dict(torch.load(STUDY/'cnn_best.pt',weights_only=True)['state'])
    E.low=E.Probe(E.base,'float').cuda().eval()
    E.low.load_state_dict(torch.load(STUDY/'lowfloat_best.pt',weights_only=True)['state'])
    upcoming={}
    running=[]
    def submit(i):
        upcoming[i]=decoders.apply_async(decode,(i,tmp))
    def finish():
        j,jobs=running.pop(0)
        print(round(time.monotonic()-start,1),'完成',j,[job.get() for job in jobs],flush=True)
    for i in ids[:4]:
        submit(i)
    with torch.no_grad():
        for k,i in enumerate(ids):
            t=upcoming.pop(i).get()
            if len(running)>=3:
                finish()
            jobs=[trackers.apply_async(track,(i,tmp,'ref'))]
            infer(E,torch,i,tmp)
            jobs.extend(trackers.apply_async(track,(i,tmp,m)) for m in methods)
            running.append((i,jobs))
            if k+4<len(ids):
                submit(ids[k+4])
            print(round(time.monotonic()-start,1),'推理',k+1,len(ids),i,t,flush=True)
    while running:
        finish()

if __name__=='__main__':
    ids=[]
    if fresh_run:
        ids=sorted(set(map(int,np.load('points.npz')['rows'][:,0])))
        assert len(ids)==54
    for i,r in enumerate([] if fresh_run else rows):
        with np.load(OUT/'pairs'/f'test_{i}.npz') as z:
            if json.loads(str(z['base_stat']))['motion']:
                ids.append(i)
    ids.sort(key=lambda i:(i!=115,rows[i]['frame']))
    # 长短片段交错，限制同时在内存中的视频大小。
    ids=[ids[0]]+sum(([ids[i],ids[-i]] for i in range(1,(len(ids)+1)//2)),[])+([ids[len(ids)//2]] if len(ids)%2==0 else [])
    assert len(ids)==len(set(ids))
    print('运动序列数',len(ids),'帧数',sum(rows[i]['frame']-2 for i in ids),flush=True)
    dest.mkdir(exist_ok=True)
    (dest/'ids.json').write_text(json.dumps(ids))
    ctx=mp.get_context('fork')
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp,ctx.Pool(4) as dec,ctx.Pool(6) as tr:
        run(Path(tmp),dec,tr,ids)
    print('复测完成',flush=True)
