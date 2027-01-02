"""在已锁定的 TacVerse 10% 帧对上从零训练原版 window32。只输入局部像素，不加载全局特征。"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:False')
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
import fcntl
import time
import math
import random
import hashlib

import numpy as np
import torch
import centered as c
from prepare_windows import check,read,write,sha,ROOT

SEED=20270102
SOURCE="5fbb1134043731b71824623823b2ab160f57a33871516214dbc315176a0893b3"


class Windows:
    """按点索引即时裁剪，避免将 455 万个相互重叠的窗口全部放入显存。"""
    def __init__(self,source,meta):
        from compression import zstd
        check(sha(source/'pixels.json')==meta['pixels'] and sha(ROOT/'targets.npz')==meta['targets'],'输入变动')
        with np.load(ROOT/'targets.npz') as z:
            self.slots=z['slots']
            self.n=z['n']
            values=z['values']
        check(hashlib.sha256(self.slots).hexdigest()==meta['slots'],'训练顺序错误')
        self.ids=torch.from_numpy(np.repeat(np.arange(len(self.n)),self.n)).cuda()
        self.xy=torch.from_numpy(values[:,:2].copy()).cuda().round().long()
        self.y=torch.from_numpy(values[:,2:].astype(np.float32)).cuda()
        self.axis=torch.arange(-16,16,device='cuda')
        self.frames=torch.empty((len(self.slots),6,320,240),device='cuda',dtype=torch.uint8)
        cursor=0
        for row in read(source/'pixels.json'):
            count=row['size']
            block=(source/'pixels'/f'{cursor:05}.zst').read_bytes()
            check(row['start']==cursor and hashlib.sha256(block).hexdigest()==row['sha256'],'缓存摘要错误')
            raw=bytearray(zstd.decompress(block))
            self.frames[cursor:cursor+count].copy_(torch.frombuffer(raw,dtype=torch.uint8).reshape(count,6,320,240))
            cursor+=count
            if cursor%10240==0:
                print(time.ctime(),'已读取帧对',cursor,flush=True)
        check(cursor==len(self.slots),'帧对不完整')
        self.frames=self.frames.permute(0,2,3,1)

    def crop(self,idx):
        center=self.xy.index_select(0,idx)
        frames=self.ids.index_select(0,idx)
        cols=(center[:,0,None]+self.axis).clamp(0,239)
        rows=(center[:,1,None]+self.axis).clamp(0,319)
        return self.frames[frames[:,None,None],rows[:,:,None],cols[:,None,:]]

    def verify(self,folder):
        # 仅用两次训练共有的帧对比原 32×32 缓存，检验起点取整和边界处理。
        with np.load(folder/'train.npz') as z:
            old=z['slots']
            ids=z['ids']
            y=z['y']
        _,new_ix,old_ix=np.intersect1d(self.slots,old,return_indices=True)
        check(len(new_ix)>0,'没有共有帧对')
        a=np.r_[0,self.n.cumsum()]
        b=np.searchsorted(ids,np.arange(len(old)+1))
        order=np.argsort(old_ix)
        src=np.concatenate([np.arange(a[j],a[j+1]) for j in new_ix[order]])
        dst=np.concatenate([np.arange(b[j],b[j+1]) for j in old_ix[order]])
        old_windows=np.load(folder/'train_windows.npy',mmap_mode='r')
        np.testing.assert_array_equal(self.y[torch.from_numpy(src).cuda()].cpu().numpy(),y[dst].astype(np.float32))
        for j in range(0,len(src),1024):
            x=self.crop(torch.from_numpy(src[j:j+1024]).cuda()).cpu().numpy()
            check(np.array_equal(x,old_windows[dst[j:j+1024]]),'逐像素窗口对照失败')
        result=dict(common_pairs=len(new_ix),common_points=len(src),identical=True)
        print('裁剪与标签复核通过',result,flush=True)
        return result


def fit(data,folder,meta,out,seed):
    # 沿用原 centered.fit 的随机数、抽点、增强、优化器、损失和选轮逻辑。
    start=time.monotonic()
    device=torch.device('cuda')
    y=data.y
    v,z=c._dataset(np.load(folder/'val_windows.npy',mmap_mode='c'),np.load(folder/'val.npz')['y'],device)
    moving=y.norm(dim=1)>.5
    motion=moving.nonzero().flatten()
    still=(~moving).nonzero().flatten()
    n_still=min(len(still),2*len(motion))
    check(len(motion)==meta['counts']['0.5']==238638 and n_still==477276,'运动点划分不同')
    rng=torch.Generator(device=device).manual_seed(seed)
    views_rng=random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=c._net(device)
    initial=model.stem[0][0].weight.detach().clone()
    opt=torch.optim.AdamW(model.parameters(),lr=c.PEAK_LR,weight_decay=.01,fused=True)
    steps=math.ceil((len(motion)+n_still)/c.BATCH)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=c.PEAK_LR,epochs=c.EPOCHS,
              steps_per_epoch=steps,pct_start=.08,div_factor=10.,final_div_factor=10.,cycle_momentum=False)
    history=dict(seed=seed,batch=c.BATCH,epochs=c.EPOCHS,peak_lr=c.PEAK_LR,steps_per_epoch=steps,
                 motion_per_epoch=len(motion),still_per_epoch=n_still,sigma_px=c.SIGMA,
                 selection='large + 0.35*motion + 0.15*still + 3*false_motion',
                 curve=[],inference_candidates=[],random_init=True,teacher=False,fusion=False,
                 params=sum(t.numel() for t in model.parameters()),source=sha(ROOT/'centered.py'),
                 init_conv=hashlib.sha256(initial.cpu().contiguous().numpy()).hexdigest())
    best=math.inf
    print('开始训练',time.ctime(),history,flush=True)
    for epoch in range(1,c.EPOCHS+1):
        model.train()
        chosen=torch.randperm(len(still),generator=rng,device=device)[:n_still]
        ids=torch.cat([motion,still[chosen]])
        ids=ids[torch.randperm(len(ids),generator=rng,device=device)]
        losses=[]
        for step,idx in enumerate(ids.split(c.BATCH),1):
            opt.zero_grad(set_to_none=True)
            loss=c._loss(model,data.crop(idx),y.index_select(0,idx),views_rng.randrange(8))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            losses.append(loss.detach()*len(idx))
            if step==1 and epoch==1:
                check(not torch.equal(initial,model.stem[0][0].weight),'卷积未更新')
        check(step==steps,'训练步数不对')
        model.eval()
        val=c._metrics(c._infer(model,v,1),z)
        loss=torch.stack(losses).sum().item()/len(ids)
        check(math.isfinite(loss),'损失非有限')
        history['curve'].append(dict(epoch=epoch,train_loss=loss,**val))
        if val['criterion']<best:
            best=val['criterion']
            history['epoch']=epoch
            c.save(model,out/'selected_single.pt')
        write(out/'progress.json',dict(epoch=epoch,step=step*epoch,seconds=time.monotonic()-start,
                                       best=history['epoch'],**val))
        write(out/'history.json',history)
        print(time.ctime(),epoch,'轮',loss,'验证大位移',val['large'],'当前最优轮',history['epoch'],flush=True)
    model=c.load(out/'selected_single.pt')
    for count in (1,4,8):
        val=c._metrics(c._infer(model,v,count),z)
        history['inference_candidates'].append(dict(views=count,**val))
    pick=min(history['inference_candidates'],key=lambda r:r['criterion'])
    model.views=pick['views']
    history.update(views=model.views,criterion=pick['criterion'],val=pick,
                   elapsed_seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    c.save(model,out/'model.pt')
    again=c.load(out/'model.pt')
    torch.testing.assert_close(c._infer(again,v,again.views),c._infer(model,v,model.views),atol=0,rtol=0)
    history.update(sha256=sha(out/'model.pt'),reload_exact=True)
    write(out/'fit.json',history)
    print('训练完成，验证集锁定',history['epoch'],history['views'],pick,time.ctime(),flush=True)


if __name__=='__main__':
    lock=(ROOT/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    project=Path(sys.argv[1]).resolve()
    seed=int(sys.argv[2]) if len(sys.argv)>2 else SEED
    out=ROOT/('run' if seed==SEED else f'run_{seed}')
    out.mkdir(exist_ok=True)
    check(not (out/'fit.json').exists() and sha(ROOT/'centered.py')==SOURCE,'已完成或原版模型实现变化')
    meta=read(ROOT/'data.json')
    folder=project/'deformation_20270102/data'
    data=Windows(project/'tenpct-fusion-20270102',meta)
    write(out/'crop_check.json',data.verify(folder))
    fit(data,folder,meta,out,seed)
