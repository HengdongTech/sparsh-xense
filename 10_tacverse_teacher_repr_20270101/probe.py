"""冻结特征，只训练位移读出层。所有输入均来自同一份 6 通道差分缓存。"""
import sys
from pathlib import Path
import json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
V=D.parent/'marker_eval_v2_20270101'
sys.path[:0]=[str(V),str(Path.cwd())]
import head as H
import models as E

start=time.monotonic()
tags=('train','val','holdout')
def log(*a):
    print(round(time.monotonic()-start,1),*a,flush=True)

def read(name):
    return json.loads((D/name).read_text())

def marker_context(x,pts):
    # 由已知起点截取以黑点为中心的 16×16 原始差分，使用边界复制。
    xy=torch.tensor(np.vstack(pts),device='cuda').round().long()
    batch=torch.tensor(np.repeat(np.arange(len(pts)),list(map(len,pts))),device='cuda')
    v=torch.arange(-8,8,device='cuda')
    col=(xy[:,0,None]+v).clamp(0,239)
    row=(xy[:,1,None]+v).clamp(0,319)
    return x.permute(0,2,3,1)[batch[:,None,None],row[:,:,None],col[:,None,:]].flatten(1)

@torch.no_grad()
def extract(enc,mode,tag,rows,points,global_data):
    chunks=[]
    collected={}
    for i in range(0,len(rows),8):
        slots=[r['slot'] for r in rows[i:i+8]]
        pts=points[i:i+8]
        x=torch.from_numpy(E.cache[slots]).cuda().float()/255
        if enc is not None:
            with E.amp():
                out=enc.forward_features(x)
                tok=F.layer_norm(out['x_norm_patchtokens'],(768,))
            reg=out['x_norm_regtokens'][:,0].float()
            collected.setdefault('reg',[]).append(reg)
            collected.setdefault('avg',[]).append(tok.float().mean(1))
            value=H.gather(tok,pts)
        else:
            # 保持与 Teacher 相同的空间查找和坐标，原始图块的六个通道全部保留。
            tok=F.unfold(x,kernel_size=16,stride=16).transpose(1,2)
            left=H.gather(tok[:,:,:768],pts)
            if mode=='coordinates':
                value=left[:,-4:]
            elif mode=='raw_centered':
                value=torch.cat([marker_context(x,pts),left[:,-4:]],1)
            else:
                right=H.gather(tok[:,:,768:],pts)
                value=torch.cat([left[:,:-4],right],1)
                collected.setdefault('avg',[]).append(tok.mean(1))
                collected.setdefault('grid',[]).append(F.avg_pool2d(x,kernel_size=16).flatten(1))
        chunks.append(value)
    for kind,arr in collected.items():
        global_data[tag+'_'+mode+'_'+kind]=torch.cat(arr).cpu().numpy()
    return torch.cat(chunks)

def prepare(y):
    ok=torch.isfinite(y).all(1)
    u=y[ok]
    moving=u.norm(dim=1)>.5
    weight=1.+4*moving.float()
    return ok,u,moving,weight

def loss(pred,y,move):
    e=(pred-y).norm(dim=1)
    m=e[move].mean().item()
    s=e[~move].mean().item()
    return {'criterion':m+.25*s,'moving_epe':m,'still_epe':s}

@torch.no_grad()
def ridge(x,y,w,v,z,m,t,candidates):
    # 分批用双精度形成加权协方差矩阵，截距不参与正则化。
    y=y.double()
    w=w.double()/w.double().sum()
    mx=w@x.double()
    my=w@y
    yy=y-my
    g=torch.zeros((x.size(1),x.size(1)),device='cuda',dtype=torch.double)
    rhs=torch.zeros((x.size(1),2),device='cuda',dtype=torch.double)
    for j in range(0,len(x),8192):
        u=x[j:j+8192].double()-mx
        a=(w[j:j+8192,None]*u).T
        g.addmm_(a,u)
        rhs.addmm_(a,yy[j:j+8192])
    rows=[]
    best=float('inf')
    for lam in candidates:
        mat=g.clone()
        mat.diagonal().add_(lam)
        weights=torch.linalg.solve(mat,rhs)
        intercept=my-mx@weights
        d=loss(v.double()@weights+intercept,z,m)
        rows.append(dict(**d,alpha=lam))
        if d['criterion']<best:
            best=d['criterion']
            pars=(weights,intercept)
            winner=rows[-1]
    return (t.double()@pars[0]+pars[1]).cpu().numpy(),dict(selected=winner,curve=rows)

def mlp(x,y,w,v,z,m,t):
    torch.manual_seed(20270101)
    net=nn.Sequential(nn.Linear(x.size(1),192),nn.GELU(),nn.Linear(192,96),nn.GELU(),nn.Linear(96,2)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=1e-5)
    rows=[]
    best=float('inf')
    for epoch in range(1,25):
        net.train()
        for idx in torch.randperm(len(x),device='cuda').split(2048):
            vloss=F.smooth_l1_loss(net(x[idx]),y[idx],reduction='none',beta=.25).mean(1)
            objective=(w[idx]*vloss).sum()/w[idx].sum()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            d=loss(net(v),z,m)
            rows.append(dict(**d,epoch=epoch))
            if d['criterion']<best:
                best=d['criterion']
                pars={k:a.clone() for k,a in net.state_dict().items()}
                winner=rows[-1]
    net.load_state_dict(pars)
    with torch.no_grad():
        return net(t).cpu().numpy(),dict(selected=winner,curve=rows)

def one(mode,groups,pts,targets,global_data,params):
    enc=None
    if mode=='teacher':
        enc,dec=E.load()
        del dec
    elif mode.startswith('random'):
        torch.manual_seed(20270100+int(mode[-1]))
        enc=E.tr.vit_base(img_size=[320,240],patch_size=16,in_chans=6,num_register_tokens=1,
                          pos_embed_fn='sinusoidal').cuda().eval().requires_grad_(False)
    if enc is not None:
        assert not enc.training and not any(p.requires_grad for p in enc.parameters())
    data={tag:extract(enc,mode,tag,groups[tag],pts[tag],global_data) for tag in tags}
    del enc
    ok,y,_,w=prepare(targets['train'])
    keep,z,m,_=prepare(targets['val'])
    x=data['train'][ok]
    v=data['val'][keep]
    t=data['holdout']
    del data
    # 两种读出方法分别使用相同的训练集特征标准化。留出集标签不参与此阶段。
    std,mean=torch.std_mean(x,dim=0,correction=0)
    std.clamp_(min=1e-6)
    for a in [x,v,t]:
        a.sub_(mean).div_(std)
    log('已提取',mode,x.shape,v.shape,t.shape)
    pred={}
    meta={'dim':x.size(1)}
    pred['linear'],meta['linear']=ridge(x,y,w,v,z,m,t,params['regularization'])
    log(mode,'线性验证',meta['linear']['selected'])
    pred['mlp'],meta['mlp']=mlp(x,y,w,v,z,m,t)
    log(mode,'非线性验证',meta['mlp']['selected'])
    for k in pred:
        assert np.isfinite(pred[k]).all()
    return pred,meta

def main():
    params=read('protocol.json')
    groups={k:E.manifest[k] for k in ('train','val')}
    groups['holdout']=read('holdout.json')
    assert params['manifest_sha256']==E.tr.sha256(Path('manifest.json'))
    raw=dict(np.load(D/'targets.npz'))
    pts={k:np.split(raw[k+'_xy'],np.cumsum(raw[k+'_n'])[:-1]) for k in tags}
    targets={k:torch.as_tensor(raw[k+'_delta'],dtype=torch.float32,device='cuda') for k in ('train','val')}
    global_data={}
    preds={}
    meta={}
    for mode in params['methods']:
        if mode=='zero':
            continue
        p,d=one(mode,groups,pts,targets,global_data,params)
        meta[mode]=d
        preds.update({k+'_'+mode:v for k,v in p.items()})
        (D/'validation.json').write_text(json.dumps(meta,allow_nan=False))
        np.savez(D/'predictions.npz',**preds)
        torch.cuda.empty_cache()
    for k in tags:
        vectors=np.split(raw[k+'_delta'],np.cumsum(raw[k+'_n'])[:-1])
        lengths=[np.linalg.norm(a[np.isfinite(a).all(1)],axis=1) for a in vectors]
        assert all(len(a) for a in lengths)
        global_data[k+'_y']=np.array([(a>.5).mean() for a in lengths])
    np.savez(D/'features_global.npz',**global_data)
    log('局部训练与全局特征提取完成')

if __name__=='__main__':
    main()
