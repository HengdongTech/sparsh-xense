"""冻结骨干的两个独立读出任务。训练集拟合，验证集选超参数与阈值，测试集只计分。"""
from pathlib import Path
import json,time,hashlib
import numpy as np
import torch
from torch import nn
from scipy.stats import rankdata

D=Path(__file__).resolve().parent
LAM=[.0001,.001,.01,.1,1.,10.,100.]
SEED=20270104
NAMES=['teacher','initial','teacher3','random','teacher_reg','initial_reg','grid','energy']
start=time.monotonic()
def log(*s):
    print(round(time.monotonic()-start,1),*s,flush=True)

def auc(y,s):
    r=rankdata(s)
    p=int(y.sum())
    return float((r[y].sum()-p*(p+1)/2)/(p*(len(y)-p)))

def choose(y,s):
    ix=np.argsort(s,kind='stable')
    v=s[ix]
    cuts=np.r_[0,1+np.flatnonzero(np.diff(v)>0),len(v)]
    pos=np.r_[0,np.cumsum(y[ix])][cuts]
    tn=cuts-pos
    tp=y.sum()-pos
    recall=tp/y.sum()
    spec=tn/(~y).sum()
    # 优先平衡准确率，同分取灵敏度与特异度更接近者。
    k=np.lexsort((-np.minimum(recall,spec),-(recall+spec)))[0]
    j=cuts[k]
    t=v[0] if j==0 else (np.nextafter(v[-1],np.inf) if j==len(v) else (float(v[j-1])+float(v[j]))/2)
    return float(t)

def metric(task,y,p):
    if task=='slip':return -auc(y.astype(bool),p)
    return float(np.linalg.norm(y-p,axis=1).mean())

def ridge(task,x,y,v,z,t):
    # 权重和为 1，截距无惩罚。滑移分类两类在训练时权重相同。
    w=torch.ones(len(y),device='cuda',dtype=torch.double)
    if task=='slip':
        w[y[:,0]==1]=((len(y)-y.sum())/y.sum()).double()
    w=w/w.sum()
    x=x.double(); y=y.double()
    x0=w@x; y0=w@y
    x=x-x0
    g=(x.T*w)@x
    b=(x.T*w)@(y-y0)
    choices=[]
    for a in LAM:
        h=g.clone()
        h.diagonal().add_(a)
        coef=torch.linalg.solve(h,b)
        offset=y0-x0@coef
        val=(v.double()@coef+offset).cpu().numpy().squeeze()
        m=metric(task,z,val)
        choices.append([a,m])
        if len(choices)==1 or m<best:
            best=m
            params=(coef,offset)
            selected={'lambda':a,'criterion':m}
            ref=val
    p=(t.double()@params[0]+params[1]).cpu().numpy().squeeze()
    return ref,p,dict(**selected,curve=choices),[k.cpu() for k in params]

def mlp(task,x,y,v,z,t):
    torch.manual_seed(SEED)
    model=nn.Sequential(nn.Linear(x.size(1),128),nn.GELU(),nn.Dropout(.1),
                        nn.Linear(128,64),nn.GELU(),nn.Linear(64,y.size(1))).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=18,eta_min=1e-5)
    criterion=nn.BCEWithLogitsLoss(pos_weight=(len(y)-y.sum())/y.sum()) if task=='slip' else nn.SmoothL1Loss(beta=.08)
    best=float('inf');curve=[]
    for epoch in range(1,19):
        model.train()
        for ix in torch.randperm(len(y),device='cuda').split(512):
            opt.zero_grad(set_to_none=True)
            loss=criterion(model(x[ix]),y[ix])
            loss.backward()
            opt.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            pred=model(v).cpu().numpy().squeeze()
        m=metric(task,z,pred)
        curve.append([epoch,m])
        if m<best:
            best=m
            params={k:v.cpu().clone() for k,v in model.state_dict().items()}
            selected={'epoch':epoch,'criterion':m}
            ref=pred
    model.load_state_dict(params)
    with torch.no_grad():
        p=model(t).cpu().numpy().squeeze()
    return ref,p,dict(**selected,curve=curve),params

def run():
    plan=json.loads((D/'plan.json').read_text())
    assert (D/'encoded.ok').exists()
    assert hashlib.sha256((D/'extract.py').read_bytes()).hexdigest()==plan['extract_hash']
    files=sorted((D/'encoded').glob('b*_*.npz'))
    out={};batches=[];all_hash={}
    for fn in files:
        b=int(fn.stem[1])
        with np.load(fn) as f:
            for key in ['y']+NAMES:
                out.setdefault(key,[]).append(f[key])
            batches.extend([b]*len(f['y']))
            all_hash.setdefault(b,set()).update(f['hashes'].tolist())
    sets=[set().union(*(all_hash[b] for b in plan[s])) for s in ('train','val','test')]
    overlap=[len(sets[i]&sets[j]) for i,j in [(0,1),(0,2),(1,2)]]
    log('各划分之间的相同源图像数',overlap)
    assert not any(overlap)
    y=np.concatenate(out.pop('y'))
    batches=np.array(batches)
    tr,va,te=[np.isin(batches,plan[s]) for s in ('train','val','test')]
    assert (tr.astype(int)+va+te==1).all()
    assert len(np.unique(y[:,2]))==sum(len(np.unique(y[m,2])) for m in [tr,va,te])
    # 分组只用于数据集边界。任何模型均不读取批次、接触力、轨迹号或未来图像作为输入。
    sets={}
    for tag,mask in zip(('train','val','test'),(tr,va,te)):
        sets[tag]=dict(samples=int(mask.sum()),traces=len(np.unique(y[mask,2])),positive=int(y[mask,4].sum()))
    log('样本核验',sets)
    selected={'splits':sets,'duplicates':overlap,'settings':dict(lam=LAM,seed=SEED,mlp_epochs=18,
             criterion='分类为负验证集 AUC，力为验证集平均三维向量误差；越小越好')}
    pred={'info':y[te],'batches':batches[te]}
    weights={}
    for name in NAMES:
        a=np.concatenate(out.pop(name))
        norm=a[tr].astype(np.float64)
        mu=norm.mean(0)
        scale=norm.std(0).clip(min=1e-6)
        x,v,t=[torch.as_tensor((a[m]-mu)/scale,device='cuda',dtype=torch.float32) for m in (tr,va,te)]
        weights[name]=dict(mu=torch.tensor(mu),scale=torch.tensor(scale))
        for method,fit in [('linear',ridge),('mlp',mlp)]:
            key=method+'_'+name
            selected[key]={}
            for task,col in [('slip',slice(4,5)),('force',slice(5,8))]:
                label=torch.as_tensor(y[tr,col],device='cuda',dtype=torch.float32)
                z=y[va,col].squeeze()
                ref,p,r,pars=fit(task,x,label,v,z,t)
                assert np.isfinite(p).all()
                if task=='slip':
                    r['threshold']=choose(z.astype(bool),ref)
                selected[key][task]=r
                weights[key+'_'+task]=pars
                pred[key+'_'+task]=p
            log(key,'验证 AUC 和力向量误差',round(-selected[key]['slip']['criterion'],4),round(selected[key]['force']['criterion'],4))
    # 常量力对照和仅知道接触开始后已经过多少帧的时序对照。
    pred['mean_force']=np.tile(y[tr,5:].mean(0),(te.sum(),1))
    pred['zero_force']=np.zeros_like(pred['mean_force'])
    pred['elapsed_slip']=y[te,3]
    selected['elapsed']={'slip':{'threshold':choose(y[va,4].astype(bool),y[va,3])}}
    (D/'selection.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2,allow_nan=False))
    np.savez_compressed(D/'predictions.npz',**pred)
    torch.save(weights,D/'probe_weights.pt')
    log('读出训练完成')
if __name__=='__main__':
    run()
