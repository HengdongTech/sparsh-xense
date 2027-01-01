"""相同的第150轮解码器初始化、数据顺序和训练预算，只改预测目标或背景条件。"""
from models import *
from time import monotonic
from itertools import chain
t0=monotonic()
enc,base=load()
sets={}
def log(*s):print(round(monotonic()-t0,1),*s,flush=True)
@torch.no_grad()
def prepare(tag):
    wait(tag)
    b,y=inputs(tag)
    ids=[r['slot'] for r in manifest[tag]]
    x=torch.from_numpy(np.array(cache[ids])).cuda()
    f=torch.cat([features(enc,z.float()/255) for z in x.split(8)])
    sets[tag]=(b.cuda(),y.cuda(),x,f)
    log(tag,f.shape,float(torch.cuda.memory_allocated()/1e9))
def get(tag,idx):
    b,y,x,f=sets[tag]
    return b[idx].float().repeat(1,2,1,1)/255,y[idx].float()/255,x[idx].float()/255,f[idx]
@torch.no_grad()
def predict(model,kind,tag,save=False):
    model.eval()
    outs=[];m=[];dm=[]
    for i in range(0,len(manifest[tag]),8):
        b,y,x,f=get(tag,slice(i,i+8))
        p=raw(model,f) if kind=='base' else model(f,b)
        rgb=to_rgb(p,b,kind)
        m.append((y-rgb).square().mean())
        if kind=='base':dm.append((p-x).square().mean())
        if save:outs.append(rgb8(rgb))
    if save:np.save(tag+'_'+kind+'.npy',np.concatenate(outs))
    if dm:log(tag,kind,'原模型差分MSE',float(torch.stack(dm).double().mean()))
    return float(torch.stack(m).mean())
for tag in ['diag','val','train']:
    prepare(tag)
    if tag!='train':log(tag,'历史RGB',predict(base,'base',tag,True))
# 所有对照使用同一学习率、相同初始探针和相同样本顺序。
config={'seed':seed,'epochs':12,'batch':32,'lr':0.0001,'wd':0.04,'steps_per_epoch':64,'init':'ep150 decoder','teacher':'ep150 frozen','select':'val_rgb_mse'}
Path('config.json').write_text(json.dumps(config,indent=2))
for kind in ['clip','float','rgb','cond']:
    torch.manual_seed(seed)
    model=Probe(base,kind).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=.04,fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,768,eta_min=1e-6)
    best=1.
    for epoch in range(1,13):
        model.train()
        ms=[]
        order=np.random.default_rng(seed+epoch).permutation(2048)
        for idx in order.reshape(-1,32):
            b,y,x,f=get('train',idx)
            t=x if kind=='clip' else y-b+127/255 if kind=='float' else y
            opt.zero_grad(set_to_none=True)
            p=model(f,b)
            loss=F.mse_loss(p,t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();schedule.step()
            ms.append(loss.detach())
        mse=predict(model,kind,'val')
        stats=dict(kind=kind,epoch=epoch,loss=float(torch.stack(ms).mean()),val_mse=mse)
        log(stats)
        with open('curve.jsonl','a') as file:file.write(json.dumps(stats)+'\n')
        if mse<best or epoch in (10,12):
            snap=dict(state=model.state_dict(),stats=stats,config=config)
            if mse<best:
                best=mse
                torch.save(snap,kind+'_best.pt')
            if epoch in (10,12):torch.save(snap,f'{kind}_{epoch}.pt')
    model.load_state_dict(torch.load(kind+'_best.pt',weights_only=True)['state'])
    for tag in ['diag','val']:log(kind,tag,predict(model,kind,tag,True))
    Path(kind+'.ok').touch()
Path('done.train').touch()
log('训练完成')
