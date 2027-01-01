"""低学习率敏感性检查。只在训练集拟合，逐组评估验证与独立测试。"""
from models import *
import experiment as E
import shutil
E.waitfile('done.eval')
E.tmp=Path('pred').resolve()
enc,base=load()
E.enc,E.base=enc,base
sets={}
with torch.no_grad():
    for tag in ['train','val']:
        b,y=inputs(tag)
        x=torch.from_numpy(np.array(cache[[r['slot'] for r in manifest[tag]]])).cuda()
        f=torch.cat([features(enc,z.float()/255) for z in x.split(16)])
        sets[tag]=b.cuda(),y.cuda(),x,f
def batch(tag,idx):
    b,y,x,f=sets[tag]
    return b[idx].float().repeat(1,2,1,1)/255,y[idx].float()/255,x[idx].float()/255,f[idx]
for kind in ['clip','float']:
    torch.manual_seed(seed)
    model=Probe(base,kind).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-6,weight_decay=.04,fused=True)
    best=1.
    for epoch in range(1,13):
        model.train()
        arr=[]
        for idx in np.random.default_rng(seed+epoch).permutation(2048).reshape(-1,32):
            b,y,x,f=batch('train',idx)
            target=x if kind=='clip' else y-b+127/255
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(model(f,b),target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            arr.append(loss.detach())
        model.eval()
        with torch.no_grad():
            vals=[]
            for i in range(0,448,16):
                b,y,x,f=batch('val',slice(i,i+16))
                vals.append(F.mse_loss(to_rgb(model(f,b),b,kind),y))
            mse=float(torch.stack(vals).mean())
        stats=dict(kind='low'+kind,epoch=epoch,val_mse=mse,loss=float(torch.stack(arr).mean()))
        print(stats,flush=True)
        with open('low_curve.jsonl','a') as stream:stream.write(json.dumps(stats)+'\n')
        snap=dict(state=model.state_dict(),stats=stats)
        if mse<best:
            best=mse
            torch.save(snap,'low'+kind+'_best.pt')
        if epoch in (10,12):torch.save(snap,f'low{kind}_{epoch}.pt')
del sets
for kind in ['clip','float']:
    tagname='low'+kind
    model=Probe(base,kind)
    model.load_state_dict(torch.load(tagname+'_best.pt',map_location='cpu',weights_only=True)['state'])
    model=model.cuda().eval()
    def predict(k,f,b):
        return to_rgb(model(f,b),b,kind)
    E.predict=predict
    for tag in ['diag','val','test']:
        assert shutil.disk_usage(E.tmp).free>2.2*1024**3
        E.render(tag,[tagname],tag!='test')
        E.assess(tag,[tagname])
        # 仅清理刚计算出的中间时序张量，保留诊断图片及全部坐标与指标。
        if tag!='diag':
            for j in range(len(manifest[tag])):E.predpath(tag,j,tagname).unlink()
Path('done.low').touch()
