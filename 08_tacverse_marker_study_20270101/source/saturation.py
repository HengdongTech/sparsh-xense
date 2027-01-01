"""固定浮点目标，单独改变教师输入中的截断。使用模型视野内相同的 RGB 浮点差分。"""
from models import *
import experiment as E
E.waitfile('done.eval')
# 为避免与补充低学习率实验竞争显存，串行运行。
E.waitfile('lowfloat_best.pt')
enc,base=load()
bank={}
for tag in ['train','val','diag','test']:
    b,y=inputs(tag)
    bank[tag]=(b.cuda(),y.cuda())
results={}
for limited in [True,False]:
    name='limit_input' if limited else 'full_input'
    torch.manual_seed(seed)
    model=Probe(base,'float').cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-6,weight_decay=.04,fused=True)
    def get(tag,idx):
        bg,y=bank[tag]
        bg=bg[idx].repeat(1,2,1,1).float()/255
        y=y[idx].float()/255
        return bg,y,y-bg+127/255
    @torch.no_grad()
    def embed(tag):
        out=[]
        for i in range(0,len(manifest[tag]),16):
            bg,y,t=get(tag,slice(i,i+16))
            out.append(features(enc,t.clamp(0,1) if limited else t))
        return torch.cat(out)
    f={tag:embed(tag) for tag in bank}
    best=1.
    for epoch in range(1,13):
        model.train()
        for idx in np.random.default_rng(seed+epoch).permutation(2048).reshape(-1,32):
            b,y,t=get('train',idx)
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(model(f['train'][idx],b),t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            vals=[]
            for i in range(0,448,16):
                idx=slice(i,i+16)
                b,y,t=get('val',idx)
                vals.append(F.mse_loss(to_rgb(model(f['val'][idx],b),b,'float'),y))
            mse=float(torch.stack(vals).mean())
        print(name,epoch,mse,flush=True)
        snap=dict(state=model.state_dict(),epoch=epoch,val_mse=mse)
        if mse<best:
            best=mse
            torch.save(snap,name+'_best.pt')
        if epoch in (10,12):torch.save(snap,f'{name}_{epoch}.pt')
    state=torch.load(name+'_best.pt',weights_only=True)
    model.load_state_dict(state['state'])
    results[name]={'epoch':state['epoch']}
    with torch.no_grad():
        for tag in ['val','diag','test']:
            sums=np.zeros(6)
            vals=[]
            for i in range(0,len(manifest[tag]),16):
                idx=slice(i,i+16)
                b,y,t=get(tag,idx)
                pred=to_rgb(model(f[tag][idx],b),b,'float')
                flags=(t<0)|(t>1)
                error=(pred-y).abs()*255
                for j in range(len(pred)):
                    a=flags[j]; e=error[j]
                    vals.append([int(a.sum()),float(e[a].sum()),float(e[~a].sum()),int(e.numel()),float(e.square().sum()),float((t[j].clamp(0,1)-t[j]).abs().sum()*255)])
                if tag=='diag':np.save(name+'.npy',rgb8(pred))
            sums=np.sum(vals,axis=0)
            n,sat,other,total,sse,cliperr=sums
            results[name][tag]=dict(n=int(n),fraction=n/total,mae_sat=sat/n,mae_other=other/(total-n),psnr=-10*np.log10(sse/(total*255**2)),ceiling_error=cliperr/n,rows=vals)
    del f
Path('saturation.json').write_text(json.dumps(results))
