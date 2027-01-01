"""保持原输入消融实验的权重和批次，重新评估两帧共六通道的截断掩码。"""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from metrics import saturation_mask, safe_ratio, psnr

OUT=Path(__file__).resolve().parent
sys.path.insert(1,str(Path.cwd()))
import models as E

@torch.no_grad()
def measure(enc,net,name,tag):
    bg,frames=E.inputs(tag)
    rows=[]
    for i in range(0,len(frames),16):
        b=bg[i:i+16].repeat(1,2,1,1)
        frame=frames[i:i+16]
        delta=frame.short()-b.short()
        mask=torch.from_numpy(saturation_mask(delta.numpy())).cuda()
        b=b.cuda().float()/255
        y=frame.cuda().float()/255
        t=y-b+127/255
        old=(t<0)|(t>1)
        f=E.features(enc,t.clamp(0,1) if name=='limit_input' else t)
        err=(E.to_rgb(net(f,b),b,'float')-y).abs()*255
        for a,h,e in zip(mask,old,err):
            rows.append((a.sum().item(),h.sum().item(),(h&~a).sum().item(),(a&~h).sum().item(),
                         e[a].sum().item(),e[~a].sum().item(),e.square().sum().item(),e.numel()))
    n,original,fp,fn,s,other,sse,total=np.sum(rows,axis=0)
    return dict(n=int(n),original=int(original),fp=int(fp),fn=int(fn),rows_hit=sum(x[0]>0 for x in rows),
                total=int(total),mae_sat=safe_ratio(s,n),mae_rest=safe_ratio(other,total-n),psnr=psnr(sse,total))

def main():
    enc,base=E.load()
    out={}
    prev=json.loads(Path('saturation.json').read_text())
    for name in ('limit_input','full_input'):
        net=E.Probe(base,'float').cuda().eval()
        state=torch.load(name+'_best.pt',weights_only=True)
        net.load_state_dict(state['state'])
        out[name]={'epoch':state['epoch']}
        for tag in ('val','diag','test'):
            q=measure(enc,net,name,tag)
            assert q['original']==prev[name][tag]['n'] and q['original']-q['fp']+q['fn']==q['n']
            out[name][tag]=q
            print(name,tag,q,flush=True)
    (OUT/'saturation.json').write_text(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
