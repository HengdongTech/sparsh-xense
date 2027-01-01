"""固定原始教师与原始探针，所有对照共用同一份特征和样本索引。"""
from pathlib import Path
import sys,json,time,os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
import train_sparsh_150_fast as tr
run=root/'ssl-run-20261212-tacverse-2ep'
cache=np.load(run/'ssl_pairs_u8.npy',mmap_mode='r')
manifest=json.loads(Path('manifest.json').read_text())
seed=20270101
tr.setup_attention()
torch.backends.cuda.matmul.allow_tf32=True
torch.manual_seed(seed)
def decoder():
    return tr.DecoderImage(in_chans=6,img_size=[320,240],patch_size=16,input_embed_dim=768,embed_dim=192,depth=4)
def load():
    file=run/'training_state_latest.pt'
    assert tr.sha256(file)=='cdc68686a6adea8f20663d1da5f786cd0757fc71e9ce7ab54a8a7ac34588ec3a'
    state=torch.load(file,map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==279000 and state['split_sha256']==tr.sha256(run/'split_manifest.json')
    enc=tr.vit_base(img_size=[320,240],patch_size=16,in_chans=6,num_register_tokens=1,pos_embed_fn='sinusoidal')
    prefix='teacher_encoder.backbone.'
    enc.load_state_dict({k[len(prefix):]:v for k,v in state['model'].items() if k.startswith(prefix)},strict=True)
    dec=decoder()
    dec.load_state_dict(state['decoder'],strict=True)
    return enc.eval().cuda().requires_grad_(False),dec.eval().cuda().requires_grad_(False)
def amp():return torch.autocast('cuda',dtype=torch.bfloat16)
def features(enc,x):
    with amp():
        f=enc.forward_features(x)['x_norm_patchtokens']
        return F.layer_norm(f,(f.shape[-1],))
def raw(net,f):
    with amp(): y=net(f,img_shape=(len(f),6,320,240))
    return tr.patches_to_image(y.float(),16,(320,240))
def to_rgb(y,bg,kind):
    if kind in ['base','clip']:return (y.clamp(0,1)+bg-127/255).clamp(0,1)
    if kind=='float':return (y+bg-127/255).clamp(0,1)
    return y.clamp(0,1)
def byte(x):return (x.clamp(0,1)*255).round().byte()
def rgb8(x):return byte(x[:,:3]).permute(0,2,3,1).cpu().numpy()
def getframes(tag,i):
    return np.load(Path(tag)/('%04d.npy'%i),mmap_mode='r')
def inputs(tag):
    a=torch.from_numpy(np.stack([getframes(tag,i)[:3].copy() for i in range(len(manifest[tag]))]))
    b=a[:,0].permute(0,3,1,2)
    target=a[:,1:].permute(0,1,4,2,3).reshape(-1,6,320,240)
    return b.contiguous(),target.contiguous()
class Probe(nn.Module):
    def __init__(self,base,kind):
        super().__init__()
        self.dec=decoder()
        self.dec.load_state_dict(base.state_dict())
        self.kind=kind
        if kind=='cond':
            self.bg=nn.Linear(768,768,bias=False)
            nn.init.zeros_(self.bg.weight)
    def forward(self,f,b):
        if self.kind=='cond':
            with amp():f=f+self.bg(tr.patchify_image(b[:,:3],16)-.5)
        return raw(self.dec,f)
class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GELU(),nn.Conv2d(16,16,3,padding=1),nn.GELU(),nn.Conv2d(16,3,3,padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        v=x.reshape(-1,3,320,240)
        return x+self.net(v-.5).reshape_as(x)
def wait(tag):
    while not Path(tag+'.ok').exists():time.sleep(3)
