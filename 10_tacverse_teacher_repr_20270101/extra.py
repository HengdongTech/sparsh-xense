"""追加对照。使用训练实际加载的初始权重，另测第 150 轮的中间层。"""
from probe import *
from safetensors.torch import load_file
import global_probe as G
import csv

class Features(nn.Module):
    def __init__(self,model,depth,mode):
        super().__init__()
        self.encoder=model
        self.depth=depth
        self.mode=mode

    def forward_features(self,x):
        if self.depth==12:
            return self.encoder.forward_features(x)
        token=self.encoder.prepare_tokens_with_masks(x)
        assert token.shape[1:]==(301,768)
        for j in range(self.depth):
            token=self.encoder.blocks[j](token)
        # 保留一个 register 与全部 300 个图块。中间层不使用最终仿射变换。
        token=F.layer_norm(token,(768,))
        return {'x_norm_patchtokens':token[:,1:],'x_norm_regtokens':token[:,:1]}

def probe_more():
    groups={k:E.manifest[k] for k in ('train','val')}
    groups['holdout']=read('holdout.json')
    params=read('protocol.json')
    raw=dict(np.load(D/'targets.npz'))
    pts={k:np.split(raw[k+'_xy'],np.cumsum(raw[k+'_n'])[:-1]) for k in tags}
    targets={k:torch.as_tensor(raw[k+'_delta'],dtype=torch.float32,device='cuda') for k in ('train','val')}
    final,dec=E.load()
    del dec
    initial=E.tr.vit_base(img_size=[320,240],patch_size=16,in_chans=6,num_register_tokens=1,
                          pos_embed_fn='sinusoidal')
    initial.load_state_dict(load_file(str(E.tr.BASE)),strict=True)
    initial=initial.cuda().eval().requires_grad_(False)
    assert len(initial.blocks)==len(final.blocks)==12
    meta={'initial_digest':E.tr.sha256(E.tr.BASE),'weights_match':{
          k:bool(torch.equal(v,final.state_dict()[k])) for k,v in initial.state_dict().items() if 'blocks.' not in k}}
    log('模型核对',meta)
    store={}
    allpred={}
    vals={}
    orig_load=E.load
    for label,encoder,depth in [('initial',initial,12),('layer3',final,3),('layer6',final,6),('layer9',final,9)]:
        ptr=Features(encoder,depth,label).eval()
        # 复用相同的特征提取、训练和正则选择流程，仅替换冻结编码器。
        E.load=lambda:(ptr,None)
        g={}
        pred,v=one('teacher',groups,pts,targets,g,params)
        vals[label]=v
        store.update({k.replace('_teacher_','_'+label+'_'):a for k,a in g.items()})
        allpred.update({k+'_'+label:a for k,a in pred.items()})
        log('已完成',label)
    E.load=orig_load
    # 原始差分幅值的简单对照，不调用 ViT。
    orig=np.load(D/'features_global.npz')
    for k in tags:
        store[k+'_y']=orig[k+'_y']
        values=[]
        for j in range(0,len(groups[k]),16):
            slots=[r['slot'] for r in groups[k][j:j+16]]
            x=E.cache[slots].astype(np.float32)-127
            values.append(np.abs(x).mean((1,2,3)))
        store[k+'_abs_mean']=np.concatenate(values)[:,None]
    meta['validation']=vals
    (D/'extra_meta.json').write_text(json.dumps(meta,allow_nan=False))
    np.savez(D/'extra_predictions.npz',**allpred)
    np.savez(D/'extra_global.npz',**store)
    with np.load(D/'extra_global.npz') as data:
        report,cols=G.run(data)
    (D/'extra_global.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False))
    with (D/'extra_scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(cols)
        w.writerows(zip(*cols.values()))
    for key,item in report['results'].items():
        log(key,item['holdout'])
if __name__=='__main__':
    probe_more()
