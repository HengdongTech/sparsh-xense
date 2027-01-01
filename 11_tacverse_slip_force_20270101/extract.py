"""从图像和历史帧提取冻结特征。标签只用于确定有效样本和事后打分。"""
import sys, time, json, hashlib
import concurrent.futures as cf
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from gel_io import ROOT as D, read, decode, cv2, np
sys.path.insert(1,str(Path.cwd()))
import models as E
from read_head_view_batch import compute_diff
cv2.setNumThreads(1)
CACHE=D/'encoded'
LAG=5

def info(batch):
    prefix=f'sphere/batch_{batch}/'
    d=read(prefix+'dataset_slip_forces.pkl')
    c=d['in_contact']
    bg=int(np.flatnonzero(c==0)[0])
    targets=[]
    for j,(tid,rec) in enumerate(d['trajectories'].items()):
        idx=np.asarray(rec['indexes'])
        force=np.asarray(rec['forces'])
        slip=np.asarray(rec['slip_label'])
        assert len(idx)==len(force)==len(slip)
        assert np.isfinite(force).all() and np.isin(slip,[0,1]).all()
        assert (np.diff(idx)==1).all() and np.all(c[idx]==1)
        assert min(idx)>bg
        for k in range(LAG,len(idx)):
            targets.append([int(idx[k]),int(idx[k-LAG]),batch*10000+j,k,int(slip[k]),*force[k]])
    y=np.asarray(targets,dtype=float)
    assert len(np.unique(y[:,0]))==len(y)
    assert (y[:,0]-y[:,1]==LAG).all()
    return y,bg,len(c),len(d['trajectories'])

def imread(frame):
    v=decode(frame)
    assert v.shape==(320,240,3)
    return v

@torch.inference_mode()
def apply(models,x):
    # 补偿背景用同一批的首个非接触帧，输入与训练一样采用截断并量化的有偏差分。
    x=torch.as_tensor(x,device='cuda').permute(0,3,1,2).contiguous().float()/255
    raw=F.avg_pool2d(x,(32,30)).flatten(1)
    vals={'grid':raw,'energy':torch.cat([(x-127/255).abs().mean((2,3)),x.std((2,3)),
                       (x[:,:3]-x[:,3:]).abs().mean((2,3))],1)}
    with E.amp():
        for mode,enc in models.items():
            mid=[]
            if mode=='teacher':
                h=enc.blocks[2].register_forward_hook(lambda m,inp,out:mid.append(out))
            r=enc.forward_features(x)
            if mode=='teacher':
                h.remove()
                assert mid[0].shape[1:]==(301,768)
                vals['teacher3']=F.layer_norm(mid[0][:,1:],(768,)).float().mean(1)
            vals[mode]=F.layer_norm(r['x_norm_patchtokens'],(768,)).float().mean(1)
            if mode!='random':
                vals[mode+'_reg']=r['x_norm_regtokens'][:,0].float()
    return {k:v.cpu().numpy() for k,v in vals.items()}

def load_models():
    teacher,dec=E.load()
    del dec
    def init():
        return E.tr.vit_base(img_size=[320,240],patch_size=16,in_chans=6,num_register_tokens=1,pos_embed_fn='sinusoidal')
    init_model=init()
    assert E.tr.sha256(E.tr.BASE)=='169262848300790daeba9f380d04c4873ec37ca25b034bb8db35e1c28cb6f956'
    init_model.load_state_dict(load_file(str(E.tr.BASE)),strict=True)
    torch.manual_seed(20270104)
    models={'teacher':teacher,'initial':init_model.cuda().eval().requires_grad_(False),
            'random':init().cuda().eval().requires_grad_(False)}
    assert all(not x.training and not any(p.requires_grad for p in x.parameters()) for x in models.values())
    return models

def shard(models,batch,n,offset,frames,prev,bg,targets):
    end=offset+len(frames)
    y=targets[(targets[:,0]>=offset)&(targets[:,0]<end)]
    if not len(y):return
    img_idx=y[:,:2].astype(int)
    selected=np.unique(img_idx)
    table=prev+frames
    base=offset-len(prev)
    assert selected.min()>=base and selected.max()-base<len(table)
    # 原像素的整数查表等价于官方 compute_diff，避免对每帧重复执行浮点计算。
    allv=np.arange(256,dtype=np.uint8)
    lut=compute_diff(allv[:,None],allv[None,:])
    def get(i):
        a=imread(table[i-base])
        return lut[a,bg]
    with cf.ThreadPoolExecutor(6) as pool:
        pixels=dict(zip(selected,pool.map(get,selected)))
    assert np.array_equal(pixels[selected[0]],compute_diff(imread(table[selected[0]-base]),bg))
    hashes=np.array([hashlib.sha256(table[i-base]).digest() for i in selected],dtype='S32')
    feats={}
    for j in range(0,len(y),48):
        x=np.stack([np.concatenate([pixels[t],pixels[u]],axis=2) for t,u in img_idx[j:j+48]])
        for k,v in apply(models,x).items():
            feats.setdefault(k,[]).append(v)
    vals={k:np.concatenate(v) for k,v in feats.items()}
    assert all(len(v)==len(y) and np.isfinite(v).all() for v in vals.values())
    dst=CACHE/f'b{batch}_{n}.npz'
    with dst.with_suffix('.partial').open('wb') as f:
        np.savez(f,y=y,hashes=hashes,**vals)
    dst.with_suffix('.partial').replace(dst)

def main():
    plan=dict(source='facebook/gelsight-force-estimation',sensor='GelSight Mini',shape='sphere',
              train=[1,2,3],val=[4],test=[5,6],lag=LAG,seed=20270104,
              label='当前帧 slip_label 与三轴 forces，按相同数组位置对齐，不使用未来帧，剔除轨迹前五帧',
              primary='Teacher 最后一层图块均值，冻结编码器，线性岭回归读出。滑移阈值按验证集平衡准确率选，力按验证集三维向量 MAE 选。',
              secondary='初始 Sparsh、随机 ViT、第 3 层、register、原始网格和差分幅值。另报非线性探针。',
              source_hash=E.tr.sha256(D/'source_files.json'),extract_hash=E.tr.sha256(Path(__file__)))
    p=D/'plan.json'
    if p.exists():
        assert json.loads(p.read_text())==plan
    else:p.write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    CACHE.mkdir(exist_ok=True)
    models=load_models()
    entries=json.loads((D/'source_files.json').read_text())
    state={}
    for b in range(1,7):
        paths=sorted(f for f in entries if f.startswith(f'sphere/batch_{b}/dataset_gelsight_'))
        y,bg,N,T=info(b)
        state[b]=dict(files=paths,offset=0,next=0,bg=bg,Y=y,N=N,T=T,prev=[])
        print('批次',b,'有效样本',len(y),'轨迹',T,'原帧',N,'背景下标',bg,flush=True)
    since=time.time()
    while any(s['next']<len(s['files']) for s in state.values()):
        advanced=False
        for b,s in state.items():
            n=s['next']
            if n==len(s['files']):continue
            path=s['files'][n]
            if not (D/'gel'/path).exists():continue
            advanced=True
            frames=read(path)
            if not n:
                s['ref']=imread(frames[s['bg']])
            if not (CACHE/f'b{b}_{n}.npz').exists():
                shard(models,b,n,s['offset'],frames,s['prev'],s['ref'],s['Y'])
            s['offset']+=len(frames)
            s['next']+=1
            s['prev']=frames[-LAG:]
            print(round(time.time()-since,1),'已提取',path,s['offset'],flush=True)
            if s['next']==len(s['files']):
                assert s['offset']==s['N']
        if not advanced:
            if time.time()-since>1200:raise TimeoutError('分片未齐')
            time.sleep(2)
    for b,s in state.items():
        y=np.concatenate([np.load(f)['y'] for f in sorted(CACHE.glob(f'b{b}_*.npz'))])
        np.testing.assert_array_equal(y[np.argsort(y[:,0])],s['Y'][np.argsort(s['Y'][:,0])])
    (D/'encoded.ok').write_text('已核对完整参考和输入图像')
    print('特征提取全部完成',flush=True)

if __name__=='__main__':
    main()
