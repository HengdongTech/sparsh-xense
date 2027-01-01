"""冻结教师，比较四组探针。在验证集选出位移表现最好的探针后训练卷积头并独立测试。"""
from models import *
import subprocess,shutil
from time import monotonic
start=monotonic()
def say(*s):print(round(monotonic()-start,2),*s,flush=True)
def read(name):return json.loads(Path(name).read_text())
def waitfile(file):
    while not Path(file).exists():time.sleep(3)
def write(name,obj):Path(name).write_text(json.dumps(obj,ensure_ascii=False))
def loadprobe(kind):
    m=Probe(base,kind)
    state=torch.load(kind+'_best.pt',map_location='cpu',weights_only=True)
    m.load_state_dict(state['state'])
    say(kind,'选定轮次',state['stats'])
    return m.cuda().eval().requires_grad_(False)
def predict(kind,f,b):
    if kind=='cnn':
        x=predict(winner,f,b)
        with amp():return cnn(x).clamp(0,1)
    p=raw(base,f) if kind=='base' else nets[kind](f,b)
    return to_rgb(p,b,kind)
def predpath(tag,i,kind):return Path(f'pred/{tag}_{i}_{kind}.npy')
def assess(tags,kinds):
    subprocess.run(['bash','launch.sh','assess.py',tags,*kinds],check=True)
def ready(tag,idx):
    return np.load(f'anchors/{tag}_{idx}.npy',mmap_mode='r')
@torch.no_grad()
def render(tag,kinds,usecache=False):
    waitfile('anchors/'+tag+'.ok')
    n=len(manifest[tag])
    allbg=torch.from_numpy(np.stack([getframes(tag,i)[0].copy() for i in range(n)])).permute(0,3,1,2).cuda()
    for i in range(0,n,4):
        ids=list(range(i,min(i+4,n)))
        xs=[ready(tag,j) for j in ids]
        sizes=[len(x) for x in xs]
        b=allbg[np.repeat(ids,sizes)].repeat(1,2,1,1).float()/255
        if usecache:
            f=torch.cat([torch.load(tmp/f'{tag}_{j}.pt',weights_only=True,map_location='cuda') for j in ids])
        else:
            x=torch.from_numpy(np.concatenate(xs)).cuda()
            f=torch.cat([features(enc,z.float()/255) for z in x.split(32)])
            if tag!='test':
                for j,z in zip(ids,torch.split(f,sizes)):torch.save(z.cpu().clone(),tmp/f'{tag}_{j}.pt')
        for kind in kinds:
            pred=rgb8(predict(kind,f,b))
            for j,y in zip(ids,np.split(pred,np.cumsum(sizes)[:-1])):
                np.save(predpath(tag,j,kind),y)
        if i%100==0:say('推理',tag,i,kinds)
    say('推理结束',tag,kinds)
def pick():
    scores={k:read(f'val_{k}_scores.json')['all'] for k in modes}
    # 主要比较 EPE，同时约束漏检误检不得超过历史探针。
    valid=[k for k,v in scores.items() if v['miss_move']<=scores['base']['miss_move'] and v['extra']<=scores['base']['extra']]
    best=min(valid,key=lambda k:scores[k]['epe'])
    say('符合位移约束的方案',valid,'入选',best)
    write('selected.json',dict(eligible=valid,winner=best))
    return best
def traincnn():
    torch.manual_seed(seed)
    model=Refine().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.001,fused=True)
    data={}
    with torch.no_grad():
        for tag in ['train','val']:
            bg,target=inputs(tag)
            X=[]
            for i in range(0,len(bg),32):
                b=bg[i:i+32].cuda().repeat(1,2,1,1).float()/255
                if tag=='train':
                    ids=[r['slot'] for r in manifest[tag][i:i+32]]
                    inp=torch.from_numpy(np.array(cache[ids])).cuda().float()/255
                    feat=features(enc,inp)
                else:
                    feat=torch.cat([torch.load(tmp/f'{tag}_{j}.pt',weights_only=True,map_location='cpu')[-1:] for j in range(i,i+len(b))]).cuda()
                X.append(predict(winner,feat,b).half())
            data[tag]=(torch.cat(X),target.cuda())
    best=1.
    for ep in range(1,7):
        model.train()
        x,y=data['train']
        for idx in np.random.default_rng(seed+ep).permutation(len(x)).reshape(-1,16):
            opt.zero_grad(set_to_none=True)
            with amp():
                z=model(x[idx].float())
                loss=F.mse_loss(z,y[idx].float()/255)
            loss.backward()
            opt.step()
        model.eval()
        x,y=data['val']
        with torch.no_grad(),amp():
            mse=float(torch.stack([F.mse_loss(model(a.float()).clamp(0,1),b.float()/255) for a,b in zip(x.split(16),y.split(16))]).mean())
        say('CNN',ep,mse)
        with open('cnn_curve.jsonl','a') as file:file.write(json.dumps(dict(epoch=ep,val_mse=mse))+'\n')
        if mse<best:
            best=mse
            torch.save(dict(state=model.state_dict(),source=winner,epoch=ep),'cnn_best.pt')
    torch.save(dict(state=model.state_dict(),source=winner,epoch=ep),'cnn_final.pt')
    model.load_state_dict(torch.load('cnn_best.pt',weights_only=True)['state'])
    return model.eval().requires_grad_(False)
@torch.no_grad()
def bench():
    x=torch.from_numpy(np.array(cache[[manifest['val'][0]['slot']]])).cuda().float()/255
    b=torch.from_numpy(np.array(getframes('val',0)[0])).permute(2,0,1).cuda()[None].repeat(1,2,1,1).float()/255
    result={}
    for k in modes+['cnn']:
        times=[]
        for i in range(65):
            torch.cuda.synchronize()
            start=monotonic()
            out=predict(k,features(enc,x),b)
            torch.cuda.synchronize()
            if i>=15:times.append((monotonic()-start)*1000)
        result[k]=float(np.median(times))
    say('单对帧中位延迟',result)
    write('latency.json',result)
if __name__=='__main__':
    modes=['base','clip','float','rgb','cond']
    tmp=Path('/dev/shm')/('tacverse_'+str(os.getuid())+'_'+root.name+'_'+Path.cwd().name)
    tmp.mkdir(exist_ok=True,mode=0o700)
    if not Path('pred').exists():Path('pred').symlink_to(tmp)
    assert Path('pred').resolve()==tmp and tmp.stat().st_uid==os.getuid()
    assert shutil.disk_usage(tmp).free>20*1024**3 or Path('selected.json').exists()
    waitfile('done.train')
    enc,base=load()
    nets={k:loadprobe(k) for k in modes if k!='base'}
    if not Path('selected.json').exists():
        for tag in ['diag','val']:
            render(tag,modes)
            assess(tag,modes)
    winner=pick()
    if not Path('cnn_final.pt').exists():cnn=traincnn()
    else:
        cnn=Refine().cuda()
        cnn.load_state_dict(torch.load('cnn_best.pt',weights_only=True)['state'])
        cnn.eval()
    for tag in ['diag','val']:
        render(tag,['cnn'],True)
    assess('diag,val',['cnn'])
    bench()
    render('test',modes+['cnn'])
    assess('test',['zero']+modes+['cnn'])
    Path('done.eval').touch()
    say('对照实验完成')
