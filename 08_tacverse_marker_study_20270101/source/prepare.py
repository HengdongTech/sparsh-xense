"""按原分组重新解码原始视频，保存未截断的 RGB 监督信号和评估用时间序列。"""
from pathlib import Path
import os,sys,json,time,random,concurrent.futures as cf
import numpy as np,cv2,av
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
import train_head_view_ssl_resilient as data
from read_head_view_batch import preprocess_official_43 as prep, compute_diff
data.ROOT=root.parent/'TacVerse-full'
data.say=lambda x: None
run=root/'ssl-run-20261212-tacverse-2ep'
cache=np.load(run/'ssl_pairs_u8.npy',mmap_mode='r')
split=json.loads((run/'split_manifest.json').read_text())
prior=json.loads((root/'recon_test_ep150_20270101/results.json').read_text())['samples']
rng=random.Random(20270101)
cv2.setNumThreads(1)
for name in ['train','val','test','diag']:Path(name).mkdir(exist_ok=True)
def select():
    groups={k:[] for k in ['train','val','test','diag']}
    val=split['splits']['val']
    V=set(np.array(val)[np.linspace(0,len(val)-1,448,dtype=int)])
    D={r['slot'] for r in prior}
    omit={(r['dataset'],r['episode']) for r in prior}
    T=set(split['splits']['train'])
    H=set(split['splits']['test'])
    by={}
    for line in open(run/'pair_index.jsonl'):
        r=json.loads(line)
        i=r['slot']
        if i in V:groups['val'].append(r)
        elif i in D:groups['diag'].append(r)
        elif r['frame']>=7:
            if i in T:tag='train'
            elif i in H and (r['dataset'],r['episode']) not in omit:tag='test'
            else:continue
            family=r['dataset'].split('/')[0]
            by.setdefault((tag,family),[]).append(r)
    for (tag,family),pool in sorted(by.items()):
        rng.shuffle(pool)
        size=1024 if tag=='train' else 96
        # 固定测试集每条采集序列只取一对。训练集在随机样本和强变化样本之间平衡。
        seen=set()
        take=[]
        for r in pool:
            key=(r['dataset'],r['episode'])
            if tag=='test' and key in seen:continue
            seen.add(key)
            take.append(r)
            if len(take)==(size*2 if tag=='train' else size):break
        if tag=='train':
            for r in sorted(take[size//2:],key=lambda r:r['slot']):
                x=cache[r['slot'],:3,::6,::6].astype(np.float32)
                r['energy']=float(x.std())
            take=take[:size//2]+sorted(take[size//2:],key=lambda r:-r['energy'])[:size//2]
        assert len(take)==size
        groups[tag].extend(take)
    groups['diag'].sort(key=lambda r:[x['slot'] for x in prior].index(r['slot']))
    assert len(groups['diag'])==8 and len(groups['val'])==448
    for tag,rows in groups.items():
        for i,r in enumerate(rows):
            assert r['episode'] in split['tasks'][r['dataset']]['episodes']['test' if tag=='diag' else tag]
            r.update(tag=tag,id=i)
    return groups
def loadmeta(ds):
    fps=float(json.loads((data.ROOT/ds/'meta/info.json').read_text())['fps'])
    return fps,{i['episode_index']:i for i in data.episode_table(data.ROOT/ds).to_pylist()}
def extract(r):
    ds=r['dataset']
    key=data.FINGERS[r['side']][r['finger']]
    fps,table=meta[ds]
    ep=table[r['episode']]
    prefix='videos/'+key+'/'
    path=data.ROOT/ds/'videos'/key/('chunk-%03d'%ep[prefix+'chunk_index'])/('file-%03d.mp4'%ep[prefix+'file_index'])
    a=float(ep[prefix+'from_timestamp']); t=r['frame']; tag=r['tag']
    file=Path(tag)/('%04d.npy'%r['id'])
    if file.exists():return
    # 对照组取两个目标时刻。评估另取时间锚点和连续末帧，供跟踪使用。
    take=[0,t-3,t]
    if tag!='train':
        take+=list(range(max(0,t-6),t+1))
        take+=np.linspace(0,t,13,dtype=int).tolist()
        take=sorted(set(take))
    stamps=[a+k/fps for k in take]
    frames=data.decode_times(path,stamps,fps)
    bg=frames[a]
    target=[frames[a+k/fps] for k in [t,t-3]]
    check=np.concatenate([prep(compute_diff(x,bg,offset=0.5)) for x in target],axis=2)
    assert np.array_equal(check,cache[r['slot']].transpose(1,2,0)),r
    arr=np.stack([prep(bg),prep(target[0]),prep(target[1])]+([prep(frames[a+k/fps]) for k in take] if tag!='train' else []))
    with file.with_suffix('.part').open('wb') as f:np.save(f,arr)
    file.with_suffix('.part').replace(file)
if __name__=='__main__':
    start=time.time()
    mp=Path('manifest.json')
    if not mp.exists():
        groups=select()
        mp.write_text(json.dumps(groups,ensure_ascii=False))
    groups=json.loads(mp.read_text())
    rows=sum((groups[k] for k in ['diag','val','train','test']),[])
    ds=sorted(set(r['dataset'] for r in rows))
    print('样本',len(rows),'任务',len(ds),flush=True)
    with cf.ThreadPoolExecutor(6) as pool:meta=dict(zip(ds,pool.map(loadmeta,ds)))
    for tag in ['diag','val','train','test']:
        batch=sorted(groups[tag],key=lambda r:(r['dataset'],r['episode']))
        with cf.ThreadPoolExecutor(8) as pool:
            jobs=[pool.submit(extract,r) for r in batch]
            for i,j in enumerate(cf.as_completed(jobs),1):
                j.result()
                if i%100==0 or i==len(batch):print(tag,i,round(time.time()-start,1),flush=True)
        Path(tag+'.ok').touch()
