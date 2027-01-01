"""重新解码各时间锚点的完整输入对，保证时间差为三帧。"""
from prepare import *
from prepare import data
base=Path('anchors')
base.mkdir(exist_ok=True)
groups=json.loads(Path('manifest.json').read_text())
ds=sorted(set(r['dataset'] for tag in ['diag','val','test'] for r in groups[tag]))
with cf.ThreadPoolExecutor(6) as pool:meta=dict(zip(ds,pool.map(loadmeta,ds)))
def make(r):
    tag,i=r['tag'],r['id']
    dst=base/f'{tag}_{i}.npy'
    if dst.exists():return
    name=r['dataset']
    fps,table=meta[name]
    ep=table[r['episode']]
    key=data.FINGERS[r['side']][r['finger']]
    prefix='videos/'+key+'/'
    path=data.ROOT/name/'videos'/key/('chunk-%03d'%ep[prefix+'chunk_index'])/('file-%03d.mp4'%ep[prefix+'file_index'])
    a=float(ep[prefix+'from_timestamp']); t=r['frame']
    inds=sorted(set([t,t-3]+list(range(max(0,t-6),t+1))+np.linspace(0,t,13,dtype=int).tolist()))
    inds=[k for k in inds if 3<=k<t]
    times={k:a+k/fps for k in {0,t}.union(inds,{k-3 for k in inds})}
    frames=data.decode_times(path,list(times.values()),fps)
    ds={k:prep(compute_diff(frames[v],frames[a],offset=0.5)) for k,v in times.items()}
    x=[np.concatenate([ds[k],ds[k-3]],axis=2).transpose(2,0,1) for k in inds+[t]]
    assert np.array_equal(x[-1],cache[r['slot']])
    with dst.with_suffix('.part').open('wb') as f:np.save(f,np.stack(x))
    dst.with_suffix('.part').replace(dst)
for tag in ['diag','val','test']:
    with cf.ThreadPoolExecutor(6) as pool:
        for i,_ in enumerate(pool.map(make,groups[tag]),1):
            if i%100==0:print(tag,i,flush=True)
    (base/(tag+'.ok')).touch()
    print(tag,'完成',flush=True)
