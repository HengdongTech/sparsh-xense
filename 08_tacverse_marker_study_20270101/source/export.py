"""导出逐序列指标、逐点结果、配对自助法区间及原尺寸重建图。"""
from pathlib import Path
import numpy as np,json,sys,csv,gzip
from PIL import Image
from collections import defaultdict
def read(f):return json.loads(Path(f).read_text())
meta=read('manifest.json')
out=Path('study')
out.mkdir(exist_ok=True)
thr=read('noise.json')['threshold']
def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def saveimg():
    for tag in ['diag','val','test']:
        for kind in ['zero','base','clip','float','rgb','cond','cnn','lowclip','lowfloat']:
            if not Path(f'{tag}_{kind}_scores.json').exists():continue
            if tag=='diag' and kind!='zero':
                folder=out/'images'/kind
                folder.mkdir(exist_ok=True,parents=True)
                for i in range(8):
                    img=np.load(f'pred/diag_{i}_{kind}.npy',mmap_mode='r')[-1]
                    Image.fromarray(img).save(folder/f'{i+1:02d}.png')
            if tag=='diag' and kind=='base':
                for i in range(8):
                    a=np.load('diag/%04d.npy'%i,mmap_mode='r')
                    for name,im in [('ref',a[1]),('bg',a[0])]:
                        folder=out/'images'/name
                        folder.mkdir(parents=True,exist_ok=True)
                        Image.fromarray(im).save(folder/f'{i+1:02d}.png')
def method(tag,k):
    return read(f'{tag}_{k}_scores.json')
def paired(tag,mode,ref):
    # 在双方都成功跟踪的同一批运动点上比较，采集序列作为重采样单位。
    delta=defaultdict(lambda:np.zeros(5))
    with np.load(f'points/{tag}_{mode}.npz') as a,np.load(f'points/{tag}_{ref}.npz') as b:
        for i,r in enumerate(meta[tag]):
            x,y=a[f'arr_{i}'].astype(float),b[f'arr_{i}'].astype(float)
            assert np.allclose(x[:,:5],y[:,:5])
            moving=(np.linalg.norm(x[:,:2]-x[:,2:4],axis=1)>thr)&(x[:,4]>0)
            keep=moving&(x[:,7]>0)&(y[:,7]>0)
            ex=np.linalg.norm(x[:,2:4]-x[:,5:7],axis=1)
            ey=np.linalg.norm(y[:,2:4]-y[:,5:7],axis=1)
            diff=(ex-ey)[keep]
            delta[r['dataset'],r['episode']]+=np.array([sum(diff),len(diff),np.sum((x[:,7]-y[:,7])[moving]),moving.sum(),(ex[keep]).sum()])
    d=np.stack(list(delta.values()))
    rng=np.random.default_rng(20270101)
    draws=d[rng.integers(0,len(d),size=(5000,len(d)))].sum(1)
    draws=draws[draws[:,1]>0]
    if not len(draws):return {}
    allrow=d.sum(0)
    lo,hi=np.percentile(draws[:,0]/draws[:,1],[2.5,97.5])
    return dict(tag=tag,method=mode,reference=ref,n_clusters=len(d),common=int(allrow[1]),motion=int(allrow[3]),delta_epe=allrow[0]/allrow[1],low=lo,high=hi,delta_miss_pct=-100*allrow[2]/allrow[3])
def aggregate():
    scores={};paireds=[];seqrows=[];flat=[]
    for tag in ['diag','val','test']:
        scores[tag]={}
        for k in ['zero','base','clip','float','rgb','cond','cnn','lowclip','lowfloat']:
            if not Path(f'{tag}_{k}_scores.json').exists():continue
            data=method(tag,k)
            scores[tag][k]=data
            for fam in ['all','xtac','taccap']:
                z=data[fam].copy()
                for part in ['small','large']:
                    z[part+'_n'],z[part+'_matched'],z[part+'_epe']=z.pop(part)
                flat.append(dict(tag=tag,method=k,subset=fam,**z))
            if tag!='diag':
                refs={'zero':[],'base':['zero'],'float':['base','clip'],'cnn':[read('selected.json')['winner'] if k=='cnn' else 'base'],'lowfloat':['base','lowclip']}.get(k,['base'])
                for ref in refs:
                    if not Path(f'{tag}_{ref}_scores.json').exists():continue
                    pair=paired(tag,k,ref)
                    if pair:paireds.append(pair)
            rows=read(f'points/{tag}_{k}.json')
            for i,r in enumerate(rows):
                sample=meta[tag][i]
                seqrows.append(dict(tag=tag,method=k,idx=i,slot=sample['slot'],dataset=sample['dataset'],episode=sample['episode'],frame=sample['frame'],motion=r['motion'],matched=r['matched'],epe=np.mean(r['move_errors']) if r['move_errors'] else '',miss=r['miss'],visible=r['visible'],extra=r['extra'],n_det=r['n_det'],mae=r['mae'],mse=r['mse'],seam=r['seam'],roi_mae=r['roi_sum']/r['roi_n'] if r['roi_n'] else ''))
    (out/'scores.json').write_text(json.dumps(scores,indent=1))
    table(out/'summary.csv',flat)
    if paireds:table(out/'paired.csv',paireds)
    table(out/'sequences.csv',seqrows)
    if 'base' in scores['diag']:
        pts={}
        for k in scores['diag']:
            parts=read(f'points/diag_{k}.json')
            with np.load(f'points/diag_{k}.npz') as f:
                pts[k]=[dict(points=f[f'arr_{i}'].astype(float).round(3).tolist(),extras=parts[i]['extra_positions']) for i in range(8)]
        (out/'diag_points.json').write_text(json.dumps(pts))
    for tag,k in [('val','base'),('test','base')]:
        if not Path(f'points/{tag}_{k}.npz').exists():continue
        with np.load(f'points/{tag}_{k}.npz') as f:
            for i,r in enumerate(meta[tag]):
                x=f[f'arr_{i}']
                assert len(x)>0
    print([(tag,list(values)) for tag,values in scores.items()])
if __name__=='__main__':
    if 'images' in sys.argv:saveimg()
    if 'scores' in sys.argv:aggregate()
