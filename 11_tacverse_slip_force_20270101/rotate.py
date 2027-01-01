"""事后敏感性分析。六次轮换均只在各自验证批次选阈值和正则，主结果保持不变。"""
from probes import D, ridge, choose, np, torch
from score import classification, regression
import csv,json

def main():
    paths=sorted((D/'encoded').glob('b*_*.npz'))
    y=np.concatenate([np.load(f)['y'] for f in paths])
    batch=y[:,2].astype(int)//10000
    hashes={b:set() for b in range(1,7)}
    for p in paths:
        with np.load(p) as z:
            hashes[int(p.stem[1])].update(z['hashes'].tolist())
    assert all(not (hashes[i]&hashes[j]) for i in hashes for j in hashes if i!=j)
    results=[]
    for name in ['teacher','initial','teacher3','random','energy','grid']:
        a=np.concatenate([np.load(p)[name] for p in paths])
        for test in range(1,7):
            val=(test-2)%6+1
            v=batch==val
            t=batch==test
            train=~(v|t)
            fit=a[train].astype(float)
            mu,sd=fit.mean(0),fit.std(0).clip(min=1e-6)
            x,xv,xt=[torch.tensor((a[m]-mu)/sd,dtype=torch.float32,device='cuda') for m in [train,v,t]]
            def run(task,cl):
                label=torch.tensor(y[train,cl],dtype=torch.float32,device='cuda')
                return ridge(task,x,label,xv,y[v,cl].squeeze(),xt)
            vs,ts,smeta,_=run('slip',slice(4,5))
            cutoff=choose(y[v,4].astype(bool),vs)
            s=classification(y[t,4],ts,cutoff)
            _,p,fmeta,_=run('force',slice(5,8))
            r=regression(y[t,5:],p)
            results.append(dict(name=name,test=test,val=val,n=s['n'],threshold=cutoff,alpha_slip=smeta['lambda'],
                                alpha_force=fmeta['lambda'],auc=s['auc'],balanced=s['balanced_accuracy'],
                                f1=s['f1'],precision=s['precision'],recall=s['recall'],fp=s['fp'],
                                normal=r['mae'][2],vector=r['vector_mae'],magnitude=r['norm_mae']))
        rows=results[-6:]
        print(name,{k:round(float(np.mean([r[k] for r in rows])),4) for k in ('auc','balanced','f1','normal','vector')},flush=True)
    with (D/'rotate.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':
    main()
