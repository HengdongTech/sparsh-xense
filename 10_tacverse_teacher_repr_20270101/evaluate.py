"""逐点比较同一批自动参考位移，按原始采集序列配对自助抽样。"""
from pathlib import Path
import json,csv,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
def get(name):
    return json.loads((ROOT/name).read_text())
def norm(x):
    return np.linalg.norm(x,axis=-1)
def avg(x):
    return float(np.mean(x)) if len(x) else None

def main():
    config=get('protocol.json')
    meta=get('holdout.json')
    pred=dict(np.load(ROOT/'predictions.npz'))
    assert len(pred)==14
    validation=get('validation.json')
    extra='--extra' in sys.argv
    prefix='all_' if extra else ''
    if extra:
        pred.update(dict(np.load(ROOT/'extra_predictions.npz')))
        validation.update(get('extra_meta.json')['validation'])
        assert len(pred)==22
    z=np.load(ROOT/'targets.npz')
    refs=z['holdout_delta']
    ok=np.isfinite(refs).all(1)
    refs=refs[ok]
    count=len(meta)
    assert count==len(set((r['dataset'],r['episode']) for r in meta))
    ids=np.repeat(np.arange(count),z['holdout_n'])[ok]
    family=np.array([r['dataset'].split('/')[0] for r in meta])[ids]
    length=norm(refs)
    move=length>.5
    masks={'motion':move,'small':move&(length<=2),'large':length>2,'still':~move}
    masks.update({k:move&(family==k) for k in sorted(set(family))})
    stats={}; errors={}
    per={'id':np.arange(count),'motion':np.bincount(ids[move],minlength=count),'n_valid':np.bincount(ids,minlength=count)}
    rng=np.random.default_rng(20270103)
    draws=rng.integers(0,count,size=(5000,count))
    for k,q in pred.items():
        assert q.shape==z['holdout_delta'].shape and np.isfinite(q).all()
    pred={k:v[ok] for k,v in pred.items()}
    pred['zero']=np.zeros_like(refs)
    def per_series(e,mask):
        return np.bincount(ids[mask],weights=e[mask],minlength=count)
    def compare(mask,delta):
        n=np.bincount(ids[mask],minlength=count)
        sums=per_series(delta,mask)
        denom=n[draws].sum(1)
        diffs=sums[draws].sum(1)[denom>0]/denom[denom>0]
        return dict(delta=avg(delta[mask]),ci95=np.percentile(diffs,[2.5,97.5]).tolist(),
                    wins=int((sums<0).sum()),ties=int(((sums==0)&(n>0)).sum()),n=int((n>0).sum()))
    for k,q in pred.items():
        err=norm(q-refs)
        errors[k]=err
        mag=norm(q)
        a=move&(mag>.5)
        th=np.degrees(np.arccos(np.clip((q[a]*refs[a]).sum(1)/(mag[a]*length[a]),-1,1)))
        stats[k]=dict(**{label:avg(err[mask]) for label,mask in masks.items()},
                      p50=float(np.median(err[move])),p95=float(np.percentile(err[move],95)),
                      within1=avg(err[move]<=1),drift=avg(mag[~move]),
                      recall=avg(mag[move]>.5),false_motion=avg(mag[~move]>.5),
                      angle_deg=avg(th),angle_n=int(a.sum()))
        per[k]=per_series(err,move)
        if k!='zero':
            kind,mode=k.split('_',1)
            stats[k]['dim']=validation[mode]['dim']
            stats[k]['selected']=validation[mode][kind]['selected']
    effects={}
    for kind in ['linear','mlp']:
        rs=np.stack([errors[kind+'_random_'+str(j)] for j in (1,2,3)])
        other={'random_mean':rs.mean(0),'zero':errors['zero']}
        for name in ['raw_centered','raw_patches','coordinates']:
            other[name]=errors[kind+'_'+name]
        if extra:
            for name in ['initial','layer3','layer6','layer9']:
                other[name]=errors[kind+'_'+name]
        teacher=errors[kind+'_teacher']
        effects[kind]={n:{m:compare(masks[m],teacher-e) for m in ('motion','small','large','still')}
                       for n,e in other.items()}
    effects['mlp_minus_linear']=compare(move,errors['mlp_teacher']-errors['linear_teacher'])
    out=dict(counts={k:int(v.sum()) for k,v in masks.items()},episodes=count,n_total=len(ok),n_valid=len(ids),
             n_active=int(len(np.unique(ids[move]))),n_large=int(len(np.unique(ids[masks['large']]))),
             methods=stats,paired=effects,protocol=config,
             note='差值为 Teacher 减去对照，负值有利于 Teacher。random_mean 是三次随机初始化的逐点误差均值，不做集成预测。静止点误差和预测漂移分开统计。')
    (ROOT/(prefix+'local.json')).write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2))
    with (ROOT/(prefix+'local.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['读出','输入','维数','运动点EPE','小位移EPE','大位移EPE','运动点中位数','运动点P95','误差不超过1像素比例','静止点EPE','静止漂移','运动召回率','虚动率','角度误差_度','有方向的点数','TacCap','XTac'])
        for k,row in stats.items():
            kind,_,name=k.partition('_')
            w.writerow([kind,name,row.get('dim')]+[row.get(a) for a in ('motion','small','large','p50','p95','within1','still','drift','recall','false_motion','angle_deg','angle_n','taccap-g1','xtac-umi-g1')])
    with (ROOT/(prefix+'series.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(per.keys()); w.writerows(zip(*per.values()))
    print(out['counts'],out['n_active'],out['n_large'])
    for k,v in stats.items():print(k,round(v['motion'],4),round(v['large'],4),round(v['still'],4),round(v['false_motion'],4))
    for kind in ['linear','mlp']:
        print(kind,{k:g['motion'] for k,g in effects[kind].items()})

if __name__=='__main__':
    main()
