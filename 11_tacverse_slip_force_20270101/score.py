"""按测试批次及全量计分，按整条接触轨迹配对重抽，保留可离线核验的每条轨迹统计。"""
import json,csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

D=Path(__file__).resolve().parent

def load(k):
    return json.loads((D/k).read_text())

def ratio(x,y):
    return float(x/y) if y>0 else None

def classification(y,score,threshold):
    y=y.astype(bool)
    pred=score>=threshold
    tp,tn,fp,fn=[int(np.sum(a&b)) for a,b in ((y,pred),(~y,~pred),(~y,pred),(y,~pred))]
    n=tp+tn+fp+fn
    p=tp+fn
    recall=tp/p
    spec=tn/(n-p)
    rank=rankdata(score)
    roc=(rank[y].sum()-p*(p+1)/2)/(p*(n-p))
    ix=np.argsort(-score,kind='stable')
    stop=np.r_[np.flatnonzero(np.diff(score[ix])!=0),n-1]
    accum=y[ix].cumsum()[stop]
    ap=float(((accum/(stop+1))*np.diff(np.r_[0,accum])/p).sum())
    return dict(n=n,positives=p,auc=float(roc),ap=ap,balanced_accuracy=(recall+spec)/2,
                accuracy=(tp+tn)/n,f1=ratio(2*tp,2*tp+fp+fn),precision=ratio(tp,tp+fp),
                recall=recall,specificity=spec,tp=tp,tn=tn,fp=fp,fn=fn,threshold=threshold)

def norm(x):
    return np.linalg.norm(x,axis=1)

def regression(y,p):
    e=p-y
    vec=norm(e)
    return dict(n=len(y),mae=np.abs(e).mean(0).tolist(),rmse=np.sqrt(np.mean(e*e,0)).tolist(),
                r2=(1-(e*e).sum(0)/np.square(y-y.mean(0)).sum(0)).tolist(),
                norm_mae=float(np.abs(norm(p)-norm(y)).mean()),vector_mae=float(vec.mean()),
                shear_vector_mae=float(norm(e[:,:2]).mean()),vector_median=float(np.median(vec)),
                vector_p95=float(np.percentile(vec,95)),true_norm_mean=float(norm(y).mean()),
                pred_norm_mean=float(norm(p).mean()))

def main():
    config=load('selection.json')
    z=dict(np.load(D/'predictions.npz'))
    data=z.pop('info')
    batch=z.pop('batches')
    label=data[:,4].astype(bool)
    force=data[:,5:]
    assert np.isfinite(force).all() and np.isfinite(data).all()
    ids,g=np.unique(data[:,2].astype(int),return_inverse=True)
    assert len(ids)==config['splits']['test']['traces'] and set(batch)=={5,6}
    def bins(x):
        return np.bincount(g,weights=x,minlength=len(ids))
    size=bins(np.ones(len(data)))
    stats={'trajectory':ids,'n':size,'positive':bins(label)}
    perbatch={}; paired={}
    for tag,mask in [('test',batch>0),('batch5',batch==5),('batch6',batch==6)]:
        results={'force':{},'slip':{}}
        for key,p in z.items():
            name,task=key.rsplit('_',1)
            assert np.isfinite(p).all()
            if task=='slip':
                t=config[name]['slip']['threshold']
                results[task][name]=classification(label[mask],p[mask],t)
                if tag=='test':
                    yp=p>=t
                    stats[key+'_tp']=bins(label&yp)
                    stats[key+'_fp']=bins(~label&yp)
            else:
                results[task][name]=regression(force[mask],p[mask])
                if tag=='test':
                    stats[key+'_vector']=bins(norm(p-force))
                    stats[key+'_normal']=bins(np.abs(p[:,2]-force[:,2]))
                    stats[key+'_norm']=bins(np.abs(norm(p)-norm(force)))
        perbatch[tag]=results

    # 按采集批次分层并以完整轨迹为重抽单位。区间没有包括不同采集批次间的泛化误差。
    rng=np.random.default_rng(20270104)
    ix=np.column_stack([rng.choice(q,(5000,len(q))) for q in [np.flatnonzero(ids//10000==b) for b in (5,6)]])
    def draw(k):
        return stats[k][ix].sum(1)
    def ci(x):
        return np.percentile(x,[2.5,97.5]).tolist()
    n=draw('n'); pos=draw('positive')
    ba={};vec={};nz={}
    for name,r in perbatch['test']['slip'].items():
        tp=draw(name+'_slip_tp')
        fp=draw(name+'_slip_fp')
        ba[name]=.5*(tp/pos+1-fp/(n-pos))
        r['balanced_ci95']=ci(ba[name])
        r['f1_ci95']=ci(2*tp/(tp+fp+pos))
    for name,r in perbatch['test']['force'].items():
        vec[name]=draw(name+'_force_vector')/n
        nz[name]=draw(name+'_force_normal')/n
        r['vector_ci95']=ci(vec[name]);r['normal_ci95']=ci(nz[name])
    for head in ['linear','mlp']:
        k=head+'_teacher'
        c={}
        for baseline in [head+'_initial',head+'_random',head+'_teacher3',head+'_grid',head+'_energy',head+'_teacher_reg','elapsed','zero','mean']:
            obj={}
            if baseline in ba:
                obj.update(ba_delta=perbatch['test']['slip'][k]['balanced_accuracy']-perbatch['test']['slip'][baseline]['balanced_accuracy'],
                           ba_ci95=ci(ba[k]-ba[baseline]))
            if baseline in vec:
                obj.update(vector_delta=perbatch['test']['force'][k]['vector_mae']-perbatch['test']['force'][baseline]['vector_mae'],
                           vector_ci95=ci(vec[k]-vec[baseline]),normal_ci95=ci(nz[k]-nz[baseline]))
            c[baseline]=obj
        paired[k]=c
    result=dict(results=perbatch,paired=paired,counts=config['splits'],duplicates=config['duplicates'],
                force_units='N',quantiles_xyz=np.percentile(force,[0,5,50,95,100],axis=0).tolist(),
                note='按测试批次分别抽取完整轨迹 5000 次，再按帧汇总。ba_delta 和 vector_delta 为第150轮末层图块均值减对照。')
    (D/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    np.savez_compressed(D/'trace_stats.npz',**stats)
    with (D/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['分组','读出与输入','滑移AUC','平均精确率AP','平衡准确率','精确率','召回率','特异度','F1','TP','FP','FN','TN',
                    'Fx_MAE_N','Fy_MAE_N','Fz_MAE_N','Fx_R2','Fy_R2','Fz_R2','三维向量平均误差_N','切向向量平均误差_N','合力模长MAE_N','三维向量误差P95_N'])
        for group,v in perbatch.items():
            for k in sorted(set(v['slip'])|set(v['force'])):
                s=v['slip'].get(k,{})
                r=v['force'].get(k,{})
                w.writerow([group,k,*[s.get(j) for j in ('auc','ap','balanced_accuracy','precision','recall','specificity','f1','tp','fp','fn','tn')],
                       *r.get('mae',[None]*3),*r.get('r2',[None]*3),*[r.get(j) for j in ('vector_mae','shear_vector_mae','norm_mae','vector_p95')]])
    print(config['splits'])
    print('线性滑移',perbatch['test']['slip']['linear_teacher'])
    print('线性力回归',perbatch['test']['force']['linear_teacher'])
    print('已完成独立测试')
if __name__=='__main__':
    main()
