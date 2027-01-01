"""离线复算逐序列位移误差、成对自助法区间和全局判别结果。"""
from pathlib import Path
from csv import DictReader
import json
import numpy as np
from global_probe import auc

root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text())
def rows(name):
    with (root/name).open(encoding='utf8') as f:
        return list(DictReader(f))
def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-9)

def check():
    hold=read('holdout.json')
    assert len(hold)==len({(r['dataset'],r['episode']) for r in hold})==384
    assert not any(read('split_check.json')['overlap'].values())
    data=rows('all_series.csv')
    assert len(data)==len(hold)
    col=lambda k:np.array([float(r[k]) for r in data])
    counts=col('motion')
    d=read('all_local.json')
    assert counts.sum()==d['counts']['motion'] and col('n_valid').sum()==d['n_valid']
    assert int(sum(counts>0))==d['n_active']
    draws=np.random.default_rng(20270103).integers(0,len(data),(5000,len(data)))
    den=counts[draws].sum(1)
    for k,v in d['methods'].items():
        close(col(k).sum()/counts.sum(),v['motion'])
    for kind in ['linear','mlp']:
        rand=np.mean([col(kind+'_random_'+str(i)) for i in (1,2,3)],axis=0)
        for k,baseline in d['paired'][kind].items():
            alt=rand if k=='random_mean' else col('zero' if k=='zero' else kind+'_'+k)
            delta=col(kind+'_teacher')-alt
            close(delta.sum()/counts.sum(),baseline['motion']['delta'])
            close(np.percentile(delta[draws].sum(1)/den,[2.5,97.5]),baseline['motion']['ci95'])
    print('位移均值与区间通过',len(data),int(counts.sum()))
    scores={}
    for file,results in [('global_scores.csv','global.json'),('extra_scores.csv','extra_global.json')]:
        data=rows(file)
        assert len(data)==len(hold)
        close(col('motion_fraction'),counts/col_series_valid())
        y=col('label').astype(bool)
        assert np.array_equal(y,col('motion_fraction')>=.05)
        for k,v in read(results)['results'].items():
            s=col('score_'+k)
            p=s>=v['threshold']
            close(auc(y,s),v['holdout']['auc'])
            close(.5*(p[y].mean()+1-p[~y].mean()),v['holdout']['balanced_accuracy'])
            scores[k]=s
    print('全局运动 AUC 与平衡准确率通过',int(y.sum()),int((~y).sum()))
    # 使用同一组序列抽样，直接给出两种方法 AUC 差异的区间。
    positive=np.where(y)[0]
    negative=np.where(~y)[0]
    rng=np.random.default_rng(20270103)
    idx=np.concatenate([rng.choice(positive,(5000,len(positive))),rng.choice(negative,(5000,len(negative)))],1)
    ranks={}
    for k in ['teacher_avg','initial_avg','teacher_reg','initial_reg','abs_mean','random_1_avg','random_2_avg','random_3_avg']:
        s=scores[k]
        ranks[k]=np.concatenate([auc(y[a[0]],s[a]) for a in np.array_split(idx,25)])
    ranks['random_avg']=np.mean([ranks['random_'+str(i)+'_avg'] for i in [1,2,3]],0)
    out={}
    for a,b in [('teacher_avg','initial_avg'),('teacher_avg','teacher_reg'),('teacher_reg','initial_reg'),
                ('teacher_avg','random_avg'),('teacher_avg','abs_mean')]:
        out[a+'__'+b]=np.percentile(ranks[a]-ranks[b],[2.5,97.5]).tolist()
    print('配对 AUC 差异区间',out)
    if (root/'auc_delta.json').exists():
        saved=read('auc_delta.json')
        for key in out:
            close(out[key],saved[key])
    else:
        (root/'auc_delta.json').write_text(json.dumps(out,indent=2))

def col_series_valid():
    return np.array([float(r['n_valid']) for r in rows('all_series.csv')])

if __name__=='__main__':
    check()
