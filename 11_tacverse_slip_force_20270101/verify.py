"""无需模型即可检查逐轨迹计数、误差累加和及 SDK 力读数。"""
from pathlib import Path
import csv,json
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(fname):
    return json.loads((ROOT/fname).read_text())

def check():
    m=read('results.json')
    assert m['duplicates']==[0,0,0]
    z=dict(np.load(ROOT/'trace_stats.npz'))
    assert len(z['trajectory'])==len(set(z['trajectory']))==m['counts']['test']['traces']
    for tag,v in m['results'].items():
        mask=z['trajectory']>=0 if tag=='test' else z['trajectory']//10000==int(tag[-1])
        def total(k):
            return z[k][mask].sum()
        n=total('n');p=total('positive')
        for k,g in v['slip'].items():
            tp=total(k+'_slip_tp');fp=total(k+'_slip_fp')
            tn=n-p-fp;fn=p-tp
            assert [tp,tn,fp,fn]==[g[u] for u in ('tp','tn','fp','fn')]
            np.testing.assert_allclose([g['f1'],g['balanced_accuracy']],[2*tp/(2*tp+fp+fn),.5*(tp/p+tn/(n-p))],rtol=1e-8)
        for k,g in v['force'].items():
            np.testing.assert_allclose([g['vector_mae'],g['norm_mae'],g['mae'][2]],
                  [total(k+'_force_'+u)/n for u in ('vector','norm','normal')],rtol=1e-8)
        print(tag,'复核通过',int(n),'个帧对',int(p),'个滑移正例')
    sdk=read('sdk_summary.json')
    with (ROOT/'sdk_predictions.csv').open() as f:
        r=list(csv.DictReader(f))
    assert len(r)==len(set((s['dataset'],s['episode']) for s in r))
    def vector(prefix):
        return np.array([[float(s[prefix+x]) for x in ('fx','fy','fz')] for s in r])
    y=vector('')
    norm=lambda a:np.linalg.norm(a,axis=1)
    for tag,flag in [('all',np.ones(len(y),bool)),('high25',norm(y)>sdk['thresholds']['p75'])]:
        for key,row in sdk['stats'][tag].items():
            a=y[flag]; b=vector(key+'_')[flag]
            err=a-b
            np.testing.assert_allclose(row['mae_xyz'],np.abs(err).mean(0))
            np.testing.assert_allclose(row['r2_xyz'],1-np.sum(err**2,axis=0)/np.sum((a-a.mean(0))**2,axis=0))
            np.testing.assert_allclose(row['vector_error'],norm(err).mean())
    print('TacVerse SDK 标签复核通过',len(r),'条采集序列')
if __name__=='__main__':
    check()
