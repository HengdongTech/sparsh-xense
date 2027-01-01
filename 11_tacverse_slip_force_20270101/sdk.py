"""在 holdon2 的独立目录评估冻结特征对 TacVerse 图像衍生 SDK 合力的拟合。"""
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
import time

for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '2'
import numpy as np
from scipy.linalg import svd
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
SRC = BASE / 'teacher_repr_20270101'
DATA = BASE.parent / 'TacVerse-full'
SPLITS = ('train', 'val', 'holdout')
GRID = np.logspace(-6, 3, 10)
SEED = 20270103
FEATS = ('teacher_avg','teacher_reg','initial_avg','initial_reg',
         'random_1_avg','random_2_avg','random_3_avg','raw_patches_grid','abs_mean','layer3_avg')
begin = time.monotonic()

def log(*args):
    print(round(time.monotonic()-begin,2), *args, flush=True)

def stream(r):
    assert r['side'] in ('left','right') and r['finger'] in (0,1)
    return r['side']+'_tactile_'+('left','right')[r['finger']]

def metadata(ds, rows):
    # 按官方回合索引定位分片，用帧号与数据集全局索引双重核对匹配。
    prefix = DATA/ds
    info = json.loads((prefix/'meta/info.json').read_text())
    keys = sorted(set(map(stream,rows)))
    channels = {k:'observation.tactile.'+k+'.force_resultant' for k in keys}
    configs = []
    for k,c in channels.items():
        f = info['features'][c]
        cfg=f['info']
        assert f['shape']==[6] and list(map(str.lower,f['names'][:3]))==['fx','fy','fz']
        assert cfg['tactile.derived_from']=='observation.images.'+k,(ds,k)
        configs.append(tuple(cfg.get('tactile.'+item,'') for item in ['sensor_type','sdk_version','orientation','reference']))
    cols = ['episode_index','length','dataset_from_index','data/chunk_index','data/file_index']
    ref = {k:'tactile/'+k+'/reference_frame_index' for k in keys}
    table={}
    for fn in sorted((prefix/'meta/episodes').glob('*/*.parquet')):
        tab=pq.ParquetFile(fn).read(columns=cols+list(ref.values()),use_threads=False)
        for entry in tab.to_pylist():
            assert entry['episode_index'] not in table
            table[entry['episode_index']]=entry
    files=defaultdict(list)
    for r in rows:
        ep=table[r['episode']]
        assert 0<=r['frame']<ep['length']
        path=prefix/'data'/('chunk-%03d'%ep['data/chunk_index'])/('file-%03d.parquet'%ep['data/file_index'])
        r['sdk_ref']=ep.get(ref[stream(r)])
        r['global']=int(ep['dataset_from_index'])+r['frame']
        files[path].append(r)
    for name,group in files.items():
        pf=pq.ParquetFile(name,memory_map=True)
        origin=pf.read_row_group(0,columns=['index'],use_threads=False)['index'][0].as_py()
        bins=defaultdict(list)
        n0=pf.metadata.row_group(0).num_rows
        # 每个分片通常按固定行数分组，末组可更短。
        assert (pf.num_row_groups-1)*n0+pf.metadata.row_group(pf.num_row_groups-1).num_rows==pf.metadata.num_rows
        for r in group:
            n=r['global']-origin
            assert 0<=n<pf.metadata.num_rows
            bins[n//n0].append((n%n0,r))
        for bi,pairs in bins.items():
            labels=sorted(set(channels[stream(r)] for j,r in pairs))
            t=pf.read_row_group(bi,columns=['index','episode_index','frame_index','timestamp']+labels,use_threads=False)
            for j,r in pairs:
                for col,key in [('episode_index','episode'),('frame_index','frame'),('index','global')]:
                    assert t[col][j].as_py()==r[key],(name,j,col,r)
                f=t[channels[stream(r)]][j].as_py()
                assert f is not None and len(f)==6 and np.isfinite(f[:3]).all()
                r['vector']=f[:3]
                r['ts']=float(t['timestamp'][j].as_py())
                r['frame_time_gap']=abs(r['ts']*info['fps']-r['frame'])
    return configs

def read_targets():
    src=json.loads((BASE/'marker_study_20270101/manifest.json').read_text())
    rows={s:src[s] for s in SPLITS[:2]}
    rows['holdout']=json.loads((SRC/'holdout.json').read_text())
    assert list(map(len,rows.values()))==[2048,448,384]
    groups=defaultdict(list)
    episodes={}
    for s,rs in rows.items():
        for i,r in enumerate(rs):
            assert r['id']==i and r['tag']==s
            groups[r['dataset']].append(r)
        episodes[s]={(r['dataset'],r['episode']) for r in rs}
    assert len(episodes['holdout'])==384
    assert all(not episodes[a]&episodes[b] for a in rows for b in rows if a<b)
    configs=Counter()
    with ThreadPoolExecutor(4) as pool:
        for i,cs in enumerate(pool.map(lambda a:metadata(*a),groups.items())):
            configs.update(cs)
            if (i+1)%25==0:log('已核对任务',i+1,len(groups))
    log('已匹配全部样本',len(groups),configs)
    return rows, {' / '.join(str(x) for x in k):v for k,v in configs.items()}

def mag(y):
    return np.linalg.norm(y,axis=1)

def sample_info(y):
    m=mag(y)
    return dict(n=len(y),zero=int((m==0).sum()),below_001=int((m<.01).sum()),
                below_01=int((m<.1).sum()),min=float(m.min()),p25=float(np.quantile(m,.25)),
                median=float(np.median(m)),p75=float(np.quantile(m,.75)),
                p95=float(np.quantile(m,.95)),p99=float(np.quantile(m,.99)),max=float(m.max()))

def ridge(x,y,v,z,t):
    # 各分量共享同一个正则强度。只按训练集统计进行中心化和缩放。
    center=x.mean(0)
    scale=x.std(0)
    scale[scale<1e-12]=1.
    x=(x-center)/scale
    v=(v-center)/scale
    t=(t-center)/scale
    offset=y.mean(0)
    u,d,vt=svd(x,full_matrices=False,check_finite=False)
    target=u.T@(y-offset)
    losses=[]
    for lam in GRID:
        coeff=vt.T@((d/(d*d+len(y)*lam))[:,None]*target)
        losses.append(float(mag(v@coeff+offset-z).mean()))
    k=int(np.argmin(losses))
    coeff=vt.T@((d/(d*d+len(y)*GRID[k]))[:,None]*target)
    return t@coeff+offset,dict(lambda_=float(GRID[k]),val_vector_error=losses[k],val_grid=losses)

def compute_stats(y,p):
    if not len(y):
        return dict(n=0)
    delta=y-p
    e=mag(delta)
    ss=((y-y.mean(0))**2).sum(0)
    r2=[float(1-a/b) if b>0 else None for a,b in zip((delta**2).sum(0),ss)]
    return dict(n=len(y),mae_xyz=np.abs(delta).mean(0).tolist(),r2_xyz=r2,vector_error=float(e.mean()),
                vector_median=float(np.median(e)),vector_p95=float(np.quantile(e,.95)),
                magnitude_mae=float(np.abs(mag(y)-mag(p)).mean()),predicted_magnitude_mean=float(mag(p).mean()),
                target_magnitude_mean=float(mag(y).mean()))

def main():
    rows,configs=read_targets()
    y,v,t=[np.array([r['vector'] for r in rows[s]],dtype=float) for s in SPLITS]
    info={k:sample_info(q) for k,q in zip(SPLITS,[y,v,t])}
    log('标签分布',info)
    np.savez_compressed(OUT/'sdk_targets.npz',train=y,val=v,holdout=t)
    ref={k:dict(missing=sum(r['sdk_ref'] is None for r in a),
                nonzero=sum(r['sdk_ref'] not in (None,0) for r in a),
                after_frame=sum(r['sdk_ref'] is not None and r['sdk_ref']>r['frame'] for r in a),
                max_time_gap_frames=max(r['frame_time_gap'] for r in a)) for k,a in rows.items()}
    preds={'zero':np.zeros_like(t),'mean':np.broadcast_to(y.mean(0),t.shape),'median':np.broadcast_to(np.median(y,0),t.shape)}
    fit={}
    with np.load(SRC/'features_global.npz') as original,np.load(SRC/'extra_global.npz') as other:
        for mode in FEATS:
            data=original if 'train_'+mode in original else other
            train,val,test=[np.asarray(data[s+'_'+mode],dtype=float) for s in SPLITS]
            assert all(len(x)==len(a) and np.isfinite(x).all() for x,a in zip([train,val,test],[y,v,t]))
            preds[mode],fit[mode]=ridge(train,y,val,v,test)
            log('完成模型',mode,fit[mode]['lambda_'])
    # 只用训练集分位数设定分析子组。完整测试集始终保留极值。
    thresholds={k:float(np.quantile(mag(y),q)) for k,q in [('p50',.5),('p75',.75),('p95',.95),('p99',.99)]}
    masks={'all':np.ones(len(t),bool),'low50':mag(t)<=thresholds['p50'],'high25':mag(t)>thresholds['p75'],
           'high5':mag(t)>thresholds['p95'],'below99':mag(t)<=thresholds['p99'],
           'ref_zero':np.array([r['sdk_ref']==0 for r in rows['holdout']]),
           'xtac':np.array([r['dataset'].startswith('xtac') for r in rows['holdout']])}
    masks['taccap']=~masks['xtac']
    report={k:{m:compute_stats(t[mask],p[mask]) for m,p in preds.items()} for k,mask in masks.items()}
    paired={}
    for k in ['all','high25','below99']:
        mask=masks[k]
        n=int(mask.sum())
        if not n:continue
        ids=np.random.default_rng(SEED).integers(0,n,size=(5000,n))
        e={m:mag(t[mask]-p[mask]) for m,p in preds.items()}
        e['random_mean']=np.mean([e[f'random_{i}_avg'] for i in range(1,4)],0)
        paired[k]={}
        for m in ('zero','mean','median','initial_avg','teacher_reg','raw_patches_grid','abs_mean','random_mean','layer3_avg'):
            diff=e['teacher_avg']-e[m]
            paired[k][m]=dict(delta=float(diff.mean()),ci95=np.quantile(diff[ids].mean(1),[.025,.975]).tolist(),
                              wins=int((diff<0).sum()))
    summary=dict(note='目标由同一原始触觉流经 SDK 衍生。采用原始 SDK 数值，未核验牛顿标定。仅预测 fx、fy、fz，不含力矩。未旋转 SDK 数值坐标。回归输入不含力字段。',
        design='按数据集、回合、当前帧号、手侧、手指和数据集索引精确核对。连续帧只取早先锁定的三份清单行，验证集最小平均三维欧氏误差选择岭系数，完整留出数据不裁剪。每条留出序列一帧。',
        units='原始 SDK 单位，分量顺序 fx,fy,fz。vector_error 是向量差的模的均值，magnitude_mae 是两个模长之差的绝对值均值。',
        strata='用训练集目标模长分位数定义，low50 ≤ p50，high25 > p75，high5 > p95，below99 ≤ p99，均不表示已独立判定接触。',
        paired_note='按子组内完整留出序列有放回抽样 5000 次，Teacher 图块平均的向量误差减去基线，随机组取三次误差的均值。',
        configs=configs,alignment=ref,distributions=info,thresholds=thresholds,fit=fit,grid=GRID.tolist(),
        stats=report,paired=paired)
    with (OUT/'sdk_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['id','dataset','episode','frame','slot','channel','sdk_reference_frame','timestamp','fx','fy','fz']+
                        [m+'_'+c for m in preds for c in ['fx','fy','fz']])
        for i,r in enumerate(rows['holdout']):
            vals=[i,r['dataset'],r['episode'],r['frame'],r['slot'],stream(r),r['sdk_ref'],r['ts'],*t[i]]
            writer.writerow(vals+[float(a) for p in preds.values() for a in p[i]])
    (OUT/'sdk_summary.json').write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False))
    for k in ['all','high25','below99']:
        log(k,{m:round(s['vector_error'],4) for m,s in report[k].items() if s['n']})
    log('SDK 评估完成')

if __name__=='__main__':
    main()
