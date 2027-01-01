"""在报告目录运行 python -B verify.py。校验统计值、原始编号、文件完整性和选型结果。"""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent

def read(k):
    return json.loads((root/k).read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_batch(name,array_path,pairs,methods):
    data=np.load(root/array_path)
    a=data['rows']
    assert len(set(map(tuple,a[:,:2])))==len(a)
    assert np.all(a[:,2]>.5)
    e=dict(zip(data['columns'][3:].tolist(),a[:,3:].T))
    for k,v in e.items():
        stat=methods[k]
        count,score=(stat['matched'],stat['epe']) if 'matched' in stat else (stat['moving']['n'],stat['moving']['epe'])
        assert np.isfinite(v).sum()==count
        np.testing.assert_allclose(np.nanmean(v),score,rtol=1e-11)
    common=np.isfinite(a[:,3:]).all(axis=1)
    for key,mask in [('all',np.ones(len(a),bool)),('large',a[:,2]>2),('common_all',common),('common_large',common&(a[:,2]>2))]:
        for k in e:
            if k=='base':
                continue
            v=pairs[key][k]
            keep=mask&np.isfinite(e[k])&np.isfinite(e['base'])
            assert keep.sum()==v['n']
            np.testing.assert_allclose([e['base'][keep].mean(),e[k][keep].mean(),(e[k]-e['base'])[keep].mean()],
                                       [v['base'],v['other'],v['delta']],rtol=1e-10)
    print(name,'运动点',len(a),'共同编号',int(common.sum()),'运动序列',len(set(a[:,0])))
    return a

def verify_time(path,points):
    d=read(path/'continuous.json')
    assert d['n_seq']==len(np.unique(points[:,0])) and d['sparse']['moving']==len(points)
    for k in ['sparse','full']:
        for m,v in d[k]['methods'].items():
            assert v['n']+v['missed']==d[k]['moving'] and v['missed']==len(v['missed_ids'])
    assert (root/path/'endpoints.npz').is_file()
    if d['n_seq']:
        z=np.load(root/path/'endpoints.npz')
        states=z['states']
        lengths=np.linalg.norm(states[:,:,0,:2]-z['b'][:,None],axis=-1)
        valid=(states[:,:,0,2]>0)&(lengths>.5)
        same=np.linalg.norm(states[:,0,0,:2]-states[:,1,0,:2],axis=1)<1e-6
        ids=valid.all(1)&same&states[:,:,1:,2].all((1,2))
        np.testing.assert_array_equal(np.column_stack([z['ids'],z['pid']])[valid[:,0]],points[:,:2])
        for j,k in enumerate(['sparse','full']):
            common=valid[:,j]&states[:,j,1:,2].all(1)
            for n,m in enumerate(['base','cnn','lowfloat']):
                err=np.linalg.norm(states[:,j,n+1,:2]-states[:,j,0,:2],axis=1)
                for label,keep in [('fixed',ids),('common',common)]:
                    assert d[k][label]['n']==keep.sum()
                    np.testing.assert_allclose(err[keep].mean(),d[k][label][m]['mean'])
        print('连续回放端点通过',d['n_frames'],'帧')

def main():
    scores=read('val_scores.json')['all']
    eligible=[k for k,s in scores.items() if s['epe'] is not None and all(s[x]<=scores['base'][x] for x in ('miss_move','extra'))]
    assert read('selection.json')==dict(eligible=eligible,winner=min(eligible,key=lambda k:scores[k]['epe']))
    h=read('head_curve.json')
    assert h['selected']==min(h['curve'],key=lambda x:x['val_score'])
    assert read('diag_scores.json')['taccap']['rgb']['small']==[222,0,None]
    for k,h in read('run_config.json')['sha256'].items():
        if (root/k).is_file():
            assert h==digest(root/k),k
    assert digest(root/'annotation/context.mp4')=='02b855b8620919721953d37d69facc8c6062654b534a22c0eb61366a77d5e1c0'
    s=read('saturation.json')
    for d in s.values():
        assert d['test']['n']==11741 and d['test']['fp']==230
    for name,dirname,array,res in [('原测试批次',Path('.'),'test_paired.npz',read('paired.json')['test']),
                                   ('新增留出批次',Path('fresh'),'fresh/points.npz',read('fresh/summary.json'))]:
        a=check_batch(name,array,res['pairs'],res['methods'])
        verify_time(dirname,a)
    print('匹配、同点统计、空分组、饱和计数、权重选型及参考视频校验通过')

if __name__=='__main__':
    main()
