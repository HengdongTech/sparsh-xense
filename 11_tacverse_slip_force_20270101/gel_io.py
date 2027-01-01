"""只读取已通过公开 LFS 摘要校验的数据。限制反序列化类型。"""
from pathlib import Path
import pickle, hashlib, json, numpy as np
import cv2

ROOT=Path(__file__).resolve().parent
class Restricted(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('numpy','numpy.core.multiarray','numpy._core.multiarray'):
            if name in ('dtype','ndarray'):
                return getattr(np,name)
            if name in ('_reconstruct','scalar'):
                return getattr(np._core.multiarray,name)
        if module=='collections' and name=='OrderedDict':
            from collections import OrderedDict
            return OrderedDict
        raise ValueError((module,name))

def read(name):
    expected=json.loads((ROOT/'source_files.json').read_text())[name]
    with (ROOT/'gel'/name).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected['sha256']
        f.seek(0)
        return Restricted(f).load()

def decode(frame):
    im=cv2.imdecode(np.frombuffer(frame,dtype=np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)

if __name__=='__main__':
    for path in sorted((ROOT/'gel').glob('*/*/dataset_slip_forces.pkl')):
        name=str(path.relative_to(ROOT/'gel'))
        d=read(name)
        c=np.asarray(d['in_contact'])
        traj=d['trajectories']
        a=next(iter(traj.values()))
        print(name,len(c),np.unique(c,return_counts=True),len(traj),list(a.keys()))
        print({k:(np.shape(v),str(v)[:80]) for k,v in a.items() if k in ('indexes','forces','slip_label')})
        index=np.concatenate([v['indexes'] for v in traj.values()])
        f=np.concatenate([v['forces'] for v in traj.values()])
        slip=np.concatenate([v['slip_label'] for v in traj.values()])
        print('标签',len(index),len(set(index)),np.unique(slip,return_counts=True),'轨迹内接触比例',np.mean(c[index]),'首个空帧',np.flatnonzero(c==0)[:1],'力',np.round(np.percentile(f,[0,50,100],axis=0),3).tolist())
        img=path.parent/'dataset_gelsight_00.pkl'
        if img.is_file():
            frames=read(str(img.relative_to(ROOT/'gel')))
            print('分片',len(frames),decode(frames[0]).shape)
