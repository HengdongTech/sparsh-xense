"""从留存权重独立重放测试帧，核对漏报、误报与原始力向量的对应关系。"""
from pathlib import Path
import json
import numpy as np
from torch import nn
import torch
from gel_io import read
D=Path(__file__).resolve().parent
def main():
    z=dict(np.load(D/'predictions.npz'))
    y=z['info']
    which=z['batches']
    selected=json.loads((D/'selection.json').read_text())
    weights=torch.load(D/'probe_weights.pt',weights_only=True,map_location='cpu')
    checks={}
    for b in [5,6]:
        targets=read(f'sphere/batch_{b}/dataset_slip_forces.pkl')['trajectories']
        matched=0
        for j,rec in enumerate(targets.values()):
            ix=np.where(y[:,2]==b*10000+j)[0]
            assert np.array_equal(y[ix,0],np.asarray(rec['indexes'])[5:])
            assert np.array_equal(y[ix,1],np.asarray(rec['indexes'])[:-5])
            assert np.array_equal(y[ix,4],np.asarray(rec['slip_label'])[5:])
            np.testing.assert_array_equal(y[ix,5:],np.asarray(rec['forces'])[5:])
            matched+=len(ix)
        assert matched==sum(which==b)
        checks[str(b)]=matched
    for name in ('initial','teacher','random','teacher3','energy','teacher_reg','initial_reg','grid'):
        values=[]
        for b in [5,6]:
            for path in sorted((D/'encoded').glob(f'b{b}_*.npz')):
                with np.load(path) as f:
                    values.append(f[name])
        x=torch.from_numpy(np.concatenate(values)).double()
        x=((x-weights[name]['mu'])/weights[name]['scale']).float()
        for kind in ('linear','mlp'):
            for task in ('slip','force'):
                key=f'{kind}_{name}_{task}'
                if kind=='linear':
                    coef,inter=weights[key]
                    p=x.double()@coef+inter
                else:
                    model=nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Dropout(.1),
                             nn.Linear(128,64),nn.GELU(),nn.Linear(64,1 if task=='slip' else 3))
                    model.load_state_dict(weights[key])
                    with torch.no_grad():
                        p=model.eval()(x)
                p=p.numpy().squeeze()
                ref=z[key]
                diff=np.abs(p-ref)
                np.testing.assert_allclose(p,ref,atol=1e-4,rtol=5e-4)
                if task=='slip':
                    tau=selected[kind+'_'+name]['slip']['threshold']
                    assert np.array_equal(p>=tau,ref>=tau)
                checks[key]=float(diff.max())
    (D/'replay_check.json').write_text(json.dumps(checks,indent=2))
    print('全部测试样本、帧对应、32 个读出模型复核通过',checks['5'],checks['6'])
if __name__=='__main__':
    main()
