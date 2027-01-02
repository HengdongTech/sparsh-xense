"""核验两次独立训练的选择、归档权重和大位移复算结果。"""
import csv
import math
import hashlib
import json
from pathlib import Path

import torch
import numpy as np
import centered as c

root=Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text())


def verify(folder,seed):
    fit=read(folder/'fit.json')
    audit=read(folder/'audit.json')
    old=read(root/'reference/original_fit.json')
    assert fit['seed']==seed and fit['reload_exact'] and fit['random_init']
    assert not fit['teacher'] and not fit['fusion'] and audit['done']
    for k in ('batch','epochs','peak_lr','selection','sigma_px'):
        assert fit[k]==old[k]
    assert len(fit['curve'])==24 and fit['steps_per_epoch']==700
    assert fit['epoch']==min(fit['curve'],key=lambda h:h['criterion'])['epoch']
    assert fit['views']==min(fit['inference_candidates'],key=lambda h:h['criterion'])['views']
    torch.manual_seed(seed)
    before=c.Centered()
    assert hashlib.sha256(before.stem[0][0].weight.detach().contiguous().numpy()).hexdigest()==fit['init_conv']
    assert hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()==audit['weights']==fit['sha256']
    model=c.load(folder/'model.pt',device='cpu')
    assert model.views==fit['views'] and not torch.equal(model.stem[0][0].weight,before.stem[0][0].weight)
    check=c.predict(model,np.full((2,32,32,6),127,np.uint8))
    assert check.shape==(2,2) and np.isfinite(check).all()
    data={(r['tag'],r['key']):r for r in rows(folder/'comparison.csv')}
    ref={(r['tag'],r['key']):r for r in rows(root/'reference/fusion_comparison.csv')}
    for tag in ('independent','holdout'):
        for key,name in (('fusion','best_8'),('old','baseline'),('joint_local','best_local8')):
            for metric in ('large','motion','epe_gt12','false_motion','epe_gt8','hit1'):
                assert math.isclose(float(data[tag,key][metric]),float(ref[tag,name][metric]),abs_tol=1e-6)
        print(seed,tag,'选轮',fit['epoch'],'视图',fit['views'],'大位移',data[tag,'new']['large'])
    if (folder/'points_large.csv').exists():
        points=rows(folder/'points_large.csv')
        assert len(points)==2066
        for tag in ('independent','holdout'):
            for k in ('new','old','fusion'):
                for threshold,metric in [(2,'large'),(8,'epe_gt8'),(12,'epe_gt12')]:
                    error=[float(r[k+'_epe']) for r in points if r['tag']==tag and float(r['magnitude'])>threshold]
                    assert math.isclose(np.mean(error),float(data[tag,k][metric]),abs_tol=1e-7)
    print('权重已在 CPU 重载，验证选模与历史对照全部通过')


if __name__=='__main__':
    torch.set_num_threads(2)
    verify(root/'run',20270102)
    verify(root/'run_20270103',20270103)
