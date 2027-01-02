"""核对固定分层样本，并从原训练视频分片中提取每个有效黑点的起点和参考位移。"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    temp=path.with_suffix(".part")
    temp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))
    temp.replace(path)


def prepare(project):
    source=project/'tenpct-fusion-20270102'
    labels=project/'whole-fusion-20270102/labels'
    base=project/'ssl-run-20261212-tacverse-2ep'
    data=project/'deformation_20270102/data'
    slots=np.load(source/'slots.npy')
    cfg=read(source/'train/config.json')
    check(len(slots)==40176 and np.all(np.diff(slots)>0) and
          hashlib.sha256(slots).hexdigest()==cfg['slots']=='b3e5e3fb097cdbd39e38b787bdb2a2ae5209bc0729fbab91de21822eabbc2a32','抽样与原来不同')
    check(sha(source/'pixels.json')==cfg['pixels']=='e1faa5e72471b2913403484619a9d7902079bc3b55db38ae875c095a00c84041','像素索引不一致')
    split=read(base/'split_manifest.json')['splits']
    check(set(slots)<=set(split['train']) and not set(slots).intersection(split['val']+split['test']),'训练划分错误')
    audit=read(source/'split_audit.json')
    check(not any(audit['overlaps'].values()),'采集序列交叉')
    hold={}
    for tag in ('val','holdout','independent'):
        with np.load(data/(tag+'.npz')) as z:
            ids=z['slots']
            check(not set(slots).intersection(ids) and hashlib.sha256(ids.astype(np.int64)).hexdigest()==read(data/(tag+'.json'))['slots_digest'],'评估划分错误')
            hold[tag]=len(ids)
    print('已核查训练划分和评估帧编号',time.ctime(),flush=True)
    pieces=[None]*len(slots)
    by_id={int(slot):i for i,slot in enumerate(slots)}
    plan=read(labels/'plan.json')
    check(plan['tracker']==cfg['targets']['tracker'] and read(labels/'completed.json')['failed']==0,'原始标注错误')
    for task in plan['tasks']:
        for name in task['files']:
            with np.load(labels/(name+'.npz')) as z:
                indices=z['slots']
                take=[(i,by_id[s]) for i,s in enumerate(indices) if s in by_id]
                if not take:
                    continue
                bounds=np.r_[0,z['n'].cumsum()]
                values=z['values']
                check(len(bounds)==len(indices)+1 and bounds[-1]==len(values),'分片大小错误')
                for i,j in take:
                    check(pieces[j] is None,'重复标注')
                    pieces[j]=values[bounds[i]:bounds[i+1]].copy()
    check(all(x is not None and len(x)>0 for x in pieces),'缺少训练标签')
    n=np.array([len(x) for x in pieces],dtype=np.int64)
    values=np.concatenate(pieces)
    check(hashlib.sha256(n).hexdigest()==cfg['targets']['counts'] and
          hashlib.sha256(values).hexdigest()==cfg['targets']['values'],'逐点标注不一致')
    dest=ROOT/'targets.npz'
    with (ROOT/'targets.tmp').open('wb') as f:
        np.savez(f,slots=slots,n=n,values=values)
    (ROOT/'targets.tmp').replace(dest)
    radius=np.linalg.norm(values[:,2:].astype(np.float32),axis=1)
    report=dict(slots=cfg['slots'],pixels=cfg['pixels'],targets=sha(dest),pairs=len(slots),tasks=len(plan['tasks']),
                split=audit,panels=hold,points=len(values),counts={str(k):int((radius>k).sum()) for k in (.5,2,4,8,12)})
    write(ROOT/'data.json',report)
    print('原样本与逐点核验通过',report,flush=True)


if __name__=='__main__':
    prepare(Path(sys.argv[1]).resolve())
