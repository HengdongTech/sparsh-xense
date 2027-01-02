"""固定分层抽样，顺序打包抽中的六通道像素，避免十轮反复随机读机械盘。"""
from pathlib import Path
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import hashlib
import time
import numpy as np
from whole_labels import ANCHOR, SPLIT, require, sha, write

SEED=20270102
CHUNK=256
SHAPE=(6,320,240)


def sample(groups):
    """按最大余数分配分层配额，逐任务无放回均匀抽样，完全不访问标签。"""
    rng=np.random.default_rng(SEED)
    keys=sorted(groups)
    counts=np.array([len(groups[k]) for k in keys])
    target=int(round(counts.sum()/10))
    quota=counts//10
    tie=rng.random(len(keys))
    order=np.lexsort((tie,-(counts%10)))
    quota[order[:target-int(quota.sum())]]+=1
    slots=[]
    meta=[]
    for k,n,number in zip(keys,counts,quota):
        chosen=rng.choice(groups[k],int(number),replace=False)
        slots.extend(map(int,chosen))
        meta.append(dict(task=k,total=int(n),sample=int(number)))
    return np.array(sorted(slots),dtype=np.int64),meta


def lock_selection(project,folder):
    root=project/ANCHOR
    require(sha(root/"split_manifest.json")==SPLIT,"训练划分变化")
    split=json.loads((root/"split_manifest.json").read_text())["splits"]
    allowed=set(split["train"])
    require(len(allowed)==401759 and not allowed.intersection(split["val"]+split["test"]),"划分交叉")
    groups=defaultdict(list)
    with (root/"pair_index.jsonl").open() as f:
        for slot,line in enumerate(f):
            if slot in allowed:
                item=json.loads(line)
                require(item["slot"]==slot,"索引行号错误")
                groups[item["dataset"]].append(slot)
    ids,meta=sample(groups)
    require(len(groups)==168 and len(ids)==len(set(ids))==40176 and set(ids)<=allowed,"抽样检查失败")
    require(all(r["sample"]>0 for r in meta),"缺少任务")
    contract=dict(seed=SEED,total=len(allowed),size=len(ids),tasks=meta,split=SPLIT,
                  index=sha(root/"pair_index.jsonl"),slots=hashlib.sha256(ids.tobytes()).hexdigest())
    if (folder/"sample.json").exists():
        require(json.loads((folder/"sample.json").read_text())==contract,"抽样参数不同")
        np.testing.assert_array_equal(ids,np.load(folder/"slots.npy"))
    else:
        np.save(folder/"slots.npy",ids)
        write(folder/"sample.json",contract)
    return ids


def run(project,folder):
    from compression import zstd
    folder.mkdir(exist_ok=True)
    lock=(folder/"sampling.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ids=lock_selection(project,folder)
    print(time.ctime(),"已锁定",len(ids),"对，168 个任务",flush=True)
    dest=folder/"pixels"
    dest.mkdir(exist_ok=True)
    src=project/ANCHOR/"ssl_pairs_u8.npy"
    a=np.load(src,mmap_mode="r")
    require(a.shape==(501944,*SHAPE) and a.dtype==np.uint8,"缓存不匹配")
    file=os.open(src,os.O_RDONLY)
    width=int(np.prod(SHAPE))
    def read_block(i):
        block=ids[i:i+CHUNK]
        path=dest/f"{i:05}.zst"
        if not path.exists():
            buf=np.empty((len(block),*SHAPE),dtype=np.uint8)
            for n,slot in enumerate(block):
                got=os.preadv(file,[buf[n]],int(a.offset+width*slot))
                require(got==width,"缓存读取不完整")
            data=zstd.compress(memoryview(buf).cast("B"),level=1)
            tmp=path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            require(zstd.decompress(data)==buf.tobytes(),"压缩回读错误")
        else:
            require(len(zstd.decompress(path.read_bytes()))==len(block)*width,"压缩分块损坏")
        return dict(start=i,size=len(block),sha256=sha(path))
    start=time.monotonic()
    manifest=[]
    with ThreadPoolExecutor(4) as pool:
        for item in pool.map(read_block,range(0,len(ids),CHUNK)):
            manifest.append(item)
            done=item['start']+item['size']
            info=dict(pairs=done,seconds=time.monotonic()-start,time=time.ctime())
            write(folder/"sample_progress.json",info)
            if len(manifest)%10==0 or len(manifest)==1:print(info,flush=True)
    os.close(file)
    write(folder/"pixels.json",manifest)
    print("像素分块完成",time.ctime(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    run(a.project.resolve(),a.out.resolve())
