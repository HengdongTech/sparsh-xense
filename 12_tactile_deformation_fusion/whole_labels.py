"""从既定 TacVerse 全任务索引的训练分区解码真实帧，按原规则产生逐点位移监督。"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from collections import defaultdict

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ANCHOR = "ssl-run-20261212-tacverse-2ep"
SPLIT = "fa073c1972bd285cef2c555d4f20c6b22fae8dabeddf1de93a754973dfe215ce"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, text):
    if not ok:
        raise RuntimeError(text)


def write(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def init(project, folder):
    global data, markers, prep, diff, cache, out, common, previous
    import cv2
    cv2.setNumThreads(1)
    sys.path[:0] = [str(project), str(project/"marker_eval_v2_20270101")]
    import train_head_view_ssl_resilient as data
    import markers
    from read_head_view_batch import preprocess_official_43 as prep, compute_diff as diff
    data.ROOT = project.parent/"TacVerse-full"
    cache = np.load(project/ANCHOR/"ssl_pairs_u8.npy", mmap_mode="r")
    out = folder
    # 将原训练标注用于一致性核验，不把验证或测试标签提供给训练。
    with np.load(project/"deformation_20270102/data/train.npz") as z:
        common = {int(s): j for j,s in enumerate(z["slots"])}
        previous = np.split(np.c_[z["xy"],z["y"]], np.cumsum(np.bincount(z["ids"]))[:-1])


def process(job):
    name, video, fps, items = job
    dest = out/(name+".npz")
    slots = np.asarray([i[0] for i in items], dtype=np.int64)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["slots"], slots)
            require(int(z["n"].sum()) == len(z["values"]), "分片损坏")
            return len(slots),len(z["values"]),int(z["checked"]),int(z["old"])
    times = [t for i in items for t in i[1:]]
    frames = data.decode_times(Path(video),times,fps)
    refs = {}
    arrays = []
    checked = old = 0
    for idx,(slot,t0,t1,t2) in enumerate(items):
        if t0 not in refs:
            refs[t0] = markers.detect(prep(frames[t0]))[0]
        b = refs[t0]
        if idx == 0 or idx == len(items)-1 or slot in common:
            arr = np.concatenate([prep(diff(frames[t],frames[t0])) for t in (t2,t1)],axis=2)
            require(np.array_equal(arr.transpose(2,0,1),cache[slot]),f"输入和缓存不符 {slot}")
            checked += 1
        if len(b):
            end, matched, residual, *_ = markers.track(b, (prep(frames[t1]), prep(frames[t2])))
            valid = matched & (residual <= 6)
            values = np.c_[b[valid], (end-b)[valid]]
        else:
            values = np.empty((0,4))
        if slot in common:
            np.testing.assert_array_equal(values, previous[common[slot]])
            old += 1
        arrays.append(values)
    n = np.asarray([len(a) for a in arrays],dtype=np.int32)
    values = np.concatenate(arrays)
    require(np.isfinite(values).all(),"标签非有限")
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, slots=slots,n=n,values=values,checked=checked,old=old)
    tmp.replace(dest)
    return len(slots),len(values),checked,old


def make_plan(project, folder):
    import pyarrow.parquet as pq
    root = project/ANCHOR
    require(sha(root/"split_manifest.json")==SPLIT,"历史划分摘要变化")
    split = json.loads((root/"split_manifest.json").read_text())["splits"]
    flat = np.concatenate(list(split.values()))
    require(np.array_equal(np.sort(flat),np.arange(501944)),"原始划分有重复或缺少索引")
    train = set(split["train"])
    require(len(train)==401759,"训练分区大小不符")
    groups = defaultdict(list)
    with (root/"pair_index.jsonl").open() as stream:
        for i,line in enumerate(stream):
            if i in train:
                r=json.loads(line)
                require(r["slot"]==i,"原始索引行顺序不符")
                groups[r["dataset"]].append((i,r["episode"],r["side"],r["finger"],r["frame"]))
    require(len(groups)==168 and sum(map(len,groups.values()))==len(train),"任务或帧对覆盖不完整")
    names=sorted(groups)
    rng=np.random.default_rng(20270102)
    rng.shuffle(names)
    jobs=[]
    plan=[]
    for j,ds in enumerate(names):
        dataset = project.parent/"TacVerse-full"/ds
        fps=float(json.loads((dataset/"meta/info.json").read_text())["fps"])
        columns=["episode_index"]
        keys={(side,f):f"observation.images.{side}_tactile_{which}"
              for side in ("left","right") for f,which in enumerate(["left","right"])}
        for k in keys.values():
            columns += ["videos/"+k+"/"+c for c in ("chunk_index","file_index","from_timestamp")]
        table={}
        for file in sorted((dataset/"meta/episodes").rglob("*.parquet")):
            for item in pq.read_table(file,columns=columns,use_threads=False).to_pylist():
                table[item["episode_index"]]=item
        chunks=defaultdict(list)
        for slot,ep,side,finger,t in groups[ds]:
            meta=table[ep]
            key=keys[side,finger]
            prefix="videos/"+key+"/"
            video=dataset/prefix/("chunk-%03d"%meta[prefix+"chunk_index"])/("file-%03d.mp4"%meta[prefix+"file_index"])
            start=float(meta[prefix+"from_timestamp"])
            chunks[str(video)].append((slot,start,start+(t-3)/fps,start+t/fps))
        files=[]
        for k,(video,items) in enumerate(sorted(chunks.items())):
            key=f"{j:03d}_{k:03d}"
            files.append(key)
            jobs.append((key,video,fps,items))
        plan.append(dict(name=ds,files=files,count=len(groups[ds])))
    return jobs,plan


def main(project, folder, workers):
    start=time.monotonic()
    folder.mkdir(exist_ok=True,parents=True)
    lock=(folder/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print("开始核对 168 个任务",time.ctime(),flush=True)
    jobs,plan=make_plan(project,folder)
    spec=dict(split=SPLIT,index=sha(project/ANCHOR/"pair_index.jsonl"),
              tracker=sha(project/"marker_eval_v2_20270101/markers.py"),tasks=plan,video_count=len(jobs))
    dest=folder/"plan.json"
    if dest.exists():
        require(json.loads(dest.read_text())==spec,"原计划发生变化，不能在此目录继续")
    else:write(dest,spec)
    print("已锁定",len(jobs),"个视频",time.ctime(),flush=True)
    done=pairs=points=checks=olds=0
    failed=[]
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
            initializer=init,initargs=(project,folder)) as pool:
        futures={pool.submit(process,job):job[0] for job in jobs}
        for task in concurrent.futures.as_completed(futures):
            try:
                n,v,c,b=task.result()
            except Exception as e:
                failed.append([futures[task],repr(e)[:500]])
                print("标注失败",failed[-1],flush=True)
                write(folder/"problems.json",failed)
                continue
            pairs+=n;points+=v;checks+=c;olds+=b;done+=1
            if done==1 or done%10==0 or done==len(jobs):
                elapsed=time.monotonic()-start
                state=dict(videos=done,total_videos=len(jobs),pairs=pairs,valid=points,checked=checks,
                           matched_previous=olds,failed=len(failed),elapsed=round(elapsed,2),time=time.ctime())
                write(folder/"progress.json",state)
                if done==1 or done%50==0:print(state,flush=True)
    require(not failed and pairs==401759 and olds==2048 and done==len(jobs),"标注不完整，检查日志后按原计划恢复")
    write(folder/"completed.json",state)
    print("完整标注通过",state,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=10)
    a=parser.parse_args()
    main(a.project.resolve(),a.out.resolve(),a.workers)
