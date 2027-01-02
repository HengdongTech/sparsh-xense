"""按任务和原始 episode 联合核对训练、选模和两个评估面板的互斥性。"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from whole_labels import ANCHOR, require, write, sha


def verify(project,work):
    root = project/ANCHOR
    sample = json.loads((work/"sample.json").read_text())
    require(sha(root/"pair_index.jsonl")==sample["index"],"原始索引已修改")
    ids = {"train":np.load(work/"slots.npy")}
    for tag in ("val","holdout","independent"):
        with np.load(project/"deformation_20270102"/"data"/(tag+".npz")) as z:
            ids[tag] = z["slots"]
    split = json.loads((root/"split_manifest.json").read_text())["splits"]
    lookup = {}
    keys = {tag:set() for tag in ids}
    for tag,slots in ids.items():
        base = tag if tag in ("train","val") else "test"
        require(set(slots)<=set(split[base]),"存在跨划分输入")
        for slot in slots:
            require(slot not in lookup,"重复使用同一帧对")
            lookup[slot] = tag
    with (root/"pair_index.jsonl").open() as f:
        for slot,line in enumerate(f):
            if slot in lookup:
                row = json.loads(line)
                require(row["slot"]==slot,"原始行号错误")
                keys[lookup.pop(slot)].add((row["dataset"],row["episode"]))
    require(not lookup,"有索引未找到原始记录")
    overlaps = {a+"-"+b:len(keys[a]&keys[b]) for a,b in combinations(keys,2)}
    summary = dict(pairs={t:len(v) for t,v in ids.items()},
                   sequences={t:len(v) for t,v in keys.items()},overlaps=overlaps)
    print(summary,flush=True)
    write(work/"split_audit.json",summary)
    require(not any(overlaps.values()),"发现重复采集序列")
    for tag in ("holdout","independent"):
        require(len(keys[tag])==len(ids[tag]),"配对重抽单位需要调整")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    args = p.parse_args()
    verify(args.project,args.work)
