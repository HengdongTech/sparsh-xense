"""固定 TacVerse 选出的全局编码器，在原 GelSight 划分复测线性滑移与三轴力读出。"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scratch import build, require, sha, write


def main(project, run):
    out = run / "train"
    cfg = json.loads((out / "config.json").read_text())
    trained = json.loads((out / "trained.json").read_text())
    require(sha(out / "best.pt") == trained["weights_sha256"], "模型摘要不同")
    model = build(project, cfg["seed"]).eval().requires_grad_(False)
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True,
                                     map_location="cpu", mmap=True)["model"])
    old = project / "encoder_p0_20270101"
    sys.path.insert(0, str(old))
    os.chdir(project / "marker_study_20270101")
    import features
    import p0_readout as q

    ys, feats = [], []
    with torch.no_grad():
        for batch, part, labels, ids, pix in features.gel_inputs():
            for j in range(0, len(ids), 48):
                images = np.stack([np.concatenate([pix[t], pix[u]], axis=2)
                                   for t, u in ids[j:j+48]])
                x = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).contiguous().float() / 255
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    patches = model.vit.forward_features(x)["x_norm_patchtokens"]
                    patches = torch.nn.functional.layer_norm(patches, (768,))
                feats.append(patches.float().mean(1).cpu().numpy())
            ys.append(labels)
            print(time.strftime("%T"), "已提取批次", batch, "分片", part, flush=True)
    target, values = np.concatenate(ys), np.concatenate(feats)
    b = target[:, 2].astype(int) // 10000
    masks = [b <= 3, b == 4, b >= 5]
    require([int(m.sum()) for m in masks] == [30798, 11255, 22067], "划分发生变化")
    with np.load(old / "scores/truth_gel.npz") as z:
        np.testing.assert_array_equal(target[b >= 5], z["target"])
    info, slip, force = q.eval_gel([values[m] for m in masks], [target[m, 4:] for m in masks])
    for batch in [5, 6]:
        mask = b[b >= 5] == batch
        info[f"batch{batch}"] = q._gel_stats(target[b == batch, 4:], slip[mask], force[mask],
                                             info["selection"]["slip"]["threshold"])
    np.savez_compressed(out / "gel_predictions.npz", slip=slip, force=force)
    write(out / "gel.json", info)
    print("滑移 F1", info["test"]["slip"]["f1"], "力误差", info["test"]["force"]["vector_mae"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    main(a.project.resolve(), a.run.resolve())
