"""训练完成后，核对最优模型、比较同一批点并单独检查全局表征。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from scratch import Samples, build, evaluate, marker_features, require, sha, write


@torch.no_grad()
def extract(model, data):
    pieces = []
    for i in range(0, data.size, 8):
        indices = np.arange(i, min(i + 8, data.size))
        images, _, ids, xy, _ = data.batch(indices)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.vit.forward_features(images.float() / 255.)
            patches = torch.nn.functional.layer_norm(z["x_norm_patchtokens"], (768,))
        pieces.append(marker_features(patches, ids, xy)[1].cpu().numpy())
    return np.concatenate(pieces)


def main(project, run):
    folder = run / "train"
    old = project / "deformation_20270102"
    sys.path.insert(0, str(old))
    sys.path.insert(0, str(project / "encoder_p0_20270101"))
    import centered
    import summarize_points as stats
    import p0_readout

    cfg = json.loads((folder / "config.json").read_text())
    smoke = json.loads((run / "smoke/config.json").read_text())
    complete = json.loads((folder / "completed.json").read_text())
    trained = json.loads((folder / "trained.json").read_text())
    history = list(map(json.loads, (folder / "epochs.jsonl").read_text().splitlines()))
    updates = list(map(json.loads, (folder / "updates.jsonl").read_text().splitlines()))
    require(cfg["initial"] == smoke["initial"] and cfg["scratch"] and not cfg["pretrained"],
            "初始参数或训练配置不符")
    require(len(history) == len(updates) == cfg["epochs"], "训练记录不完整")
    require(all(len(row["checked"]) == 16 for row in updates), "更新检查缺失")
    require(sha(folder / "best.pt") == trained["weights_sha256"], "检查点摘要不一致")
    state = torch.load(folder / "best.pt", map_location="cpu", mmap=True, weights_only=True)
    winner = min(history, key=lambda r: r["score"])["epoch"]
    require(winner == complete["best_epoch"] == state["epoch"], "选轮不一致")
    model = build(project, cfg["seed"]).eval()
    model.load_state_dict(state["model"], strict=True)
    # 旧 CNN 仅作独立对照，不接入训练或融合模型。
    baseline = centered.load(old / "runs/window32/model.pt", "cuda")
    features, targets = {}, {}
    tables, diffs = [], []
    for tag in ("train", "val", "holdout", "independent"):
        ds = Samples(project, tag)
        with np.load(old / "data" / f"{tag}.npz") as data:
            targets[tag] = data["y"]
        features[tag] = extract(model, ds)
        if tag in ("train", "val"):
            continue
        truth = targets[tag]
        with np.load(folder / f"{tag}.npz") as data:
            pred = {k: data[k] for k in data.files}
        _, fusion, local = evaluate(model, ds, cfg["batch"])
        np.testing.assert_array_equal(pred["fusion"], fusion.cpu().numpy())
        np.testing.assert_array_equal(pred["local"], local.cpu().numpy())
        crops = np.load(old / "data" / f"{tag}_windows.npy", mmap_mode="c")
        baseline.views = 1
        pred["previous_1view"] = centered.predict(baseline, crops)
        pred["previous_8view"] = np.load(old / "runs/window32" / f"{tag}.npy")
        pred["C_MLP"] = np.load(old / "runs/C12" / f"{tag}.npy")
        # 仅在训练和验证部分拟合读出头，测试标签只用于计算指标。
        parts = ["train", "val", tag]
        info, pred["scratch_MLP"] = p0_readout.eval_local(
            [features[t] for t in parts], [targets[t] for t in parts])
        write(folder / f"{tag}_probe.json", info)
        np.savez_compressed(folder / f"{tag}_predictions.npz", **pred)
        groups = ds.ids
        weights = stats.draw_weights(ds.size)
        results = {}
        for key, value in pred.items():
            require(value.shape == truth.shape and np.isfinite(value).all(), "预测形状或数值错误")
            results[key] = stats.evaluate(truth, value, groups, weights)
            row = stats.summary(results[key], 0)
            length = np.linalg.norm(truth, axis=1)
            errors = np.linalg.norm(value - truth, axis=1)
            for name, mask in [("epe_8_12", (length > 8) & (length <= 12)), ("epe_gt12", length > 12)]:
                row[name] = errors[mask].mean() if mask.any() else None
                row["n_" + name] = int(mask.sum())
            row["large_within1"] = float((errors[length > 2] <= 1).mean())
            tables.append(dict(tag=tag, key=key, **row))
            print(tag, key, round(row["large"], 4), round(row["epe_gt12"], 4), flush=True)
        for left, right in [("fusion", "local"), ("fusion", "previous_1view"),
                            ("fusion", "previous_8view"), ("scratch_MLP", "C_MLP")]:
            for row in stats.paired_rows(left, right, ds.size, results[left], results[right]):
                diffs.append(dict(tag=tag, **row))
    stats.write_table(folder / "comparison.csv", tables)
    stats.write_table(folder / "paired.csv", diffs)
    print("重载、选轮及配对复测通过", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    main(args.project.resolve(), args.run.resolve())
