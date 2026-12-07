#!/usr/bin/env python3
"""Wait until all 14 head-view datasets are on disk, then run Sparsh DINO SSL.

This is a new run. It loads facebook/sparsh-dino-base, not the Colab adapted
student, and it does not continue from step 401. Pair sampling follows
collect_ssl_train_pairs: stride 4, both hands, two fingers, at most 3000 pairs
per dataset, bg_diff against episode frame 0, official_43 geometry.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view")
RUNNER = ROOT / "run_sparsh_xtac_v2_train_20261207.py"
BASE_WEIGHTS = Path("/home/holdon/Projects/Sparsh-当前进度-20261204/01_checkpoints_and_colab_v2/base/dino_vitbase.safetensors")
SPARSH_SRC = ROOT / "sparsh-fee6a05"
OUT = ROOT / "ssl-run-20261207"
FINGERS = {
    "right": (
        "observation.images.right_tactile_left",
        "observation.images.right_tactile_right",
    ),
    "left": (
        "observation.images.left_tactile_left",
        "observation.images.left_tactile_right",
    ),
}
MAX_PAIRS = 3000
STRIDE = 4
SSL_STEPS = 5000


def say(message: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


def dataset_names() -> list[tuple[str, str]]:
    rows = []
    for line in (ROOT / "revisions.tsv").read_text().splitlines():
        if not line.strip():
            continue
        _repo, revision, name = line.split("\t")
        rows.append((name, revision))
    if len(rows) != 14:
        raise SystemExit(f"expected 14 datasets, found {len(rows)}")
    return rows


def completed_names() -> set[str]:
    done = set()
    log_path = ROOT / "download.log"
    if not log_path.exists():
        return done
    for line in log_path.read_text().splitlines():
        if line.startswith("OK "):
            done.add(line.split()[-1])
    return done


def wait_for_downloads() -> list[tuple[str, str]]:
    rows = dataset_names()
    needed = {name for name, _revision in rows}
    while True:
        done = completed_names()
        say(f"downloads {len(done & needed)}/14")
        if needed <= done:
            return rows
        time.sleep(60)


def episode_table(dataset: Path):
    columns = ["episode_index", "length"]
    for keys in FINGERS.values():
        for key in keys:
            columns.extend(
                [
                    f"videos/{key}/chunk_index",
                    f"videos/{key}/file_index",
                    f"videos/{key}/from_timestamp",
                ]
            )
    tables = [pq.read_table(path, columns=columns) for path in sorted((dataset / "meta" / "episodes").rglob("*.parquet"))]
    table = pa.concat_tables(tables)
    return table.sort_by("episode_index")


def plan_dataset(name: str) -> list[dict]:
    info = json.loads((ROOT / name / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    table = episode_table(ROOT / name)
    rows = table.to_pylist()
    n_episodes = len(rows)
    n_areas = 2
    per_ep_cap = max(30, MAX_PAIRS // max(1, n_episodes * 2 * n_areas) + 8)
    planned = []
    for row in rows:
        length = int(row["length"])
        if length < 8:
            continue
        local_times = list(range(3, length, STRIDE))
        if len(local_times) > per_ep_cap:
            picked = np.linspace(0, len(local_times) - 1, per_ep_cap, dtype=int)
            local_times = [local_times[int(i)] for i in picked]
        episode = int(row["episode_index"])
        for side, keys in FINGERS.items():
            for local in local_times:
                for finger, key in enumerate(keys):
                    video = (
                        ROOT
                        / name
                        / "videos"
                        / key
                        / f"chunk-{int(row[f'videos/{key}/chunk_index']):03d}"
                        / f"file-{int(row[f'videos/{key}/file_index']):03d}.mp4"
                    )
                    origin = float(row[f"videos/{key}/from_timestamp"])
                    planned.append(
                        {
                            "dataset": name,
                            "episode": episode,
                            "side": side,
                            "finger": finger,
                            "frame": local,
                            "video": video,
                            "fps": fps,
                            "times": {
                                "background": origin,
                                "previous": origin + (local - 3) / fps,
                                "current": origin + local / fps,
                            },
                        }
                    )
    if len(planned) > MAX_PAIRS:
        chosen = np.linspace(0, len(planned) - 1, MAX_PAIRS, dtype=int)
        planned = [dict(planned[int(i)]) for i in chosen]
    say(f"plan {name}: episodes={n_episodes} pairs={len(planned)} per_ep_cap={per_ep_cap}")
    return planned


def _decode_times_seek(path: Path, times: list[float], fps: float) -> dict[float, np.ndarray]:
    unique = sorted(set(times))
    found: dict[float, np.ndarray] = {}
    container = av.open(str(path))
    stream = container.streams.video[0]
    tolerance = 0.5 / fps
    cursor = 0
    try:
        while cursor < len(unique):
            window = [unique[cursor]]
            nxt = cursor + 1
            while nxt < len(unique) and unique[nxt] - window[0] <= 8.0:
                window.append(unique[nxt])
                nxt += 1
            start = max(0.0, window[0] - 0.05)
            container.seek(int(start / float(stream.time_base)), stream=stream, backward=True, any_frame=False)
            pending = list(window)
            point = 0
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                stamp = float(frame.pts * stream.time_base)
                while point < len(pending) and stamp > pending[point] + tolerance:
                    point += 1
                if point >= len(pending):
                    break
                if abs(stamp - pending[point]) <= tolerance and pending[point] not in found:
                    found[pending[point]] = frame.to_ndarray(format="rgb24")
                    point += 1
                if stamp > window[-1] + tolerance:
                    break
            cursor = nxt
    finally:
        container.close()
    missing = [stamp for stamp in unique if stamp not in found]
    if missing:
        raise RuntimeError(f"{path} missed {len(missing)} frames, first {missing[0]:.3f}")
    return found


def decode_times(path: Path, times: list[float], fps: float) -> dict[float, np.ndarray]:
    """优先随机跳转；失败后重新打开文件顺序解码，必须取齐所有目标帧。"""
    try:
        return _decode_times_seek(path, times, fps)
    except (av.error.FFmpegError, RuntimeError) as error:
        say(f"随机跳转解码失败，改用顺序解码：{path}，原因={type(error).__name__}")

    unique = sorted(set(times))
    found: dict[float, np.ndarray] = {}
    tolerance = 0.5 / fps
    cursor = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            stamp = float(frame.pts * stream.time_base)
            while cursor < len(unique) and stamp > unique[cursor] + tolerance:
                cursor += 1
            if cursor >= len(unique):
                break
            if abs(stamp - unique[cursor]) <= tolerance:
                array = frame.to_ndarray(format="rgb24")
                # 浮点数极小差异产生的同帧时间戳可以共享同一个解码结果。
                while cursor < len(unique) and abs(stamp - unique[cursor]) <= tolerance:
                    found[unique[cursor]] = array
                    cursor += 1
    missing = [stamp for stamp in unique if stamp not in found]
    if missing:
        raise RuntimeError(f"顺序解码仍缺少 {len(missing)} 帧：{path}，首个时间戳={missing[0]:.6f}")
    say(f"顺序解码通过：{path}，全部 {len(found)} 个目标帧已提取")
    return found


def build_pairs(rows: list[tuple[str, str]]) -> tuple[np.ndarray, dict]:
    sys.path.insert(0, str(ROOT))
    from read_head_view_batch import compute_diff, preprocess_official_43

    plans = []
    for name, _revision in rows:
        plans.extend(plan_dataset(name))
    for slot, item in enumerate(plans):
        item["slot"] = slot
    say(f"decoding {len(plans)} pairs")
    by_video: dict[Path, list[dict]] = {}
    for item in plans:
        by_video.setdefault(item["video"], []).append(item)
    store = np.lib.format.open_memmap(
        OUT / "ssl_pairs_u8.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(plans), 6, 320, 240),
    )
    written = 0
    counts: dict[str, int] = {}
    for video, items in by_video.items():
        fps = items[0]["fps"]
        needed = []
        for item in items:
            needed.extend(item["times"].values())
        frames = decode_times(video, needed, fps)
        for item in items:
            current = frames[item["times"]["current"]]
            previous = frames[item["times"]["previous"]]
            background = frames[item["times"]["background"]]
            if current.shape != (400, 700, 3):
                raise RuntimeError(f"{video} frame shape {current.shape}")
            current = preprocess_official_43(compute_diff(current, background, offset=0.5))
            previous = preprocess_official_43(compute_diff(previous, background, offset=0.5))
            pair = np.transpose(np.concatenate([current, previous], axis=2), (2, 0, 1))
            store[item["slot"]] = pair
            counts[item["dataset"]] = counts.get(item["dataset"], 0) + 1
        written += len(items)
        say(f"decoded {written}/{len(plans)} from {video.parent.parent.name}")
    store.flush()
    manifest = {
        "pairs": len(plans),
        "per_dataset": counts,
        "max_pairs_per_dataset": MAX_PAIRS,
        "stride": STRIDE,
        "preprocess": "bg_diff offset 0.5, background=episode frame 0, official_43",
        "revisions": {name: revision for name, revision in rows},
    }
    return store, manifest


def train(pairs: np.ndarray, manifest: dict) -> None:
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(SPARSH_SRC))
    sys.path.insert(0, str(RUNNER.parent))
    import run_sparsh_xtac_v2_train_20261207 as runner
    import torch

    runner.install_xformers_stub_if_needed()
    if not torch.cuda.is_available():
        (OUT / "WAITING_FOR_GPU").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + " torch.cuda.is_available() is False\n")
        raise SystemExit("CUDA unavailable; not training on CPU. Reboot to load the 580.196.07 kernel module.")
    (OUT / "WAITING_FOR_GPU").unlink(missing_ok=True)
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0.0
    sm_cap = torch.cuda.get_device_capability(0) if device == "cuda" else (0, 0)
    bf16_ok = device == "cuda" and sm_cap[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    say(f"Hardware: device={device}, gpu={gpu_name}, vram={vram_gb:.2f}GB, sm={sm_cap}, amp={amp_dtype}")
    summary = runner.run_official_dino_ssl_adaptation(
        BASE_WEIGHTS,
        pairs,
        out_dir=OUT,
        device=device,
        amp_dtype=amp_dtype,
        ssl_steps=SSL_STEPS,
        unfreeze_last_k=4,
    )
    result = {
        "run": "head-view DINO SSL, new run from facebook/sparsh-dino-base",
        "init_weights": str(BASE_WEIGHTS),
        "not_a_resume_from_step_401": True,
        "device": device,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "sm_capability": list(sm_cap),
        "amp_dtype": str(amp_dtype),
        "data": manifest,
        "phase_a2_ssl_adaptation": summary,
    }
    (OUT / "RESULT_HEAD_VIEW_SSL.json").write_text(json.dumps(result, indent=2) + "\n")
    say("HEAD_VIEW_SSL_DONE " + str(OUT / "RESULT_HEAD_VIEW_SSL.json"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"正式训练配置：steps={SSL_STEPS}，有效 batch=32，数据集=14，输出={OUT}")
    if not BASE_WEIGHTS.is_file():
        raise SystemExit(f"missing base weights {BASE_WEIGHTS}")
    rows = wait_for_downloads()
    manifest_path = OUT / "pair_manifest.json"
    if manifest_path.exists() and (OUT / "ssl_pairs_u8.npy").exists():
        manifest = json.loads(manifest_path.read_text())
        say(f"reusing {manifest['pairs']} decoded pairs")
    else:
        _pairs, manifest = build_pairs(rows)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    train(np.load(OUT / "ssl_pairs_u8.npy", mmap_mode="r"), manifest)


if __name__ == "__main__":
    main()
