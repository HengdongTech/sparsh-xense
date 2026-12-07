#!/usr/bin/env python3
"""Read one Sparsh-shaped tactile batch from a completed head-view dataset.

Geometry and background difference match run_sparsh_xtac_v2.preprocess_tactile_img
(official_43) and tactile_ssl.data.digit.utils.compute_diff. This does not update
weights and does not read the three historical OXT ZIP tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view")
FINGERS = (
    "observation.images.right_tactile_left",
    "observation.images.right_tactile_right",
)
RIGHT_GRIPPER = 19


def compute_diff(img1, img2, offset=0.5):
    diff = np.int32(img1) - np.int32(img2)
    diff = diff / 255.0 + offset
    diff = np.clip(diff, 0.0, 1.0)
    return np.uint8(diff * 255.0)


def preprocess_official_43(img_hwc):
    h, w = img_hwc.shape[:2]
    if h < w:
        img = cv2.rotate(img_hwc, cv2.ROTATE_90_CLOCKWISE)
        nh, nw = img.shape[:2]
        ratio = 4.0 / 3.0
        if abs(nh / nw - ratio) > 1e-3:
            h2 = int(nh / ratio)
            y0 = max(0, (nh - h2) // 2)
            img = img[y0 : y0 + h2, :]
    elif h == w:
        w2 = int(round(h * 3.0 / 4.0))
        x0 = max(0, (w - w2) // 2)
        img = img_hwc[:, x0 : x0 + w2]
    else:
        ratio = 4.0 / 3.0
        if h / w > ratio + 1e-3:
            h2 = int(round(w * ratio))
            y0 = max(0, (h - h2) // 2)
            img = img_hwc[y0 : y0 + h2, :]
        elif h / w < ratio - 1e-3:
            w2 = int(round(h / ratio))
            x0 = max(0, (w - w2) // 2)
            img = img_hwc[:, x0 : x0 + w2]
        else:
            img = img_hwc
    return cv2.resize(img, (240, 320), interpolation=cv2.INTER_LINEAR)


def completed_revision(name: str) -> str:
    revision = None
    for line in (ROOT / "revisions.tsv").read_text().splitlines():
        repo, rev, item = line.split("\t")
        if item == name:
            revision = rev
    if revision is None:
        raise SystemExit(f"unknown dataset {name}")
    ok = any(
        line.startswith("OK ") and line.endswith(" " + name)
        for line in (ROOT / "download.log").read_text().splitlines()
    )
    if not ok:
        raise SystemExit(f"{name} is not marked OK in download.log")
    return revision


def episode_row(dataset: Path, episode: int) -> dict:
    columns = [
        "episode_index",
        "length",
        "dataset_from_index",
        "dataset_to_index",
    ]
    for key in FINGERS:
        columns.extend(
            [
                f"videos/{key}/chunk_index",
                f"videos/{key}/file_index",
                f"videos/{key}/from_timestamp",
            ]
        )
    import pyarrow as pa

    tables = [pq.read_table(path, columns=columns) for path in sorted((dataset / "meta" / "episodes").rglob("*.parquet"))]
    table = pa.concat_tables(tables)
    rows = table.filter(pa.compute.equal(table.column("episode_index"), episode)).to_pylist()
    if len(rows) != 1:
        raise SystemExit(f"episode {episode} matched {len(rows)} rows")
    return rows[0]


def decode_frames(path: Path, from_timestamp: float, fps: float, indices: set[int]) -> dict[int, np.ndarray]:
    found: dict[int, np.ndarray] = {}
    last = max(indices)
    container = av.open(str(path))
    stream = container.streams.video[0]
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        timestamp = float(frame.pts * stream.time_base)
        local = int(round((timestamp - from_timestamp) * fps))
        if local in indices and local not in found:
            found[local] = frame.to_ndarray(format="rgb24")
        if len(found) == len(indices) or local > last + 2:
            break
    container.close()
    missing = sorted(indices - found.keys())
    if missing:
        raise SystemExit(f"missing frames {missing[:8]} from {path}")
    return found


def gripper_by_frame(dataset: Path, episode: int, frames: set[int]) -> dict[int, float]:
    found: dict[int, float] = {}
    columns = ["episode_index", "frame_index", "observation.state"]
    for path in sorted((dataset / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=columns)
        episodes = table.column("episode_index").to_numpy()
        indexes = table.column("frame_index").to_numpy()
        states = table.column("observation.state").to_pylist()
        for episode_index, frame_index, state in zip(episodes, indexes, states):
            frame_index = int(frame_index)
            if int(episode_index) == episode and frame_index in frames:
                found[frame_index] = float(state[RIGHT_GRIPPER])
        if found.keys() == frames:
            break
    missing = sorted(frames - found.keys())
    if missing:
        raise SystemExit(f"missing gripper rows {missing[:8]}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="xtac-umi-g1-insert-divider")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "batches")
    args = parser.parse_args()

    revision = completed_revision(args.dataset)
    dataset = ROOT / args.dataset
    info = json.loads((dataset / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    row = episode_row(dataset, args.episode)
    if int(row["length"]) < 64:
        raise SystemExit(f"episode {args.episode} length {row['length']} is shorter than 64")

    current_frames = list(range(3, 3 + 16 * 4, 4))
    needed = {0, *current_frames, *(frame - 3 for frame in current_frames)}
    decoded = {}
    raw_shapes = {}
    for key in FINGERS:
        video = dataset / "videos" / key / f"chunk-{int(row[f'videos/{key}/chunk_index']):03d}" / f"file-{int(row[f'videos/{key}/file_index']):03d}.mp4"
        frames = decode_frames(video, float(row[f"videos/{key}/from_timestamp"]), fps, needed)
        shape = frames[0].shape
        if frames[0].dtype != np.uint8 or shape != (400, 700, 3):
            raise SystemExit(f"{key} frame 0 is {frames[0].dtype} {shape}")
        decoded[key] = frames
        raw_shapes[key] = list(shape)

    pairs = []
    samples = []
    for frame in current_frames:
        for finger, key in enumerate(FINGERS):
            current = compute_diff(decoded[key][frame], decoded[key][0], offset=0.5)
            previous = compute_diff(decoded[key][frame - 3], decoded[key][0], offset=0.5)
            current = preprocess_official_43(current)
            previous = preprocess_official_43(previous)
            pair = np.concatenate([current, previous], axis=2)
            pairs.append(np.transpose(pair, (2, 0, 1)))
            samples.append({"frame": frame, "previous": frame - 3, "background": 0, "finger": finger, "video_key": key})

    batch = (np.stack(pairs).astype(np.float32)) / 255.0
    if batch.shape != (32, 6, 320, 240) or not np.isfinite(batch).all() or batch.min() < 0 or batch.max() > 1:
        raise SystemExit(f"bad batch {batch.shape} min={batch.min()} max={batch.max()}")
    grippers = gripper_by_frame(dataset, args.episode, set(current_frames))
    digest = hashlib.sha256(batch.tobytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}-ep{args.episode}"
    np.save(args.out / f"{stem}.npy", batch)
    receipt = {
        "source": "TacVerse/tacverse-xtac-umi-g1-head-view",
        "local_root": str(ROOT),
        "dataset": f"TacVerse/{args.dataset}",
        "revision": revision,
        "episode": args.episode,
        "episode_length": int(row["length"]),
        "fps": fps,
        "video_keys": list(FINGERS),
        "raw_shape": raw_shapes,
        "preprocess": "bg_diff offset 0.5, background=episode frame 0; official_43",
        "samples": samples,
        "right_gripper_pos": {str(frame): grippers[frame] for frame in current_frames},
        "shape": list(batch.shape),
        "min": float(batch.min()),
        "max": float(batch.max()),
        "finite_values": int(np.isfinite(batch).sum()),
        "batch_sha256": digest,
        "optimizer_updates": 0,
        "student_forward": 0,
    }
    (args.out / f"{stem}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"wrote": str(args.out / f"{stem}.json"), "shape": receipt["shape"], "sha256": digest}))


if __name__ == "__main__":
    main()
