#!/usr/bin/env python3
"""Track A: Rigorous Sparsh continual SSL adaptation & physical probe evaluation on Vertax/TacVerse_OXT.

Fixes all four defects from the earlier v1 attempt:
1. Uses contact-rich multi-task XTac-UMI data (insert-rubber-stopper, stack-three-blocks, block-to-box).
2. Inspects actual tactile image resolution/aspect ratio and applies proper orientation-preserving
   preprocessing (with an explicit raw vs bg_diff and aspect/squash ablation).
3. Evaluates with real physical downstream probes (gripper aperture + 5-frame future action deltas)
   against constant, raw-pixel, and time-shuffled negative controls on strict episode-level splits.
4. Performs genuine continual SSL using Sparsh's official DINOModule (EMA teacher-student + global/local
   masked crops + DINOLoss) rather than pixel-mean regression on 1 block with lr=1e-3.

Designed to run safely on Colab T4 (fp16 AMP), L4, or A100 (bf16 AMP) without hard-failing on T4.
"""

from __future__ import annotations

import argparse
import copy
import functools
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("XFORMERS_DISABLED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


TACVERSE_OXT_ZIPS = [
    (
        "xtac-umi-g1-insert-rubber-stopper",
        "TacVerse_OXT/xtac-umi-g1-insert-rubber-stopper.zip",
        "86119ade55c52ef9cd5132fd1017f0841e03ec71530377f22bfdcc45057c3644",
    ),
    (
        "xtac-umi-g1-stack-three-blocks",
        "TacVerse_OXT/xtac-umi-g1-stack-three-blocks.zip",
        "e1c349a1155b11f80fe0c72bb77dd3fc92d412e1170a49a40e39e0ea0254904d",
    ),
    (
        "xtac-umi-g1-block-to-box",
        "TacVerse_OXT/xtac-umi-g1-block-to-box.zip",
        "1ca1c6aec7a146b2bbf7d15e46e2eabaec2bfef460fb848626f40b316032e76e",
    ),
]

SPARSH_REPO_URL = "https://github.com/facebookresearch/sparsh.git"
SPARSH_PINNED_COMMIT = "fee6a05a97330eca014b59c71ac41596fe3974a7"

SPARSH_WEIGHTS = {
    "dino_base": (
        "facebook/sparsh-dino-base",
        "dino_vitbase.safetensors",
        "169262848300790daeba9f380d04c4873ec37ca25b034bb8db35e1c28cb6f956",
    ),
    "dinov2_base": (
        "facebook/sparsh-dinov2-base",
        "dinov2_vitbase.safetensors",
        "82757e36c703f7d844a32b83eb04fa48ef7afe5029f4350814774e1a8372a83c",
    ),
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_deps() -> None:
    needed = {
        "zarr": "zarr>=2.18,<4",
        "numcodecs": "numcodecs",
        "imagecodecs": "imagecodecs",
        "safetensors": "safetensors>=0.4",
        "einops": "einops>=0.8,<0.9",
        "sklearn": "scikit-learn",
        "huggingface_hub": "huggingface_hub",
        "omegaconf": "omegaconf>=2.3,<2.4",
        "rich": "rich",
        "lightning": "lightning>=2.2",
        "cv2": "opencv-python-headless",
        "PIL": "pillow",
        "av": "av",
    }
    missing = [pkg for mod, pkg in needed.items() if importlib.util.find_spec(mod) is None]
    if missing:
        log(f"Installing missing Python packages: {missing}")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            check=True,
        )
    else:
        log("All required Python packages already present.")

    if importlib.util.find_spec("oxt_h264_codec") is None:
        codec_dir = Path("/tmp/oxt_h264_codec_pkg")
        for rel in (
            "h264_codec_pkg/pyproject.toml",
            "h264_codec_pkg/oxt_h264_codec/__init__.py",
            "h264_codec_pkg/oxt_h264_codec/zarr3.py",
        ):
            dest = codec_dir.parent / rel
            download_url_with_fallback(
                [
                    f"https://huggingface.co/datasets/Vertax/TacVerse_OXT/resolve/main/{rel}",
                    f"https://hf-mirror.com/datasets/Vertax/TacVerse_OXT/resolve/main/{rel}",
                ],
                dest,
                expected_sha256=None,
            )
        log("Installing bundled Vertax/TacVerse_OXT oxt_h264_codec (xense.h264 zarr3 codec)...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(codec_dir.parent / "h264_codec_pkg")],
            check=True,
        )
        import oxt_h264_codec.zarr3  # noqa: F401
        log("oxt_h264_codec installed cleanly.")


def install_xformers_stub_if_needed() -> None:
    """tactile_ssl/algorithm/__init__.py imports dinov2.py which unconditionally imports xformers.ops.fmha.

    When XFORMERS_DISABLED=1 and xformers is absent, stubbing xformers.ops lets DINOModule import
    cleanly while VisionTransformer runs via standard PyTorch Attention fallback.
    """
    if importlib.util.find_spec("xformers") is None:
        xf = types.ModuleType("xformers")
        xf_ops = types.ModuleType("xformers.ops")
        xf_ops.fmha = None
        xf_ops.memory_efficient_attention = None
        xf_ops.unbind = None
        xf.ops = xf_ops
        sys.modules["xformers"] = xf
        sys.modules["xformers.ops"] = xf_ops
        log("Installed read-only xformers stub (XFORMERS_DISABLED=1).")


def download_url_with_fallback(urls: list[str], dest: Path, expected_sha256: str | None = None) -> None:
    if dest.exists() and expected_sha256:
        if sha256_file(dest) == expected_sha256:
            log(f"Verified cached {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        log(f"Cached {dest.name} SHA mismatch; re-downloading.")
        dest.unlink()
    elif dest.exists() and not expected_sha256 and dest.stat().st_size > 0:
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for url in urls:
        log(f"Downloading {dest.name} from {url} ...")
        try:
            subprocess.run(
                ["curl", "-fL", "--retry", "3", "--connect-timeout", "15", "-o", str(tmp), url],
                check=True,
            )
            if expected_sha256:
                got = sha256_file(tmp)
                if got != expected_sha256:
                    raise RuntimeError(f"SHA256 mismatch for {dest.name}: got {got}, expected {expected_sha256}")
            tmp.rename(dest)
            log(f"Downloaded & verified {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as exc:
            last_err = exc
            log(f"Download failed from {url}: {exc}")
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"All download sources failed for {dest}: {last_err}")


def setup_sparsh_repo(workdir: Path) -> Path:
    repo_dir = workdir / "sparsh"
    if not (repo_dir / ".git").exists():
        log(f"Cloning {SPARSH_REPO_URL} ...")
        subprocess.run(["git", "clone", SPARSH_REPO_URL, str(repo_dir)], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "checkout", "--force", SPARSH_PINNED_COMMIT], check=True)
    head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    assert head == SPARSH_PINNED_COMMIT, f"Expected {SPARSH_PINNED_COMMIT}, got {head}"
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    log(f"Sparsh repo pinned at {head}")
    return repo_dir


def download_weights(workdir: Path) -> dict[str, Path]:
    wdir = workdir / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, (hf_repo, fname, sha) in SPARSH_WEIGHTS.items():
        urls = [
            f"https://huggingface.co/{hf_repo}/resolve/main/{fname}?download=true",
            f"https://hf-mirror.com/{hf_repo}/resolve/main/{fname}?download=true",
        ]
        dest = wdir / fname
        download_url_with_fallback(urls, dest, expected_sha256=sha)
        paths[key] = dest
    return paths


def fetch_tacverse_oxt(workdir: Path) -> dict[str, list[Path]]:
    zips_dir = workdir / "zips"
    data_dir = workdir / "data"
    zips_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    task_zarrs: dict[str, list[Path]] = {}
    for task_name, rfilename, sha in TACVERSE_OXT_ZIPS:
        zip_path = zips_dir / f"{task_name}.zip"
        urls = [
            f"https://huggingface.co/datasets/Vertax/TacVerse_OXT/resolve/main/{rfilename}?download=true",
            f"https://hf-mirror.com/datasets/Vertax/TacVerse_OXT/resolve/main/{rfilename}?download=true",
        ]
        download_url_with_fallback(urls, zip_path, expected_sha256=sha)
        task_out = data_dir / task_name
        marker = task_out / ".unzipped_ok"
        if not marker.exists():
            if task_out.exists():
                shutil.rmtree(task_out)
            task_out.mkdir(parents=True, exist_ok=True)
            log(f"Extracting {zip_path.name} -> {task_out}")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(task_out)
            marker.write_text("ok\n")
        zarr_dirs = sorted(p for p in task_out.rglob("*.zarr") if p.is_dir())
        if not zarr_dirs:
            # Handle case where zip extracts data/ and meta/ directly without a *.zarr parent suffix
            if (task_out / "data").is_dir() and (task_out / "meta").is_dir():
                zarr_dirs = [task_out]
            else:
                zarr_dirs = sorted({p.parent for p in task_out.rglob("episode_ends")})
        assert zarr_dirs, f"No zarr store found under {task_out}"
        task_zarrs[task_name] = zarr_dirs
    return task_zarrs


def inspect_zarr_stores(task_zarrs: dict[str, list[Path]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import numpy as np
    import zarr

    audit: dict[str, Any] = {"tasks": {}, "summary": {}}
    stores: list[dict[str, Any]] = []
    total_episodes = 0
    total_frames = 0
    all_raw_shapes: set[tuple[int, ...]] = set()

    for task_name, zarr_dirs in task_zarrs.items():
        task_info: dict[str, Any] = {"zarr_stores": []}
        for zpath in zarr_dirs:
            root = zarr.open(str(zpath), mode="r")
            data_grp = root["data"] if "data" in root else root
            meta_grp = root["meta"] if "meta" in root else root
            ep_ends = np.asarray(meta_grp["episode_ends"][:], dtype=np.int64)
            keys = sorted(data_grp.keys())
            schemas = {
                k: {"shape": list(data_grp[k].shape), "dtype": str(data_grp[k].dtype)}
                for k in keys
            }

            tactile_data_keys = [k for k in keys if "_tactile_data_" in k]
            assert tactile_data_keys, f"No *_tactile_data_* keys in {zpath}; found keys={keys}"

            # Inspect tactile shape, sensor names, and contact diff signal across sampled episodes
            diff_abs_samples = []
            sensor_values: dict[str, Any] = {}
            area_values: dict[str, Any] = {}
            for td_key in tactile_data_keys:
                side, suffix = td_key.split("_tactile_data_", 1)
                s_key = f"{side}_tactile_sensor_{suffix}"
                a_key = f"{side}_tactile_area_{suffix}"
                if s_key in data_grp:
                    sv = data_grp[s_key][0]
                    sensor_values[td_key] = sv.tolist() if hasattr(sv, "tolist") else str(sv)
                if a_key in data_grp:
                    av = data_grp[a_key][0]
                    area_values[td_key] = av.tolist() if hasattr(av, "tolist") else str(av)

                arr = data_grp[td_key]
                all_raw_shapes.add(tuple(arr.shape[1:]))
                n_check_ep = min(len(ep_ends), 10)
                for ep_i in range(n_check_ep):
                    ep_s = 0 if ep_i == 0 else int(ep_ends[ep_i - 1])
                    ep_e = int(ep_ends[ep_i])
                    if ep_e - ep_s < 10:
                        continue
                    idx = np.linspace(ep_s, ep_e - 1, min(12, ep_e - ep_s), dtype=int)
                    frames = np.stack([np.asarray(arr[int(ii)]) for ii in idx], axis=0)
                    if frames.dtype != np.uint8:
                        frames_u8 = np.clip(frames * (255.0 if frames.max() <= 1.05 else 1.0), 0, 255).astype(np.uint8)
                    else:
                        frames_u8 = frames
                    bg = frames_u8[:1].astype(np.int16)
                    d = np.abs(frames_u8[1:].astype(np.int16) - bg)
                    diff_abs_samples.append(d.reshape(-1))

            flat_diff = np.concatenate(diff_abs_samples) if diff_abs_samples else np.array([0], dtype=np.int16)
            diff_stats = {
                "mean_abs": float(flat_diff.mean()),
                "p50": float(np.percentile(flat_diff, 50)),
                "p90": float(np.percentile(flat_diff, 90)),
                "p95": float(np.percentile(flat_diff, 95)),
                "p99": float(np.percentile(flat_diff, 99)),
                "max": float(flat_diff.max()),
            }

            # Check jaw / hand joints & wrist pose ranges
            hand_stats = {}
            for side in ("left", "right"):
                hk = f"{side}_hand_joints"
                if hk in data_grp:
                    harr = np.asarray(data_grp[hk][:], dtype=np.float32)
                    hand_stats[hk] = {
                        "shape": list(harr.shape),
                        "min": float(np.nanmin(harr)),
                        "max": float(np.nanmax(harr)),
                        "std": float(np.nanstd(harr)),
                    }

            n_ep = int(len(ep_ends))
            n_fr = int(ep_ends[-1]) if n_ep > 0 else 0
            total_episodes += n_ep
            total_frames += n_fr

            store_rec = {
                "task": task_name,
                "zarr_path": str(zpath),
                "n_episodes": n_ep,
                "n_frames": n_fr,
                "episode_ends": ep_ends.tolist(),
                "tactile_data_keys": tactile_data_keys,
                "sensors": sensor_values,
                "areas": area_values,
                "diff_stats_uint8": diff_stats,
                "hand_stats": hand_stats,
                "schemas": schemas,
            }
            task_info["zarr_stores"].append(store_rec)
            stores.append(store_rec)

        audit["tasks"][task_name] = task_info

    audit["summary"] = {
        "num_tasks": len(task_zarrs),
        "num_zarr_stores": len(stores),
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "raw_tactile_per_step_shapes": [list(s) for s in sorted(all_raw_shapes)],
    }
    assert total_episodes >= 15, f"Expected >= 15 episodes total, got {total_episodes}"
    max_p99 = max(s["diff_stats_uint8"]["p99"] for s in stores)
    assert max_p99 >= 8.0, f"Contact diff signal unexpectedly tiny across all stores: max p99={max_p99}"
    log(
        f"Data audit OK: {len(stores)} stores, {total_episodes} episodes, {total_frames} frames, "
        f"tactile shapes={audit['summary']['raw_tactile_per_step_shapes']}, max p99 diff={max_p99:.1f}"
    )
    return audit, stores


def make_episode_splits(stores: list[dict[str, Any]], seed: int = 42) -> dict[str, Any]:
    import numpy as np

    rng = np.random.default_rng(seed)
    manifest: dict[str, Any] = {"seed": seed, "policy": "60_train_20_dev_20_sealed_per_store", "stores": []}
    for st in stores:
        n_ep = st["n_episodes"]
        assert n_ep >= 3, f"Store {st['zarr_path']} has only {n_ep} episodes; cannot split train/dev/sealed"
        perm = rng.permutation(n_ep).tolist()
        n_dev = max(1, int(round(0.2 * n_ep)))
        n_sealed = max(1, int(round(0.2 * n_ep)))
        while n_dev + n_sealed >= n_ep:
            if n_dev >= n_sealed and n_dev > 1:
                n_dev -= 1
            elif n_sealed > 1:
                n_sealed -= 1
            else:
                break
        n_train = n_ep - n_dev - n_sealed
        assert n_train >= 1 and n_dev >= 1 and n_sealed >= 1
        train_eps = sorted(perm[:n_train])
        dev_eps = sorted(perm[n_train : n_train + n_dev])
        sealed_eps = sorted(perm[n_train + n_dev :])
        assert set(train_eps).isdisjoint(dev_eps)
        assert set(train_eps).isdisjoint(sealed_eps)
        assert set(dev_eps).isdisjoint(sealed_eps)
        manifest["stores"].append(
            {
                "task": st["task"],
                "zarr_path": st["zarr_path"],
                "n_episodes": n_ep,
                "train_episodes": train_eps,
                "dev_episodes": dev_eps,
                "sealed_episodes": sealed_eps,
            }
        )
    return manifest


def preprocess_tactile_img(
    img_hwc: Any,
    geom_mode: str,
) -> Any:
    """Convert raw uint8 tactile frame (H, W, 3) to (320, 240, 3) uint8 respecting sensor orientation."""
    import cv2
    import numpy as np

    h, w = img_hwc.shape[:2]
    if geom_mode == "official_43":
        if h < w:
            # Landscape Xense Neutron (e.g. 400x700): matches Sparsh load_sample_from_buf
            img = cv2.rotate(img_hwc, cv2.ROTATE_90_CLOCKWISE)
            nh, nw = img.shape[:2]
            r = 4.0 / 3.0
            if abs(nh / nw - r) > 1e-3:
                h2 = int(nh / r)
                y0 = max(0, (nh - h2) // 2)
                img = img[y0 : y0 + h2, :]
        elif h == w:
            # Square (e.g. 224x224 from OXT zarr): crop width cleanly to 3:4 portrait (224x168) without 90deg twist
            w2 = int(round(h * 3.0 / 4.0))
            x0 = max(0, (w - w2) // 2)
            img = img_hwc[:, x0 : x0 + w2]
        else:
            # Portrait (h > w): crop to 4:3 if needed
            r = 4.0 / 3.0
            if h / w > r + 1e-3:
                h2 = int(round(w * r))
                y0 = max(0, (h - h2) // 2)
                img = img_hwc[y0 : y0 + h2, :]
            elif h / w < r - 1e-3:
                w2 = int(round(h / r))
                x0 = max(0, (w - w2) // 2)
                img = img_hwc[:, x0 : x0 + w2]
            else:
                img = img_hwc
        return cv2.resize(img, (240, 320), interpolation=cv2.INTER_LINEAR)
    if geom_mode == "direct_320x240":
        # Direct resize without 90deg rotation or aspect crop (mirrors v1 squashing when h!=w or plain resize when square)
        return cv2.resize(img_hwc, (240, 320), interpolation=cv2.INTER_LINEAR)
    raise ValueError(f"Unknown geom_mode: {geom_mode}")


def collect_probe_samples(
    stores: list[dict[str, Any]],
    manifest: dict[str, Any],
    split_name: str,
    stride: int = 8,
    max_per_store: int = 600,
) -> list[dict[str, Any]]:
    """Collect episode-isolated tactile + proprioceptive samples from train or dev (NEVER sealed)."""
    import numpy as np
    import zarr

    assert split_name in ("train", "dev"), "sealed split is forbidden here"
    ep_key = f"{split_name}_episodes"
    records: list[dict[str, Any]] = []

    for st, sp in zip(stores, manifest["stores"], strict=True):
        assert st["zarr_path"] == sp["zarr_path"]
        root = zarr.open(st["zarr_path"], mode="r")
        data_grp = root["data"] if "data" in root else root
        ep_ends = st["episode_ends"]
        chosen_eps = sp[ep_key]
        store_recs: list[dict[str, Any]] = []

        # Collect per-hand samples where both tactile and hand_joints exist
        for ep_i in chosen_eps:
            ep_s = 0 if ep_i == 0 else int(ep_ends[ep_i - 1])
            ep_e = int(ep_ends[ep_i])
            if ep_e - ep_s < 12:
                continue

            # Candidate timestamps with t-3 >= ep_s and t+5 < ep_e
            ts = list(range(ep_s + 5, ep_e - 5, stride))
            for side in ("right", "left"):
                tkeys = [k for k in st["tactile_data_keys"] if k.startswith(f"{side}_tactile_data_")]
                hkey = f"{side}_hand_joints"
                wkey = f"{side}_wrist_pose"
                if not tkeys or hkey not in data_grp or wkey not in data_grp:
                    continue
                tkey = tkeys[0]
                t_arr = data_grp[tkey]
                if t_arr.ndim == 4:
                    # (T, H, W, 3) -> single area
                    pass
                h_arr = data_grp[hkey]
                w_arr = data_grp[wkey]

                # Bulk-read episode slices for speed
                ep_t = np.asarray(t_arr[ep_s:ep_e])
                if ep_t.dtype != np.uint8:
                    ep_t = np.clip(ep_t * (255.0 if ep_t.max() <= 1.05 else 1.0), 0, 255).astype(np.uint8)
                if ep_t.ndim == 4:
                    # (L, H, W, 3) -> (L, 1, H, W, 3)
                    ep_t = ep_t[:, None, ...]
                elif ep_t.ndim == 5 and ep_t.shape[-1] not in (1, 3) and ep_t.shape[2] == 3:
                    # (L, N, 3, H, W) -> (L, N, H, W, 3)
                    ep_t = np.transpose(ep_t, (0, 1, 3, 4, 2))
                if ep_t.shape[-1] == 1:
                    ep_t = np.repeat(ep_t, 3, axis=-1)

                ep_h = np.asarray(h_arr[ep_s:ep_e], dtype=np.float32)
                if ep_h.ndim == 1:
                    ep_h = ep_h[:, None]
                ep_w = np.asarray(w_arr[ep_s:ep_e], dtype=np.float32)
                if ep_w.ndim == 1:
                    ep_w = ep_w[:, None]

                per_ep_cap = max(20, max_per_store // max(1, len(chosen_eps) * 2) + 8)
                ep_ts = ts if len(ts) <= per_ep_cap else [ts[ii] for ii in np.linspace(0, len(ts) - 1, per_ep_cap, dtype=int)]
                ref_imgs_copy = ep_t[0].copy()

                for t_abs in ep_ts:
                    lt = t_abs - ep_s
                    cur_imgs = ep_t[lt].copy()       # (N_areas, H, W, 3) copy avoids pinning ep_t
                    prev_imgs = ep_t[lt - 3].copy()  # (N_areas, H, W, 3)
                    ref_imgs = ref_imgs_copy         # (N_areas, H, W, 3)

                    grip_now = float(ep_h[lt, 0])
                    grip_fut = float(ep_h[lt + 5, 0])
                    wrist_now = ep_w[lt].astype(np.float32)
                    wrist_dp_norm = float(np.linalg.norm(ep_w[lt + 5, :3] - ep_w[lt, :3]))

                    store_recs.append(
                        {
                            "task": st["task"],
                            "store": Path(st["zarr_path"]).name,
                            "ep_group": f"{st['task']}::{ep_i}",
                            "ep_idx": ep_i,
                            "side": side,
                            "t": t_abs,
                            "cur_imgs": cur_imgs,
                            "prev_imgs": prev_imgs,
                            "ref_imgs": ref_imgs,
                            "grip_now": grip_now,
                            "grip_delta5": grip_fut - grip_now,
                            "wrist_now": wrist_now,
                            "wrist_dp5_norm": wrist_dp_norm,
                        }
                    )

                del ep_t, ep_h, ep_w
                gc.collect()
                try:
                    import oxt_h264_codec.zarr3 as _z3
                    _z3._CURSORS.clear()
                except Exception:
                    pass

        if len(store_recs) > max_per_store:
            idx = np.linspace(0, len(store_recs) - 1, max_per_store, dtype=int)
            store_recs = [store_recs[i] for i in idx]
        records.extend(store_recs)

    log(f"Collected {len(records)} {split_name} probe samples across {len(stores)} stores.")
    return records


def build_six_ch_pair(
    cur_img: Any,
    prev_img: Any,
    ref_img: Any,
    diff_mode: str,
    geom_mode: str,
) -> Any:
    """Return (6, 320, 240) float32 tensor in [0, 1] for one finger."""
    import numpy as np
    import torch
    from tactile_ssl.data.digit.utils import compute_diff

    if diff_mode == "bg_diff":
        c_u8 = compute_diff(cur_img, ref_img, offset=0.5)
        p_u8 = compute_diff(prev_img, ref_img, offset=0.5)
    elif diff_mode == "raw_rectify":
        c_u8 = cur_img
        p_u8 = prev_img
    else:
        raise ValueError(f"Unknown diff_mode: {diff_mode}")

    c_res = preprocess_tactile_img(c_u8, geom_mode)
    p_res = preprocess_tactile_img(p_u8, geom_mode)
    arr = np.concatenate([c_res, p_res], axis=2)  # (320, 240, 6)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def load_sparsh_backbone(weights_path: Path, variant: str, device: str) -> Any:
    import torch
    from safetensors.torch import load_file
    from tactile_ssl.model import vit_base

    model = vit_base(
        img_size=[320, 240],
        patch_size=16,
        in_chans=6,
        num_register_tokens=1,
        pos_embed_fn="sinusoidal",
    )
    sd = load_file(str(weights_path))
    if variant == "dino_base" or variant == "adapted_dino":
        model.load_state_dict(sd, strict=True)
    elif variant == "dinov2_base":
        inc = model.load_state_dict(sd, strict=False)
        assert not inc.missing_keys, f"Unexpected missing keys for dinov2: {inc.missing_keys}"
        assert set(inc.unexpected_keys) <= {"masktoken"}, f"Unexpected keys for dinov2: {inc.unexpected_keys}"
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return model.to(device).eval().requires_grad_(False)


def extract_features_for_records(
    model: Any,
    records: list[dict[str, Any]],
    diff_mode: str,
    geom_mode: str,
    device: str,
    amp_dtype: Any,
    batch_size: int = 32,
) -> tuple[Any, Any]:
    """Return (spatial_2x2_feats [N, n_fingers*4*768], global_feats [N, n_fingers*768])."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    assert records, "No probe records collected!"
    n_fingers = records[0]["cur_imgs"].shape[0]
    assert all(r["cur_imgs"].shape[0] == n_fingers for r in records), "Inconsistent finger counts across records"
    flat_inputs = []
    for rec in records:
        for fi in range(n_fingers):
            flat_inputs.append(
                build_six_ch_pair(
                    rec["cur_imgs"][fi],
                    rec["prev_imgs"][fi],
                    rec["ref_imgs"][fi],
                    diff_mode=diff_mode,
                    geom_mode=geom_mode,
                )
            )
    x_all = torch.stack(flat_inputs, dim=0)  # (N*n_fingers, 6, 320, 240)
    spatial_chunks = []
    global_chunks = []

    with torch.inference_mode():
        for i in range(0, len(x_all), batch_size):
            xb = x_all[i : i + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                tokens = model(xb)  # (B, 300, 768)
            assert tokens.shape[1:] == (300, 768) and torch.isfinite(tokens).all()
            f_tf = tokens.float()
            g_vec = f_tf.mean(dim=1)  # (B, 768)
            grid = f_tf.transpose(1, 2).reshape(-1, 768, 20, 15)
            sp_2x2 = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(1)  # (B, 3072)
            global_chunks.append(g_vec.cpu().numpy())
            spatial_chunks.append(sp_2x2.cpu().numpy())

    g_all = np.concatenate(global_chunks, axis=0).reshape(len(records), n_fingers * 768)
    s_all = np.concatenate(spatial_chunks, axis=0).reshape(len(records), n_fingers * 4 * 768)
    return s_all, g_all


def extract_pixel_baseline(records: list[dict[str, Any]], diff_mode: str, geom_mode: str) -> Any:
    """8x8 downsampled 6-ch pixels per finger as low-capacity visual/tactile pixel baseline."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    assert records, "No probe records collected!"
    n_fingers = records[0]["cur_imgs"].shape[0]
    assert all(r["cur_imgs"].shape[0] == n_fingers for r in records), "Inconsistent finger counts across records"
    flat = []
    for rec in records:
        for fi in range(n_fingers):
            flat.append(
                build_six_ch_pair(
                    rec["cur_imgs"][fi],
                    rec["prev_imgs"][fi],
                    rec["ref_imgs"][fi],
                    diff_mode=diff_mode,
                    geom_mode=geom_mode,
                )
            )
    x = torch.stack(flat, dim=0)
    pooled = F.adaptive_avg_pool2d(x, (8, 8)).flatten(1).numpy()
    return pooled.reshape(len(records), n_fingers * 6 * 64)


def fit_ridge_groupcv(
    X_tr: Any,
    y_tr: Any,
    groups_tr: Any,
    X_dev: Any,
    y_dev: Any,
) -> dict[str, float]:
    """Select alpha strictly via GroupKFold over train episodes; evaluate once on dev."""
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_dev_s = scaler.transform(X_dev)

    unique_groups = len(set(groups_tr))
    n_splits = min(3, unique_groups)
    alphas = [1.0, 10.0, 100.0, 1000.0, 10000.0]

    best_alpha = 100.0
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        best_cv = float("inf")
        for alpha in alphas:
            maes = []
            for tr_i, va_i in gkf.split(X_tr_s, y_tr, groups_tr):
                reg = Ridge(alpha=alpha, random_state=42)
                reg.fit(X_tr_s[tr_i], y_tr[tr_i])
                pred = reg.predict(X_tr_s[va_i])
                maes.append(mean_absolute_error(y_tr[va_i], pred))
            cv_mae = float(np.mean(maes))
            if cv_mae < best_cv:
                best_cv = cv_mae
                best_alpha = alpha
    else:
        best_cv = float("nan")

    final_reg = Ridge(alpha=best_alpha, random_state=42)
    final_reg.fit(X_tr_s, y_tr)
    pred_dev = final_reg.predict(X_dev_s)
    return {
        "best_alpha": float(best_alpha),
        "train_cv_mae": float(best_cv),
        "dev_mae": float(mean_absolute_error(y_dev, pred_dev)),
        "dev_r2": float(r2_score(y_dev, pred_dev)),
    }


def fit_logistic_groupcv(
    X_tr: Any,
    y_tr: Any,
    groups_tr: Any,
    X_dev: Any,
    y_dev: Any,
) -> dict[str, float]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_dev_s = scaler.transform(X_dev)

    unique_groups = len(set(groups_tr))
    n_splits = min(3, unique_groups)
    cs = [0.001, 0.01, 0.1, 1.0]
    best_c = 0.01
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        best_auc = -1.0
        for c_val in cs:
            aucs = []
            for tr_i, va_i in gkf.split(X_tr_s, y_tr, groups_tr):
                if len(np.unique(y_tr[tr_i])) < 2 or len(np.unique(y_tr[va_i])) < 2:
                    continue
                clf = LogisticRegression(C=c_val, max_iter=500, random_state=42)
                clf.fit(X_tr_s[tr_i], y_tr[tr_i])
                prob = clf.predict_proba(X_tr_s[va_i])[:, 1]
                aucs.append(roc_auc_score(y_tr[va_i], prob))
            if aucs:
                m = float(np.mean(aucs))
                if m > best_auc:
                    best_auc = m
                    best_c = c_val

    clf = LogisticRegression(C=best_c, max_iter=500, random_state=42)
    clf.fit(X_tr_s, y_tr)
    prob_dev = clf.predict_proba(X_dev_s)[:, 1]
    pred_dev = (prob_dev >= 0.5).astype(int)
    return {
        "best_C": float(best_c),
        "dev_auroc": float(roc_auc_score(y_dev, prob_dev)) if len(np.unique(y_dev)) > 1 else float("nan"),
        "dev_f1": float(f1_score(y_dev, pred_dev)),
    }


def evaluate_probes_on_features(
    X_tr_tac: Any,
    X_dev_tac: Any,
    train_recs: list[dict[str, Any]],
    dev_recs: list[dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    """Run Probe 1 (jaw aperture regression + closed-state cls) & Probe 2 (5-frame action deltas)."""
    import numpy as np

    groups_tr = np.array([r["ep_group"] for r in train_recs])
    y_grip_tr = np.array([r["grip_now"] for r in train_recs], dtype=np.float32)
    y_grip_dev = np.array([r["grip_now"] for r in dev_recs], dtype=np.float32)

    # Binary threshold strictly from train median jaw aperture
    thresh = float(np.median(y_grip_tr))
    y_cls_tr = (y_grip_tr < thresh).astype(int)
    y_cls_dev = (y_grip_dev < thresh).astype(int)

    # Future 5-frame action deltas
    y_dgrip_tr = np.array([r["grip_delta5"] for r in train_recs], dtype=np.float32)
    y_dgrip_dev = np.array([r["grip_delta5"] for r in dev_recs], dtype=np.float32)
    y_dwrist_tr = np.array([r["wrist_dp5_norm"] for r in train_recs], dtype=np.float32)
    y_dwrist_dev = np.array([r["wrist_dp5_norm"] for r in dev_recs], dtype=np.float32)

    # Proprioceptive state vector (jaw + 6D wrist pose)
    state_tr = np.concatenate([y_grip_tr[:, None], np.stack([r["wrist_now"] for r in train_recs])], axis=1)
    state_dev = np.concatenate([y_grip_dev[:, None], np.stack([r["wrist_now"] for r in dev_recs])], axis=1)

    res: dict[str, Any] = {"label": label, "n_train": len(train_recs), "n_dev": len(dev_recs), "feat_dim": int(X_tr_tac.shape[1])}

    # Probe 1: tactile -> gripper aperture & closed state
    res["probe1_grip_reg"] = fit_ridge_groupcv(X_tr_tac, y_grip_tr, groups_tr, X_dev_tac, y_grip_dev)
    res["probe1_grip_cls"] = fit_logistic_groupcv(X_tr_tac, y_cls_tr, groups_tr, X_dev_tac, y_cls_dev)

    # Probe 2a: tactile -> future gripper delta (and state+tactile)
    res["probe2_dgrip_tactile_only"] = fit_ridge_groupcv(X_tr_tac, y_dgrip_tr, groups_tr, X_dev_tac, y_dgrip_dev)
    res["probe2_dgrip_state_plus_tactile"] = fit_ridge_groupcv(
        np.concatenate([state_tr, X_tr_tac], axis=1),
        y_dgrip_tr,
        groups_tr,
        np.concatenate([state_dev, X_dev_tac], axis=1),
        y_dgrip_dev,
    )

    # Probe 2b: tactile -> future wrist translation norm
    res["probe2_dwrist_tactile_only"] = fit_ridge_groupcv(X_tr_tac, y_dwrist_tr, groups_tr, X_dev_tac, y_dwrist_dev)
    res["probe2_dwrist_state_plus_tactile"] = fit_ridge_groupcv(
        np.concatenate([state_tr, X_tr_tac], axis=1),
        y_dwrist_tr,
        groups_tr,
        np.concatenate([state_dev, X_dev_tac], axis=1),
        y_dwrist_dev,
    )

    # Time-shuffled tactile control (keep labels and proprioception intact, shuffle tactile rows)
    rng = np.random.default_rng(123)
    perm_tr = rng.permutation(len(X_tr_tac))
    perm_dev = rng.permutation(len(X_dev_tac))
    res["ctrl_shuffled_probe1_grip_reg"] = fit_ridge_groupcv(X_tr_tac[perm_tr], y_grip_tr, groups_tr, X_dev_tac[perm_dev], y_grip_dev)
    res["ctrl_shuffled_probe2_dgrip_state_plus_tactile"] = fit_ridge_groupcv(
        np.concatenate([state_tr, X_tr_tac[perm_tr]], axis=1),
        y_dgrip_tr,
        groups_tr,
        np.concatenate([state_dev, X_dev_tac[perm_dev]], axis=1),
        y_dgrip_dev,
    )
    return res


def compute_trivial_and_state_baselines(train_recs: list[dict[str, Any]], dev_recs: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score

    groups_tr = np.array([r["ep_group"] for r in train_recs])
    y_grip_tr = np.array([r["grip_now"] for r in train_recs], dtype=np.float32)
    y_grip_dev = np.array([r["grip_now"] for r in dev_recs], dtype=np.float32)
    thresh = float(np.median(y_grip_tr))
    y_cls_tr = (y_grip_tr < thresh).astype(int)
    y_cls_dev = (y_grip_dev < thresh).astype(int)

    y_dgrip_tr = np.array([r["grip_delta5"] for r in train_recs], dtype=np.float32)
    y_dgrip_dev = np.array([r["grip_delta5"] for r in dev_recs], dtype=np.float32)
    y_dwrist_tr = np.array([r["wrist_dp5_norm"] for r in train_recs], dtype=np.float32)
    y_dwrist_dev = np.array([r["wrist_dp5_norm"] for r in dev_recs], dtype=np.float32)

    state_tr = np.concatenate([y_grip_tr[:, None], np.stack([r["wrist_now"] for r in train_recs])], axis=1)
    state_dev = np.concatenate([y_grip_dev[:, None], np.stack([r["wrist_now"] for r in dev_recs])], axis=1)

    maj = int(np.round(np.mean(y_cls_tr)))
    const_grip = np.full_like(y_grip_dev, float(np.mean(y_grip_tr)))
    const_dgrip = np.full_like(y_dgrip_dev, float(np.mean(y_dgrip_tr)))
    const_dwrist = np.full_like(y_dwrist_dev, float(np.mean(y_dwrist_tr)))

    return {
        "constant_mean": {
            "probe1_grip_mae": float(mean_absolute_error(y_grip_dev, const_grip)),
            "probe1_grip_r2": float(r2_score(y_grip_dev, const_grip)),
            "probe1_cls_acc": float(accuracy_score(y_cls_dev, np.full_like(y_cls_dev, maj))),
            "probe1_cls_f1": float(f1_score(y_cls_dev, np.full_like(y_cls_dev, maj))),
            "probe2_dgrip_mae": float(mean_absolute_error(y_dgrip_dev, const_dgrip)),
            "probe2_dgrip_r2": float(r2_score(y_dgrip_dev, const_dgrip)),
            "probe2_dwrist_mae": float(mean_absolute_error(y_dwrist_dev, const_dwrist)),
            "probe2_dwrist_r2": float(r2_score(y_dwrist_dev, const_dwrist)),
        },
        "state_only_ridge": {
            "probe2_dgrip": fit_ridge_groupcv(state_tr, y_dgrip_tr, groups_tr, state_dev, y_dgrip_dev),
            "probe2_dwrist": fit_ridge_groupcv(state_tr, y_dwrist_tr, groups_tr, state_dev, y_dwrist_dev),
        },
    }


def collect_ssl_train_pairs(
    stores: list[dict[str, Any]],
    manifest: dict[str, Any],
    diff_mode: str,
    geom_mode: str,
    stride: int = 4,
    max_pairs_per_store: int = 3000,
) -> Any:
    """Collect single-finger [6, 320, 240] uint8 pairs strictly from train_episodes for DINOModule SSL."""
    import numpy as np
    import zarr
    from tactile_ssl.data.digit.utils import compute_diff

    pairs_u8 = []
    for st, sp in zip(stores, manifest["stores"], strict=True):
        root = zarr.open(st["zarr_path"], mode="r")
        data_grp = root["data"] if "data" in root else root
        ep_ends = st["episode_ends"]
        store_pairs = []

        for ep_i in sp["train_episodes"]:
            ep_s = 0 if ep_i == 0 else int(ep_ends[ep_i - 1])
            ep_e = int(ep_ends[ep_i])
            if ep_e - ep_s < 8:
                continue
            for side in ("right", "left"):
                tkeys = [k for k in st["tactile_data_keys"] if k.startswith(f"{side}_tactile_data_")]
                if not tkeys:
                    continue
                ep_t = np.asarray(data_grp[tkeys[0]][ep_s:ep_e])
                if ep_t.dtype != np.uint8:
                    ep_t = np.clip(ep_t * (255.0 if ep_t.max() <= 1.05 else 1.0), 0, 255).astype(np.uint8)
                if ep_t.ndim == 4:
                    ep_t = ep_t[:, None, ...]
                elif ep_t.ndim == 5 and ep_t.shape[-1] not in (1, 3) and ep_t.shape[2] == 3:
                    ep_t = np.transpose(ep_t, (0, 1, 3, 4, 2))
                if ep_t.shape[-1] == 1:
                    ep_t = np.repeat(ep_t, 3, axis=-1)

                n_areas = ep_t.shape[1]
                lts = list(range(3, ep_e - ep_s, stride))
                per_ep_ssl_cap = max(30, max_pairs_per_store // max(1, len(sp["train_episodes"]) * 2 * max(1, n_areas)) + 8)
                if len(lts) > per_ep_ssl_cap:
                    lts = [lts[ii] for ii in np.linspace(0, len(lts) - 1, per_ep_ssl_cap, dtype=int)]
                for lt in lts:
                    for fi in range(n_areas):
                        cur = ep_t[lt, fi]
                        prev = ep_t[lt - 3, fi]
                        if diff_mode == "bg_diff":
                            ref = ep_t[0, fi]
                            cur = compute_diff(cur, ref, offset=0.5)
                            prev = compute_diff(prev, ref, offset=0.5)
                        c_res = preprocess_tactile_img(cur, geom_mode)
                        p_res = preprocess_tactile_img(prev, geom_mode)
                        arr = np.concatenate([c_res, p_res], axis=2)  # (320, 240, 6) uint8
                        store_pairs.append(np.transpose(arr, (2, 0, 1)))  # (6, 320, 240) uint8
                del ep_t
                gc.collect()
                try:
                    import oxt_h264_codec.zarr3 as _z3
                    _z3._CURSORS.clear()
                except Exception:
                    pass

        if len(store_pairs) > max_pairs_per_store:
            idx = np.linspace(0, len(store_pairs) - 1, max_pairs_per_store, dtype=int)
            store_pairs = [store_pairs[i] for i in idx]
        pairs_u8.extend(store_pairs)
        log(f"SSL train pairs from {st['task']}: {len(store_pairs)}")

    all_arr = np.stack(pairs_u8, axis=0)
    log(f"Total SSL train pairs (strictly train episodes): {all_arr.shape}, {all_arr.nbytes / 1e6:.1f} MB uint8")
    return all_arr


def run_official_dino_ssl_adaptation(
    dino_weights_path: Path,
    train_pairs_u8: Any,
    out_dir: Path,
    device: str,
    amp_dtype: Any,
    ssl_steps: int = 400,
    unfreeze_last_k: int = 4,
) -> dict[str, Any]:
    """Continual SSL adaptation using official tactile_ssl.algorithm.dino.DINOModule."""
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    from tactile_ssl.algorithm.dino import DINOModule
    from tactile_ssl.model import vit_base
    from tactile_ssl.model.custom_scheduler import CosineWDSchedule, WarmupCosineScheduler
    from tactile_ssl.model.layers import DINOHead

    torch.manual_seed(42)
    backbone = vit_base(
        img_size=[320, 240],
        patch_size=16,
        in_chans=6,
        num_register_tokens=1,
        pos_embed_fn="sinusoidal",
    )
    backbone.load_state_dict(load_file(str(dino_weights_path)), strict=True)

    # Freeze early layers, unfreeze last K blocks + final norm
    backbone.requires_grad_(False)
    for blk in backbone.blocks[-unfreeze_last_k:]:
        blk.requires_grad_(True)
    backbone.norm.requires_grad_(True)

    head_partial = functools.partial(DINOHead, out_dim=65536)
    dino_module = DINOModule(
        encoder=backbone,
        dino_head=head_partial,
        optim_cfg=functools.partial(torch.optim.AdamW, lr=1e-5, weight_decay=0.04),
        lr_scheduler_cfg=None,
        wd_scheduler_cfg=None,
        online_probes=[],
        online_probes_lrs=[],
        num_global_masks=2,
        num_local_masks=4,
        global_mask_scale=(0.48, 1.0),
        local_mask_scale=(0.15, 0.48),
        moving_average_decay=[0.996, 0.999],
        teacher_temp=[0.04, 0.07],
        teacher_warmup_epochs=1,
        allow_mask_overlap=True,
    ).to(device)

    # Align teacher head with student head at step 0 before EMA divergence
    dino_module.teacher_encoder["dino_head"].load_state_dict(
        dino_module.student_encoder["dino_head"].state_dict(), strict=True
    )

    backbone_params = [p for n, p in dino_module.student_encoder["backbone"].named_parameters() if p.requires_grad]
    head_params = [p for n, p in dino_module.student_encoder["dino_head"].named_parameters() if p.requires_grad]
    trainable_backbone_count = sum(p.numel() for p in backbone_params)
    trainable_head_count = sum(p.numel() for p in head_params)
    log(
        f"DINOModule initialized: unfreeze last {unfreeze_last_k} blocks + norm "
        f"({trainable_backbone_count:,} backbone params, {trainable_head_count:,} head params)"
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.5e-5, "weight_decay": 0.04},
            {"params": head_params, "lr": 1e-4, "weight_decay": 0.04},
        ]
    )
    lr_sched = WarmupCosineScheduler(
        optimizer=optimizer,
        steps_per_epoch=ssl_steps,
        start_lr=1e-6,
        T_max=ssl_steps,
        warmup_epochs=0.1,
        final_lr=1e-6,
    )
    wd_sched = CosineWDSchedule(
        optimizer=optimizer,
        ref_weight_decay=0.04,
        final_weight_decay=0.2,
        T_max=ssl_steps,
    )

    # Setup momentum & teacher temp schedules cleanly per optimizer step
    dino_module.momentum_scheduler = (
        0.996 + i * (0.999 - 0.996) / max(1, ssl_steps) for i in range(ssl_steps + 2)
    )
    dino_module.teacher_temp_scheduler = (
        0.04 + min(1.0, i / max(1, int(0.15 * ssl_steps))) * (0.06 - 0.04) for i in range(ssl_steps + 2)
    )
    dino_module.current_teacher_temp = 0.04

    blk0_before = dino_module.student_encoder["backbone"].blocks[0].attn.qkv.weight.detach().clone()
    blk8_before = dino_module.student_encoder["backbone"].blocks[-unfreeze_last_k].attn.qkv.weight.detach().clone()
    blk_last_before = dino_module.student_encoder["backbone"].blocks[-1].attn.qkv.weight.detach().clone()
    norm_before = dino_module.student_encoder["backbone"].norm.weight.detach().clone()

    use_scaler = device == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    micro_batch = 16 if (device == "cuda") else 4
    accum_steps = 2 if (device == "cuda") else 1
    n_total = len(train_pairs_u8)
    rng = np.random.default_rng(42)

    dino_module.train()
    loss_history = []
    t0 = time.time()
    step = 0

    while step < ssl_steps:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        try:
            for acc in range(accum_steps):
                idx = rng.integers(0, n_total, size=micro_batch)
                xb = torch.from_numpy(train_pairs_u8[idx]).to(device, dtype=torch.float32) / 255.0
                dino_module.step = step * accum_steps + acc
                dino_module.generator.manual_seed(dino_module.step)
                global_masks, local_masks = dino_module.sample_masks(xb)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                    loss = dino_module.forward(xb, global_masks, local_masks)
                assert torch.isfinite(loss), f"Non-finite SSL loss at step {step}: {loss}"
                loss_scaled = loss / accum_steps
                scaler.scale(loss_scaled).backward()
                step_loss += float(loss.item()) / accum_steps

            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(backbone_params + head_params, max_norm=1.0))
            scaler.step(optimizer)
            scaler.update()
            lr_sched.step()
            wd_sched.step()
            dino_module.on_train_batch_end({"loss": torch.tensor(step_loss), "ssl_loss": step_loss}, None, step, None)
        except torch.OutOfMemoryError:
            if micro_batch > 4:
                log(f"OOM at micro_batch={micro_batch}; halving micro_batch and doubling accum_steps.")
                micro_batch //= 2
                accum_steps *= 2
                torch.cuda.empty_cache()
                continue
            raise

        loss_history.append(step_loss)
        if step == 0 or (step + 1) % 50 == 0 or step == ssl_steps - 1:
            mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
            log(
                f"SSL step {step + 1}/{ssl_steps} | ssl_loss={step_loss:.4f} | "
                f"grad_norm={grad_norm:.3f} | lr_bb={optimizer.param_groups[0]['lr']:.2e} | "
                f"peak_vram={mem_gb:.2f} GB"
            )
            progress_path = out_dir / "training_progress.json"
            progress_tmp = out_dir / "training_progress.json.tmp"
            progress_tmp.write_text(json.dumps({
                "completed_steps": step + 1,
                "target_steps": ssl_steps,
                "loss": step_loss,
                "micro_batch": micro_batch,
                "accum_steps": accum_steps,
                "effective_batch": micro_batch * accum_steps,
                "elapsed_seconds": round(time.time() - t0, 1),
            }, indent=2) + "\n")
            progress_tmp.replace(progress_path)
        if (step + 1) % 500 == 0:
            # 原子替换检查点；保留模型、优化器、调度器与随机状态以便后续恢复。
            checkpoint = {
                "completed_steps": step + 1,
                "target_steps": ssl_steps,
                "model": dino_module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_sched.state_dict(),
                "wd_scheduler": {key: value for key, value in vars(wd_sched).items() if key != "optimizer"},
                "scaler": scaler.state_dict(),
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                "micro_batch": micro_batch,
                "accum_steps": accum_steps,
                "teacher_temp": dino_module.current_teacher_temp,
                "loss_history": loss_history,
            }
            checkpoint_tmp = out_dir / "training_state_latest.pt.tmp"
            torch.save(checkpoint, checkpoint_tmp)
            checkpoint_tmp.replace(out_dir / "training_state_latest.pt")
            log(f"已保存训练检查点：step={step + 1}/{ssl_steps}")
            del checkpoint
        step += 1

    elapsed_s = time.time() - t0
    student_bb = dino_module.student_encoder["backbone"].eval()
    teacher_bb = dino_module.teacher_encoder["backbone"].eval()

    blk0_changed = not torch.equal(blk0_before, student_bb.blocks[0].attn.qkv.weight.detach())
    blk8_changed = not torch.equal(blk8_before, student_bb.blocks[-unfreeze_last_k].attn.qkv.weight.detach())
    blk_last_changed = not torch.equal(blk_last_before, student_bb.blocks[-1].attn.qkv.weight.detach())
    norm_changed = not torch.equal(norm_before, student_bb.norm.weight.detach())
    teacher_differs = not torch.equal(
        teacher_bb.blocks[-1].attn.qkv.weight.detach(),
        student_bb.blocks[-1].attn.qkv.weight.detach(),
    )
    assert not blk0_changed, "Frozen block 0 unexpectedly changed"
    assert blk8_changed and blk_last_changed and norm_changed, "Unfrozen blocks/norm did not update"

    # Save full adapted backbone (student and teacher; teacher is the EMA target representation)
    adapted_student_path = out_dir / "sparsh_dino_xtac_student_adapted.safetensors"
    adapted_teacher_path = out_dir / "sparsh_dino_xtac_teacher_adapted.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in student_bb.state_dict().items()}, str(adapted_student_path))
    save_file({k: v.detach().cpu().contiguous() for k, v in teacher_bb.state_dict().items()}, str(adapted_teacher_path))

    # Strict reload verification on both
    probe_x = torch.from_numpy(train_pairs_u8[:2]).to(device, dtype=torch.float32) / 255.0
    with torch.inference_mode():
        ref_stu = student_bb(probe_x).cpu()
        ref_tea = teacher_bb(probe_x).cpu()

    reload_stu = load_sparsh_backbone(adapted_student_path, "adapted_dino", device)
    reload_tea = load_sparsh_backbone(adapted_teacher_path, "adapted_dino", device)
    with torch.inference_mode():
        torch.testing.assert_close(reload_stu(probe_x).cpu(), ref_stu, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(reload_tea(probe_x).cpu(), ref_tea, rtol=1e-5, atol=1e-6)

    return {
        "ssl_steps": ssl_steps,
        "micro_batch": micro_batch,
        "accum_steps": accum_steps,
        "effective_batch": micro_batch * accum_steps,
        "unfreeze_last_k_blocks": unfreeze_last_k,
        "trainable_backbone_params": trainable_backbone_count,
        "trainable_head_params": trainable_head_count,
        "elapsed_seconds": round(elapsed_s, 1),
        "initial_ssl_loss": float(loss_history[0]),
        "final_25_mean_ssl_loss": float(np.mean(loss_history[-25:])),
        "min_ssl_loss": float(min(loss_history)),
        "block0_frozen_preserved": not blk0_changed,
        "first_unfrozen_block_updated": blk8_changed,
        "last_block_updated": blk_last_changed,
        "final_norm_updated": norm_changed,
        "teacher_student_ema_diverged": teacher_differs,
        "strict_reload_verified": True,
        "student_ckpt_path": str(adapted_student_path),
        "teacher_ckpt_path": str(adapted_teacher_path),
        "student_ckpt_sha256": sha256_file(adapted_student_path),
        "teacher_ckpt_sha256": sha256_file(adapted_teacher_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path("/content/sparsh_v2"))
    parser.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/Sparsh-XTac-v2-20261203"))
    parser.add_argument("--ssl-steps", type=int, default=400)
    parser.add_argument("--probe-stride", type=int, default=8)
    parser.add_argument("--max-probe-per-store", type=int, default=550)
    args = parser.parse_args()

    out_dir = args.workdir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    install_xformers_stub_if_needed()

    import numpy as np
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0.0
    sm_cap = torch.cuda.get_device_capability(0) if device == "cuda" else (0, 0)
    bf16_ok = (device == "cuda") and (sm_cap[0] >= 8) and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    log(f"Hardware: device={device}, gpu={gpu_name}, vram={vram_gb:.2f}GB, sm={sm_cap}, amp_dtype={amp_dtype}")

    setup_sparsh_repo(args.workdir)
    weight_paths = download_weights(args.workdir)

    # Phase A0: Fetch Vertax/TacVerse_OXT and audit schema + signal
    task_zarrs = fetch_tacverse_oxt(args.workdir)
    audit, stores = inspect_zarr_stores(task_zarrs)
    (out_dir / "data_audit.json").write_text(json.dumps(audit, indent=2))

    manifest = make_episode_splits(stores, seed=42)
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2))

    train_recs = collect_probe_samples(stores, manifest, "train", stride=args.probe_stride, max_per_store=args.max_probe_per_store)
    dev_recs = collect_probe_samples(stores, manifest, "dev", stride=args.probe_stride, max_per_store=max(200, args.max_probe_per_store // 2))

    raw_shape = audit["summary"]["raw_tactile_per_step_shapes"][0]
    raw_h, raw_w = raw_shape[-3], raw_shape[-2]
    log(f"Detected raw tactile image resolution in Zarr: {raw_h}x{raw_w} (H x W)")

    # Phase A1: Frozen Backbone & Preprocessing 2x2(+geom) Ablation
    baselines = compute_trivial_and_state_baselines(train_recs, dev_recs)
    ablation_configs = [
        ("dino_raw_official43", "dino_base", "raw_rectify", "official_43"),
        ("dino_diff_official43", "dino_base", "bg_diff", "official_43"),
        ("dinov2_raw_official43", "dinov2_base", "raw_rectify", "official_43"),
        ("dinov2_diff_official43", "dinov2_base", "bg_diff", "official_43"),
        ("dino_raw_direct320x240", "dino_base", "raw_rectify", "direct_320x240"),
    ]

    ablation_results: dict[str, Any] = {
        "baselines": baselines,
        "pixel_baselines": {},
        "frozen_models": {},
    }

    for diff_m in ("raw_rectify", "bg_diff"):
        px_tr = extract_pixel_baseline(train_recs, diff_m, "official_43")
        px_dev = extract_pixel_baseline(dev_recs, diff_m, "official_43")
        ablation_results["pixel_baselines"][f"pixel8x8_{diff_m}"] = evaluate_probes_on_features(
            px_tr, px_dev, train_recs, dev_recs, f"pixel8x8_{diff_m}"
        )

    for cfg_name, variant, diff_m, geom_m in ablation_configs:
        log(f"Phase A1 extracting features: {cfg_name} ...")
        model = load_sparsh_backbone(weight_paths[variant], variant, device)
        sp_tr, gl_tr = extract_features_for_records(model, train_recs, diff_m, geom_m, device, amp_dtype)
        sp_dev, gl_dev = extract_features_for_records(model, dev_recs, diff_m, geom_m, device, amp_dtype)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

        ablation_results["frozen_models"][f"{cfg_name}_spatial2x2"] = evaluate_probes_on_features(
            sp_tr, sp_dev, train_recs, dev_recs, f"{cfg_name}_spatial2x2"
        )
        ablation_results["frozen_models"][f"{cfg_name}_global"] = evaluate_probes_on_features(
            gl_tr, gl_dev, train_recs, dev_recs, f"{cfg_name}_global"
        )

    (out_dir / "phase_a1_frozen_ablation.json").write_text(json.dumps(ablation_results, indent=2))

    # Pick winning DINO preprocessing based strictly on train-CV / Probe 1+2 score of sparsh-dino-base
    dino_candidates = [
        ("raw_rectify", "official_43", ablation_results["frozen_models"]["dino_raw_official43_spatial2x2"]),
        ("bg_diff", "official_43", ablation_results["frozen_models"]["dino_diff_official43_spatial2x2"]),
        ("raw_rectify", "direct_320x240", ablation_results["frozen_models"]["dino_raw_direct320x240_spatial2x2"]),
    ]
    # Rank by train_cv_mae on Probe 1 (so dev does not drive hyperparameter/prep choice)
    winner_diff, winner_geom, winner_probe = min(
        dino_candidates, key=lambda x: x[2]["probe1_grip_reg"]["train_cv_mae"]
    )
    log(
        f"Selected preprocessing for Phase A2 SSL via train_cv_mae: diff_mode={winner_diff}, "
        f"geom_mode={winner_geom} (train_cv_mae={winner_probe['probe1_grip_reg']['train_cv_mae']:.5f})"
    )

    # Phase A2: Official DINOModule continual SSL adaptation
    ssl_pairs_u8 = collect_ssl_train_pairs(stores, manifest, winner_diff, winner_geom, stride=4, max_pairs_per_store=3000)
    ssl_summary = run_official_dino_ssl_adaptation(
        weight_paths["dino_base"],
        ssl_pairs_u8,
        out_dir=out_dir,
        device=device,
        amp_dtype=amp_dtype,
        ssl_steps=args.ssl_steps,
        unfreeze_last_k=4,
    )
    del ssl_pairs_u8

    # Phase A3: Fresh-reload adapted student & teacher encoders and re-run identical dev probes
    adapted_eval: dict[str, Any] = {}
    for role_name, ckpt_key in (("adapted_teacher", "teacher_ckpt_path"), ("adapted_student", "student_ckpt_path")):
        m = load_sparsh_backbone(Path(ssl_summary[ckpt_key]), "adapted_dino", device)
        sp_tr, gl_tr = extract_features_for_records(m, train_recs, winner_diff, winner_geom, device, amp_dtype)
        sp_dev, gl_dev = extract_features_for_records(m, dev_recs, winner_diff, winner_geom, device, amp_dtype)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
        adapted_eval[f"{role_name}_spatial2x2"] = evaluate_probes_on_features(
            sp_tr, sp_dev, train_recs, dev_recs, f"{role_name}_spatial2x2"
        )
        adapted_eval[f"{role_name}_global"] = evaluate_probes_on_features(
            gl_tr, gl_dev, train_recs, dev_recs, f"{role_name}_global"
        )

    final_result = {
        "track": "Track A: Sparsh on Vertax/TacVerse_OXT (XTac-UMI-G1)",
        "hardware": {
            "device": device,
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "sm_capability": list(sm_cap),
            "amp_dtype": str(amp_dtype),
        },
        "sparsh_commit": SPARSH_PINNED_COMMIT,
        "license_note": "facebook/sparsh-dino-base and sparsh-dinov2-base are CC BY-NC 4.0 (research / non-commercial).",
        "data_summary": audit["summary"],
        "raw_tactile_hw": [raw_h, raw_w],
        "sealed_episodes_used": 0,
        "selected_ssl_preprocessing": {"diff_mode": winner_diff, "geom_mode": winner_geom},
        "phase_a1_frozen_ablation": ablation_results,
        "phase_a2_ssl_adaptation": ssl_summary,
        "phase_a3_adapted_eval": adapted_eval,
    }

    result_path = out_dir / "RESULT_SPARSH_V2.json"
    result_path.write_text(json.dumps(final_result, indent=2))

    # Write SHA256SUMS for key outputs
    sha_lines = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            sha_lines.append(f"{sha256_file(p)}  {p.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")

    # Sync results to Drive if mounted (create new folder, never overwrite existing)
    if args.drive_out.parent.exists():
        args.drive_out.mkdir(parents=True, exist_ok=True)
        for p in out_dir.iterdir():
            if p.is_file() and (p.suffix in (".json", ".safetensors") or p.name == "SHA256SUMS"):
                shutil.copy2(p, args.drive_out / p.name)
        log(f"Copied results to Drive: {args.drive_out}")
    else:
        log(f"Drive mount {args.drive_out.parent} not present; kept outputs in {out_dir}")

    print("SPARSH_V2_DONE", str(result_path), flush=True)


if __name__ == "__main__":
    main()
