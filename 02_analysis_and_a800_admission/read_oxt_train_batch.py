#!/usr/bin/env python3
"""Read one original Sparsh OXT train batch offline; never start an optimizer."""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

from run_sparsh_xtac_v2 import (
    SPARSH_PINNED_COMMIT, TACVERSE_OXT_ZIPS, build_six_ch_pair,
    install_xformers_stub_if_needed, load_sparsh_backbone, sha256_file,
)


TASKS = {task: (Path(name).name, digest) for task, name, digest in TACVERSE_OXT_ZIPS}
SPLIT_SHA = "910d2b53c90837a31ea4fc01736d85aafd177930a36f45cf79622d3159d692c4"
AUDIT_SHA = "2c83b3fed24c54fe7bee838782cf648ac755f85e9e59d5364a7d287b0e18c601"
STUDENT_NAME = "sparsh_dino_xtac_student_adapted.safetensors"
STUDENT_SHA = "3bff8f78edab4307e872159c96ddedd05a9efa9f9eadc473b982f2fdf04438d9"


def checked_json(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"SHA mismatch: {path}")
    return json.loads(path.read_text())


def select_frames(split, audit, episode):
    if episode not in split["train_episodes"] or any(
        episode in split[key] for key in ("dev_episodes", "sealed_episodes")
    ):
        raise ValueError(f"episode {episode} is not train-only")
    ends = audit["episode_ends"]
    start = ends[episode - 1] if episode else 0
    frames = list(range(start + 3, start + 3 + 16 * 4, 4))
    if frames[-1] >= ends[episode]:
        raise ValueError("episode too short for one 32-pair batch")
    return start, frames


def contract(archive, task, episode):
    split = checked_json(archive / "split_manifest.json", SPLIT_SHA)
    split = next(row for row in split["stores"] if row["task"] == task)
    audit = checked_json(archive / "data_audit.json", AUDIT_SHA)["tasks"][task]["zarr_stores"]
    if len(audit) != 1 or audit[0]["zarr_path"] != split["zarr_path"]:
        raise ValueError("audit/split store mismatch")
    audit = audit[0]
    start, frames = select_frames(split, audit, episode)
    return audit, start, frames


def check_codec(expected_sha):
    spec = importlib.util.find_spec("oxt_h264_codec")
    if spec is None or spec.origin is None or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("missing installed codec or owner-confirmed zarr3.py SHA")
    codec_file = Path(spec.origin).with_name("zarr3.py")
    if sha256_file(codec_file) != expected_sha:
        raise ValueError("installed OXT zarr3 codec SHA mismatch")


def bind_sparsh(repo):
    repo = repo.resolve(strict=True)
    git = ["git", "-C", str(repo)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != SPARSH_PINNED_COMMIT:
        raise ValueError("wrong Sparsh upstream commit")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--"], check=True)
    sys.path.insert(0, str(repo))
    spec = importlib.util.find_spec("tactile_ssl")
    locations = list(spec.submodule_search_locations or ()) if spec else []
    if not locations or Path(locations[0]).resolve() != repo / "tactile_ssl":
        raise ValueError("tactile_ssl did not resolve to the pinned checkout")
    install_xformers_stub_if_needed()


def read_train_batch(archive, zip_path, task, episode, codec_sha):
    audit, start, frames = contract(archive, task, episode)
    filename, zip_sha = TASKS[task]
    if zip_path.name not in (filename, f"{task}.zip") or sha256_file(zip_path) != zip_sha:
        raise ValueError(f"original OXT ZIP name/SHA mismatch: {zip_path}")
    check_codec(codec_sha)

    import oxt_h264_codec.zarr3  # noqa: F401
    import torch
    import zarr

    pairs, ids = [], []
    with zarr.storage.ZipStore(zip_path, mode="r") as store:
        root = zarr.open_group(store=store, path=Path(audit["zarr_path"]).name, mode="r")
        if root["meta"]["episode_ends"][:].tolist() != audit["episode_ends"]:
            raise ValueError("ZIP episode bounds do not match the original audit")
        key = "right_tactile_data_gripper"
        array = root["data"][key]
        schema = audit["schemas"][key]
        if list(array.shape) != schema["shape"] or str(array.dtype) != schema["dtype"]:
            raise ValueError("ZIP tactile schema does not match the original audit")
        ref = array[start]
        for frame in frames:
            cur, prev = array[frame], array[frame - 3]
            for finger, (img, prior, bg) in enumerate(zip(cur, prev, ref, strict=True)):
                pairs.append(build_six_ch_pair(img, prior, bg, "bg_diff", "official_43"))
                ids.append({"frame": frame, "previous": frame - 3, "background": start, "finger": finger})
    batch = torch.stack(pairs)
    if tuple(batch.shape) != (32, 6, 320, 240) or not bool(((batch >= 0) & (batch <= 1)).all()):
        raise ValueError("invalid train batch shape or pixel values")
    return batch, {"task": task, "episode": episode, "split": "train", "split_sha256": SPLIT_SHA,
                   "data_audit_sha256": AUDIT_SHA, "zip_sha256": zip_sha, "codec_zarr3_sha256": codec_sha,
                   "sparsh_commit": SPARSH_PINNED_COMMIT, "tactile_key": key,
                   "samples": ids, "shape": list(batch.shape), "optimizer_updates": 0}


def count_finite_tokens(output, batch_size):
    if tuple(output.shape) != (batch_size, 300, 768) or not bool(output.isfinite().all()):
        raise ValueError("invalid Sparsh tokens: expected finite [N,300,768]")
    return output.numel()


def student_forward(archive, batch):
    import torch

    path = archive / STUDENT_NAME
    if sha256_file(path) != STUDENT_SHA:
        raise ValueError("original student checkpoint SHA mismatch")
    torch.set_num_threads(2)
    model = load_sparsh_backbone(path, "adapted_dino", "cpu")
    with torch.inference_mode():
        finite = sum(count_finite_tokens(model(part), len(part)) for part in batch.split(4))
    return {"status": "REAL_TRAIN_BATCH_FORWARD_ONLY", "device": "cpu", "dtype": "float32",
            "student_sha256": STUDENT_SHA, "token_shape": [len(batch), 300, 768], "finite_values": finite}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("task", choices=TASKS)
    cli.add_argument("episode", type=int)
    cli.add_argument("--zip", type=Path, help="omitted: check original split/audit only")
    cli.add_argument("--sparsh-repo", type=Path)
    cli.add_argument("--codec-sha256", help="owner-confirmed SHA of the installed zarr3.py")
    cli.add_argument("--student-forward", action="store_true", help="strict cached student CPU forward; no optimizer")
    args = cli.parse_args()
    if args.zip is None:
        if args.student_forward or args.sparsh_repo or args.codec_sha256:
            cli.error("--zip is required to run the real-data path")
        _, start, frames = contract(args.archive, args.task, args.episode)
        print(json.dumps({"status": "METADATA_ONLY", "episode_start": start, "planned_frames": frames}))
    else:
        if args.sparsh_repo is None or args.codec_sha256 is None:
            cli.error("--zip requires --sparsh-repo and --codec-sha256")
        bind_sparsh(args.sparsh_repo)
        batch, receipt = read_train_batch(args.archive, args.zip, args.task, args.episode, args.codec_sha256)
        if args.student_forward:
            receipt["forward"] = student_forward(args.archive, batch)
        print(json.dumps(receipt))


if __name__ == "__main__":
    main()
