#!/usr/bin/env python3
"""One separately authorized CPU DINO update from the archived student; not a resume."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import run_sparsh_xtac_v2 as runner
from read_oxt_train_batch import (
    STUDENT_NAME, STUDENT_SHA, TASKS, bind_sparsh, checked_json,
    count_finite_tokens, read_train_batch, student_forward,
)


RUNNER_SHA = "7ea1e0aa7f829f7ef396997f1b1fbeed7e15284c4f016e70e002e26bc0de9c03"
PROJECT = Path(__file__).resolve().parents[1]


def budget_scope(task, episode, codec_sha, out):
    return {"route": "Sparsh-XTac-v2", "task": task, "episode": episode, "device": "cpu",
            "max_updates": 1, "student_sha256": STUDENT_SHA, "zip_sha256": TASKS[task][1],
            "codec_zarr3_sha256": codec_sha, "output": str(out.resolve())}


def check_budget(budget, scope):
    ref = budget.get("source_ref")
    if not isinstance(ref, str) or not ref.strip() or type(budget.get("max_updates")) is not int or any(
        budget.get(key) != value for key, value in scope.items()
    ):
        raise ValueError("owner budget does not authorize this exact one-update CPU attempt")


def check_project_gate():
    thread = os.environ.get("CODEX_THREAD_ID")
    pane = os.environ.get("ORCA_PANE_KEY")
    if (PROJECT / "HOLD").exists() or (PROJECT / "DONE").exists() or not thread or not pane:
        raise ValueError("project paused, complete, or outside the original locked pane")
    owner = (PROJECT / ".scheduled-active/owner").read_text().splitlines()
    if f"codex_thread={thread}" not in owner or f"terminal_pane={pane}" not in owner:
        raise ValueError("current thread and pane do not own the original lock")


def reload_in_new_process(repo, out, hashes):
    if set(hashes) != {"student", "teacher"}:
        raise ValueError("requires both saved encoder SHAs")
    bind_sparsh(repo)
    import torch

    torch.set_num_threads(2)
    finite = {}
    for role, digest in hashes.items():
        path = out / f"sparsh_dino_xtac_{role}_adapted.safetensors"
        if runner.sha256_file(path) != digest:
            raise ValueError(f"saved {role} SHA mismatch")
        model = runner.load_sparsh_backbone(path, "adapted_dino", "cpu")
        with torch.inference_mode():
            finite[role] = count_finite_tokens(model(torch.zeros(1, 6, 320, 240)), 1)
        del model
    return {"new_process_pid": os.getpid(), "synthetic_zero_input_finite_token_values": finite}


def update(archive, task, episode, zip_path, repo, codec_sha, budget_path, budget_sha, out):
    check_project_gate()
    if not __debug__ or runner.sha256_file(Path(runner.__file__)) != RUNNER_SHA:
        raise ValueError("wrong original runner or Python assertions disabled")
    out = out.resolve()
    if any(out.is_relative_to(path.resolve()) for path in (PROJECT, archive, repo)):
        raise ValueError("use a new private output directory outside project, archive and checkout")
    budget = checked_json(budget_path, budget_sha)
    check_budget(budget, budget_scope(task, episode, codec_sha, out))
    bind_sparsh(repo)
    batch, identity = read_train_batch(archive, zip_path, task, episode, codec_sha)
    forward = student_forward(archive, batch)
    check_project_gate()
    out.mkdir(mode=0o700)
    attempt = {"owner_budget_sha256": budget_sha, "original_runner_sha256": RUNNER_SHA,
               "input": identity, "pre_update_forward": forward, "status": "ATTEMPT_NOT_ACCEPTED"}
    (out / "ATTEMPT.json").write_text(json.dumps(attempt, indent=2, allow_nan=False))
    check_project_gate()
    pairs = batch.mul(255).round().byte().numpy()
    results = runner.run_official_dino_ssl_adaptation(archive / STUDENT_NAME, pairs, out, "cpu", None, ssl_steps=1)
    hashes = {role: results[f"{role}_ckpt_sha256"] for role in ("student", "teacher")}
    if results["ssl_steps"] != 1 or hashes["student"] == STUDENT_SHA:
        raise ValueError("missing encoder update evidence")
    child = json.loads(subprocess.check_output([sys.executable, "-B", __file__, "reload", str(repo),
                                               str(out), json.dumps(hashes)], text=True))
    receipt = {**attempt, "status": "CPU_ONE_UPDATE_NOT_A800_READY", "optimizer_updates": 1,
               "initialization": "archived_student_encoder_with_new_head_optimizer_scheduler_and_EMA",
               "update": results, "reload": child}
    encoded = json.dumps(receipt, indent=2, allow_nan=False)
    pending = out / ".receipt.tmp"
    pending.write_text(encoded + "\n")
    pending.rename(out / "RECEIPT.json")


def self_check():
    task = next(iter(TASKS))
    scope = budget_scope(task, 0, "1" * 64, Path("fixture"))
    good = {**scope, "source_ref": "fixture only"}
    check_budget(good, scope)
    invalid = [{"max_updates": value} for value in (0, 2, True)] + [
        {"episode": 1}, {"device": "cuda"}, {"output": "/tmp/elsewhere"}, {"source_ref": ""},
    ]
    for change in invalid:
        try:
            check_budget({**good, **change}, scope)
        except ValueError:
            continue
        raise AssertionError(f"invalid fixture passed: {change}")
    print(f"budget fixture 1/1; rejects {len(invalid)}/{len(invalid)}; no optimizer invoked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("update")
    for name in ("archive", "zip_path", "repo", "budget_path", "out"):
        run.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    run.add_argument("--task", choices=TASKS, required=True)
    run.add_argument("--episode", type=int, required=True)
    run.add_argument("--codec-sha", required=True)
    run.add_argument("--budget-sha", required=True)
    reload_cmd = commands.add_parser("reload")
    reload_cmd.add_argument("repo", type=Path)
    reload_cmd.add_argument("out", type=Path)
    reload_cmd.add_argument("hashes", type=json.loads)
    commands.add_parser("self-check")
    options = vars(parser.parse_args())
    match options.pop("command"):
        case "update":
            update(**options)
        case "reload":
            print(json.dumps(reload_in_new_process(**options)))
        case "self-check":
            self_check()


if __name__ == "__main__":
    main()
