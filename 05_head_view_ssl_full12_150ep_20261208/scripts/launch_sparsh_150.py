#!/usr/bin/env python3
"""完成 batch 测试后，验证两步训练及恢复第三步，再启动独立正式训练。"""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ssl-run-20261208-full12-150ep"
SCRIPT = ROOT / "train_sparsh_150.py"
PYTHON = ROOT / ".venv/bin/python"


def say(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S%z] ") + message, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "launcher.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (OUT / "launcher.pid").write_text(str(os.getpid()) + "\n")
    deadline = time.monotonic() + 1800
    while not (OUT / "batch_selection.json").exists():
        if time.monotonic() > deadline:
            raise RuntimeError("batch 测试未在 30 分钟内完成，请检查日志")
        time.sleep(5)
    selection = json.loads((OUT / "batch_selection.json").read_text())
    batch = selection["micro_batch"]
    smoke = OUT / "smoke-resume"
    smoke.mkdir(exist_ok=True)
    shutil.copyfile(OUT / "split_manifest.json", smoke / "split_manifest.json")
    for stop in (2, 3):
        say(f"开始短程验证：batch={batch}，目标累计 step={stop}")
        with (smoke / f"smoke_to_{stop}.log").open("w") as stream:
            subprocess.run([str(PYTHON), "-u", str(SCRIPT), "train", "--out", str(smoke),
                            "--batch", str(batch), "--limit-steps", str(stop)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    progress = json.loads((smoke / "training_progress.json").read_text())
    gradients = json.loads((smoke / "gradient_update_check.json").read_text())
    assert progress["step"] == 3 and progress["start_step"] == 2
    assert all(gradients["blocks_updated"].values())
    assert gradients["probe_encoder_grad_isolated"] and not gradients["teacher_requires_grad"]
    result = {"passed": True, "batch": batch, "resume_from_step": 2, "resume_completed_step": 3,
              "all_12_blocks_updated": True, "probe_encoder_grad_isolated": True,
              "training_checkpoint": str(smoke / "training_state_latest.pt"),
              "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "preflight_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    say("短程训练与进程重启恢复均通过，启动正式 150 epoch 训练。")
    with (OUT / "train.log").open("a") as stream:
        process = subprocess.Popen([str(PYTHON), "-u", str(SCRIPT), "train", "--out", str(OUT)],
                                   stdout=stream, stderr=subprocess.STDOUT)
        (OUT / "training.pid").write_text(str(process.pid) + "\n")
        code = process.wait()
    if code:
        raise RuntimeError(f"正式训练退出码={code}，请检查 train.log")
    say("正式训练进程已正常结束。")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        (OUT / "LAUNCH_ERROR.json").write_text(json.dumps({"error": str(error), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, ensure_ascii=False, indent=2) + "\n")
        raise
