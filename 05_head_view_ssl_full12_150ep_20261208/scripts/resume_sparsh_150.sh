#!/usr/bin/env bash
# 从本轮已存在的检查点继续，禁止在缺少检查点时误从零训练。
set -euo pipefail
TASK_ROOT=/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view
RUN_DIR="$TASK_ROOT/ssl-run-20261208-full12-150ep"
cd "$TASK_ROOT"
exec 9>"$RUN_DIR/resume.lock"
flock -n 9 || { echo '同一轮恢复任务已经在运行。'; exit 1; }
if pgrep -f '[t]rain_sparsh_150.py train' >/dev/null; then
    echo '已发现训练进程，请查看原进程日志。'
    exit 1
fi
test -s "$RUN_DIR/training_state_latest.pt"
test ! -f "$RUN_DIR/COMPLETED.json"
printf '\n[%s] 从现有检查点恢复训练；目标总计 150 epoch。\n' "$(date -Iseconds)" >> "$RUN_DIR/train.log"
"$TASK_ROOT/.venv/bin/python" -u "$TASK_ROOT/train_sparsh_150.py" train --out "$RUN_DIR" >> "$RUN_DIR/train.log" 2>&1 &
TRAIN_PID=$!
printf '%s\n' "$TRAIN_PID" > "$RUN_DIR/training.pid"
printf '[%s] 已启动恢复训练，PID=%s。\n' "$(date -Iseconds)" "$TRAIN_PID"
# 保持锁直到训练退出；tmux 会话与 SSH 断开相互独立。
set +e
wait "$TRAIN_PID"
RESULT=$?
set -e
printf '[%s] 恢复进程退出码=%s。\n' "$(date -Iseconds)" "$RESULT"
exit "$RESULT"
