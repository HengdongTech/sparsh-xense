#!/usr/bin/env bash
# 使用 NVMe 缓存 + 后台异步预取，从检查点恢复 TacVerse 全量 150 epoch 训练。
set -euo pipefail

TASK_ROOT=/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view
RUN_DIR="$TASK_ROOT/ssl-run-20261212-tacverse-2ep"
NVME_CACHE="/media/holdon/8493548EDD180707/sparsh-cache/ssl-run-20261212-tacverse-2ep/ssl_pairs_u8.npy"
LOG_FILE="$RUN_DIR/build.log"

cd "$TASK_ROOT"
exec 9>"$RUN_DIR/resume.lock"
flock -n 9 || { echo '同一轮恢复任务已经在运行。'; exit 1; }

if pgrep -f '[t]rain_sparsh_150' >/dev/null; then
    echo '已发现训练进程，请先安全停止原进程。'
    exit 1
fi

test -s "$RUN_DIR/training_state_latest.pt"
test -s "$NVME_CACHE"
test ! -f "$RUN_DIR/COMPLETED.json"

printf '\n[%s] 切换至 NVMe 缓存 + 异步预取恢复 TacVerse 全量 150 epoch 训练。\n' "$(date -Iseconds)" >> "$LOG_FILE"
"$TASK_ROOT/.venv/bin/python" -u "$TASK_ROOT/train_sparsh_150_fast.py" train \
    --out "$RUN_DIR" \
    --cache "$RUN_DIR" \
    --data-cache-file "$NVME_CACHE" \
    --prefetch-buffers 3 \
    --batch 216 \
    --epochs 150 >> "$LOG_FILE" 2>&1 &
TRAIN_PID=$!
printf '%s\n' "$TRAIN_PID" > "$RUN_DIR/training.pid"
printf '[%s] 已启动 NVMe 加速恢复训练，PID=%s。\n' "$(date -Iseconds)" "$TRAIN_PID"

set +e
wait "$TRAIN_PID"
RESULT=$?
set -e
printf '[%s] 恢复进程退出码=%s。\n' "$(date -Iseconds)" "$RESULT" >> "$LOG_FILE"
exit "$RESULT"
