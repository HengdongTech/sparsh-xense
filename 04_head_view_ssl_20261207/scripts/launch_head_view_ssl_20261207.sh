#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view
OUT="$ROOT/ssl-run-20261207"
cd "$ROOT" || exit 1
mkdir -p "$OUT"
# 锁由预检和训练子进程继承，避免重复启动占用 GPU。
exec 9>"$OUT/train.lock"
flock -n 9 || exit 0
if [ -f "$OUT/RESULT_HEAD_VIEW_SSL.json" ]; then
  echo "已有训练结果，退出以保留结果。"
  exit 0
fi
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export XFORMERS_DISABLED=1
if [ -f "$OUT/preflight/result.json" ]; then
  echo "PREFLIGHT_REUSE $(date -Is) 使用已通过的视频与 GPU 训练预检。"
elif "$ROOT/.venv/bin/python" -u "$ROOT/preflight_head_view_ssl.py"; then
  echo "PREFLIGHT_FINISHED $(date -Is)"
else
  status=$?
  echo "PREFLIGHT_FAILED $(date -Is) exit=$status"
  exit "$status"
fi
if [ -f "$OUT/preflight/result.json" ]; then
  echo "TRAIN_START $(date -Is)"
else
  echo "PREFLIGHT_FAILED 未生成预检结果。"
  exit 1
fi
if "$ROOT/.venv/bin/python" -u "$ROOT/train_head_view_ssl_resilient.py"; then
  echo "TRAIN_FINISHED $(date -Is)"
else
  status=$?
  echo "TRAIN_FAILED $(date -Is) exit=$status"
  exit "$status"
fi
