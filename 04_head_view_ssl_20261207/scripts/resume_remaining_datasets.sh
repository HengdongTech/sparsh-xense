#!/usr/bin/env bash
set -uo pipefail

DEST=/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view
cd "$DEST" || exit 1

# 同一时刻只允许一个续传任务，SSH 断开不影响下载。
exec 9>"$DEST/resume-remaining.lock"
if ! flock -n 9; then
  echo "已有续传任务运行，退出重复任务。"
  exit 0
fi

export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HUB_ETAG_TIMEOUT=30
export HF_HUB_DISABLE_PROGRESS_BARS=1
# 原下载在 Xet 重建阶段失败，改用可断点续传的 HTTP 下载。
export HF_HUB_DISABLE_XET=1

STATE="$DEST/.resume-remaining-state"
mkdir -p "$STATE"
round=0
while true; do
  round=$((round + 1))
  failed=0
  total=0
  while IFS=$'\t' read -r repo rev name; do
    case "$name" in
      xtac-umi-g1-place-washer-with-tweezers|xtac-umi-g1-install-compression-spring-b|xtac-umi-g1-operate-tape-measure) ;;
      *) continue ;;
    esac
    total=$((total + 1))
    marker="$STATE/$name.$rev.ok"
    [ ! -f "$marker" ] || continue
    echo "START $(date -Is) $name revision=$rev round=$round"
    # 超时后保留已下载文件，下一轮继续；失败时先尝试其他数据集。
    if timeout --signal=TERM --kill-after=30s 2h /home/holdon/.local/bin/hf download \
      "$repo" --type dataset --revision "$rev" \
      --local-dir "$DEST/$name" --max-workers 4; then
      date -Is > "$marker"
      echo "OK $(date -Is) $name" | tee -a "$DEST/download.log"
    else
      status=$?
      failed=$((failed + 1))
      echo "RETRY $(date -Is) $name exit=$status"
    fi
  done < "$DEST/revisions.tsv"
  if [ "$total" -ne 3 ]; then
    echo "ERROR $(date -Is) 下载清单未匹配到三个目标数据集。"
    exit 1
  fi
  if [ "$failed" -eq 0 ]; then
    echo "DONE $(date -Is) 三个剩余数据集全部下载成功。"
    exit 0
  fi
  echo "WAIT $(date -Is) 60 秒后重试失败的数据集。"
  sleep 60
done
