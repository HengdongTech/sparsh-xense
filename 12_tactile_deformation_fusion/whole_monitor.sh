#!/usr/bin/env bash
# 只等本次训练，成功后运行一次评估。所有文件留在实验子目录。
set -eu
project=$1
job=$2
cd "$job"
while [ ! -f train/complete.json ]; do
    if ! systemctl --user is-active --quiet whole-fusion-20270102-train; then
        [ -f train/complete.json ] || { echo '训练未正常完成，保留断点与日志'; exit 1; }
    fi
    sleep 30
done
exec "$project/.venv/bin/python" -u whole_check.py --project "$project" --work "$job"
