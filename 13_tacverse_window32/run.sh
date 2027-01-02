#!/usr/bin/env bash
# 从本文件所在的源码目录启动，在独立目录中记录输入、训练和复测。
set -euo pipefail
P=$(realpath "${1:-$HOME/Projects/TacVerse-xtac-umi-g1-head-view}")
SRC=$(cd "$(dirname "$0")" && pwd)
PY="$P/.venv/bin/python"
if [ ! -x "$PY" ]; then echo '找不到训练工程的 Python 环境' >&2; exit 1; fi
if [ -n "${2:-}" ]; then
    mkdir -- "$2"
    R=$(realpath "$2")
else
    R=$(mktemp -d "$P/window32-repeat.XXXXXX")
fi
echo "独立训练目录 $R"
cd "$SRC"
cp centered.py summarize_points.py prepare_windows.py train_window32.py evaluate_windows.py verify_result.py test_window32.py "$R/"
mkdir "$R/reference"
cp "$P/deformation_20270102/runs/window32/fit.json" "$R/reference/original_fit.json"
cp "$P/tenpct-fusion-20270102/train/comparison.csv" "$R/reference/fusion_comparison.csv"
cd "$R"
"$PY" -m unittest -v test_window32
"$PY" -u prepare_windows.py "$P" | tee prepare.log
"$PY" -u train_window32.py "$P" | tee train.log
"$PY" -u evaluate_windows.py "$P" run | tee eval.log
"$PY" -u train_window32.py "$P" 20270103 | tee repeat.log
"$PY" -u evaluate_windows.py "$P" run_20270103 | tee -a eval.log
"$PY" verify_result.py | tee verification.log
