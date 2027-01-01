#!/bin/bash
# 汇总所有统计并归档原图、逐点数据和结果。在运行目录执行。
set -eu
test -f done.eval
test -f done.low
test -s saturation.json
test -s dense.json
bash launch.sh export.py images scores
cp dense.json dense_*.npy saturation.json selected.json latency.json config.json curve.jsonl low_curve.jsonl cnn_curve.jsonl noise.json manifest.json study/
mkdir -p study/source
cp ./*.py ./*.sh study/source/
tar -czf study_full.tar.gz study points
sha256sum study_full.tar.gz > study_full.sha256
