# 复测与文件索引

## 本地核对

从 ZIP 解压后进入 `tacverse_eval_v2`，保留相对目录。双击 `case71.html` 可以切换历史和末帧图像。人工核验应先独立使用 `annotation/index.html`，避免受模型结果提示。请勿将自动计算或测试坐标用作人工标签。

- `python -B verify.py` 核验两个批次的统计和连续回放端点。输入使用 NumPy 的 NPZ，不需解压子文件。
- `python -B -m unittest -v test_eval` 运行 17 项回归测试，另需 OpenCV 与 SciPy。
- `node annotation/test_logic.cjs` 运行 4 组标注逻辑检查。
- `python -B export_tables.py` 从结果文件重建三份 CSV。空白表示缺失或不适用。新批次未运行直接位移头。
- `python -B timeseries.py` 与 `python -B timeseries.py --fresh` 从两份 `endpoints.npz` 重算时序统计。原始检测目录存在时，会优先读完整检测缓存。
- `test_paired.npz` 和 `fresh/points.npz` 各有 `columns` 与 `rows`。一行对应一个抽帧参考运动点，未匹配的 EPE 为 NaN。样本和点均从零计数，需与批次一起使用。逐帧文件内的 `states` 四个维度依次为起始点、采样方式（抽帧、连续）、路径（参考、原模型、CNN、低学习率浮点差分）、分量（横坐标、纵坐标、有效标志）。失配坐标是跟踪器内部状态，评分只能用有效标志为真的行。
- `paired.json` 是服务端 `compare.json` 的小型副本。超过 80 条的失配索引列表仅保留计数。所有比较指标均保留。汇总 CSV 的 `all` 表示两两共同匹配，`common_all` 表示要求主要方法全都匹配。时序表的 `fixed` 还固定两种采样方式下的参考位置。

## 在 holdon2 复跑

原工程位于 `~/Projects/TacVerse-xtac-umi-g1-head-view/`。原始评估环境、权重、样本、模型代码和 `launch.sh` 位于下一级的 `marker_study_20270101`。本次独立目录为 `marker_eval_v2_20270101`，上次审查缓存为 `review_marker_20270101_v1`。请在项目下另建一个同级目录，复制本包的 Python 和 Shell 脚本到新目录，使用原实验的工作目录和环境。以下命令按依赖顺序列出。

```bash
cd ~/Projects/TacVerse-xtac-umi-g1-head-view/marker_study_20270101
R=../marker_eval_v2_replay
bash launch.sh "$R/head.py"
bash launch.sh "$R/rerun.py"
bash launch.sh "$R/compare.py"
bash launch.sh "$R/saturation.py"
bash launch.sh "$R/dense.py"
bash launch.sh "$R/optical.py"
bash launch.sh "$R/continuous.py"
bash launch.sh "$R/timeseries.py"
bash launch.sh "$R/fresh.py"
bash "$R/fresh_sequence.sh"
```

`rerun.py` 导入原 `assess.py` 的数据读取和单条记录函数，并检查实际绑定的是本次 `markers.py`。分组汇总调用 `metrics.py`。原始权重和清单摘要见 `run_config.json`，新增批次方案见 `fresh/plan.json`。计划文件记录绝对路径，因此跨路径重跑需从空目录生成新计划，勿混用旧清单。连续回放脚本依赖原视频、PyAV、GPU、Linux 多进程和足够的共享内存。逐帧控制会重新计算同一批次的锚点并核验参考帧、模型输入、末帧及抽帧端点，补帧时保持共同锚点不变。

如需重新生成交互资料，从原始审查目录传入 `case.py` 所需的三张末帧 PNG。运行 `context.py` 需要 FFmpeg。用 `make_frames.py` 从包中 `frames.npz` 和 `annotation/start.png` 生成标注静态帧，视频文件仅作上下文。报告的离线页本身不依赖 Python。

## 解释范围

结果是 240×320 预处理图像中的像素误差。原模型来自 150 轮冻结检查点，本次没有重复训练前 150 轮。候选排序依赖自动参考、特征提取方式、阈值和时间采样，不保证迁移到机器人控制任务。所有新增检查点均单独存放。
