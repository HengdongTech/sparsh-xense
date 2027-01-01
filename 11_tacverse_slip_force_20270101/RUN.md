# 数据、方法与复核

## 公开来源

使用 Meta 的 [GelSight Mini 力与滑移数据集](https://huggingface.co/datasets/facebook/gelsight-force-estimation)，来自 Sparsh / TacBench，数据许可为 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。下载版本固定为 `136db55485b6501605b1d2648ce0fe44740e302e`。参照 [Sparsh 的数据读取代码](https://github.com/facebookresearch/sparsh/blob/main/tactile_ssl/data/vision_based_forces_slip_probes.py) 和 [GelSight 配置](https://github.com/facebookresearch/sparsh/blob/main/config/data/gelsight_force.yaml)。本次使用自定义划分和预测头，结果不宜直接与官方榜单比较。

只用半球压头的六个批次。源文件按数据集公开的 SHA-256 清单核验，按文件编号拼接各批次中的图像。检查发现平头及尖头的图像索引数组比力与滑移标签多 5 帧，未确定一致的时间对应关系，故不计入结果。半球压头全部轨迹的索引、力、滑移标签等长，帧号连续，均为接触帧。测试不覆盖其他压头或无接触时的误报。

## 划分与输入

| 划分 | 批次 | 轨迹数 | 有效帧对 | 滑移正例 |
|---|---|---:|---:|---:|
| 训练 | 1、2、3 | 454 | 30,798 | 8,359 |
| 验证 | 4 | 152 | 11,255 | 2,802 |
| 测试 | 5、6 | 305 | 22,067 | 5,758 |

每条轨迹前 5 帧只可作历史输入，按同一轨迹的 t 和 t−5 拼成六通道差分图。背景是该批首个非接触帧，核验出现在选用的轨迹之前。评估当前时刻 t 的滑移标签与力，未使用未来图像或未来标签。跨划分已核对输入 JPEG 的字节摘要，无相同源帧。本次核对仅适用于下游划分，无法据此确认初始 Sparsh 所有预训练数据的来源与重叠情况。

图像为 240 × 320 RGB。冻结初始 Sparsh 和 TacVerse 第 150 轮 Teacher，主输入为 300 个图块向量的均值。各模型的特征标准化仅拟合训练集。其他对照含第 3 层、全局 register 向量、随机初始化骨干、网格像素均值及 15 维差分统计量。统计量包括两帧各 RGB 通道相对中性值的平均绝对偏差、标准差，以及两帧三个通道的平均绝对差。`elapsed` 仅以轨迹开始后的帧序号打分，用于观察时间进度本身能提供多少信息，不属于图像模型。

滑移分类与力估计分别拟合。主预测头是含截距的线性岭回归。附加 MLP 为 128、64 两个隐藏层，使用 GELU、0.1 dropout、AdamW，训练 18 轮。分类用类别平衡权重，验证 AUC 选正则或轮次，再用验证平衡准确率选阈值。力估计以验证集三维向量误差最小选参数。每项任务单独选参数，无力标签输入分类器。每个模型只用一个训练随机种子。

[原始计划](plan.json) · [参数选择与验证曲线](selection.json) · [完整评分与差值区间](results.json) · [权重复跑最大绝对差](replay_check.json) · [SDK 核对](sdk_summary.json)

## 如何复核

解压后在本目录运行 `python -B verify.py`，仅需 NumPy。它从 `trace_stats.npz` 复算测试混淆矩阵、平衡准确率、F1 和力误差，从 `sdk_predictions.csv` 检查 SDK 结果。用 `sha256sum -c SHA256SUMS` 检查文件，运行 `python -B chart.py` 可重画图表，需 Matplotlib 与 Noto Sans CJK 字体。AUC、平均精确率、详细分位数和完整读出模型重放需要服务器上的逐帧分数与特征。

在 holdon2 的 `~/Projects/TacVerse-xtac-umi-g1-head-view/slip_force_20270101/` 下，`encoded/` 包含冻结特征，`predictions.npz` 为测试逐帧预测，`probe_weights.pt` 包含 32 个读出模型以及特征标准化参数，决策阈值见 `selection.json`。完整图像、逐帧特征与权重保留在服务器，未放入便携复核包。

完整复跑需原工程、先前的 `teacher_repr_20270101` 特征及原始数据。为保留原记录，可将脚本放入一个新建同级目录，按以下顺序在原实验工作目录运行。原工程的 `launch.sh` 依赖工作目录。首次下载需要网络，`fetch.py` 仅下载处理后的图像分片与标签。

```bash
cd ~/Projects/TacVerse-xtac-umi-g1-head-view/marker_study_20270101
D=../slip_force_replay
bash launch.sh "$D/fetch.py"
bash launch.sh "$D/fetch.py" --rest
bash launch.sh "$D/extract.py"
bash launch.sh "$D/probes.py"
bash launch.sh "$D/score.py"
bash launch.sh "$D/check_weights.py"
bash launch.sh "$D/rotate.py"
bash launch.sh "$D/sdk.py"
bash launch.sh "$D/verify.py"
```

原日志中分片下载曾超时，重试后成功，所有参与计算的数据均通过摘要核验。主测试结果与后续轮换结果在不同文件中保存。
