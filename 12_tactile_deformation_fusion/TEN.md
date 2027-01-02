# 冻结 C 组骨干，用 TacVerse 训练分区的 10% 训练十轮

## 实验问题

固定 C 组第 3,720 步的全局 ViT，从随机初值联合训练一个 32×32 局部 CNN 和一个残差融合头，检验新方案能否降低大位移误差，同时维持运动点误差与近静止误报率。原有滑移、接触力读出均不接收新的融合特征，本次不重新拟合或测量这两项。

[逐层查看模型与梯度](../docs/tacverse_model.md)

![冻结全局 ViT，局部 CNN 和融合头联合训练](../docs/assets/tacverse_model.svg)

## 数据与选模

[查看样本划分、参考标签及误差定义](../docs/tacverse_data_flow.md)

![从 168 个任务分层抽样，验证选轮，两个测试子集独立评分](../docs/assets/tacverse_flow.svg)

在原有 501,944 对输入中，训练分区包括 401,759 对。先按任务分层，以最大余数法给 168 个任务分配 40,176 个名额，再用固定种子 20270102 在任务内无放回抽取。抽样不读取位移或预测。每轮都遍历相同的 40,176 对，重新打乱顺序，每批最多 32 对，保留最后 16 对。十轮共 12,560 步、401,760 次样本访问。训练对数按原工程索引统计，不能用来估算原始视频的小时数。

- [抽样与缓存](ten_data.py) 按原始帧对索引从六通道历史缓存读取像素，按块无损压缩并回读，载入时再次验证各块摘要。
- [划分核查](ten_split.py) 比较任务和采集序列编号，核查训练、验证与两组测试输入均无交叉。
- [训练标注](whole_labels.py) 从原视频抽取背景、t−3 和 t，通过自动跟踪获得位移。训练只使用抽中帧对的有效点。带有匹配失败或编号歧义的极端形变仍需要人工复核。
- [训练入口](ten_train.py) 使用与短测相同的初值，确认冻结权重摘要和可训练参数。每批对整帧、起点、位移做同步翻转。监督包括融合位移、局部位移和热图。前 628 步预热，之后按余弦衰减。每轮检查所有输入和点均已遍历，复核冻结权重的完整摘要。
- 验证集固定 448 对。每轮按大位移 EPE + 0.3 × 运动点 EPE + 20 × max(虚动率 − 0.0121, 0) 计算分数，越低越好，虚动率使用 0 到 1 的比例。验证集没有超过 12 px 的有效点，不能据此单独选择极端位移表现最好的模型。
- [测试与统计](whole_check.py) 在选模结束后，重载验证最优与第十轮权重并复核预测。按完整采集序列配对重抽 5,000 次。强变化集和留出集在此前的开发中已经使用，作为回归评估，无需根据本次测试更改选模轮次。

## 读表

同一行内所有误差均针对相同自动跟踪参考。以 320×240 预处理图像上的像素为单位。大位移点的参考位移长度超过 2 px，运动点超过 0.5 px。虚动率的分母为参考位移不超过 0.5 px 的点，分子为其中预测超过 0.5 px 的点。

| comparison.csv 的 key | 预测方式 |
|---|---|
| baseline | 原 32×32 CNN 八视图，保持原权重 |
| best、final | 验证最优、第十轮的融合模型单视图 |
| best_8、final_8 | 验证最优、第十轮的融合模型，局部位移做八视图还原平均，全局和热图保留原方向 |
| best_local8、final_local8 | 对应模型只取局部八视图位移，用于判断融合头额外贡献 |
| guarded | 仅在旧 CNN 预测位移超过 2 px 时切到 final_8。未访问参考位移，不能纠正旧方案漏报的运动 |

比较新旧方案时，优先看 best_8 相对 baseline 的配对差值。融合头本身的增量看 best_8 相对 best_local8。前者也受训练数据量、目标和初始化方式的影响。paired.csv 中 delta 为候选减对照，误差差值小于零表示候选更好。若 95% 区间跨零，现有样本不足以确定方向。遇到极端参考点稀少的分层，还需检查点数和采集序列数。

## 在 holdon2 复现

准备好原有历史缓存、C 组权重、标注和评估程序。完整的训练分区标注可以复用。若没有标注，请先按照 [全任务标注与短测](WHOLE.md) 生成 labels 和 smoke 两个目录。以下示例会创建新目录，保留已经训练的文件。

```bash
set -eu
P="$HOME/Projects/TacVerse-xtac-umi-g1-head-view"
D="$HOME/Projects/sparsh-xense-deformation/12_tactile_deformation_fusion"
PY="$P/.venv/bin/python"
J="$P/whole-fusion-20270102"
K=$(mktemp -d "$P/tenpct-fusion.XXXXXX")
cd "$D"
"$PY" -m unittest discover -v
cp ten_data.py ten_split.py ten_train.py whole_train.py whole_check.py whole_labels.py scratch.py fusion.py "$K/"
cd "$K"
mkdir smoke
cp "$J/smoke/passed.json" smoke/
"$PY" -u ten_data.py --project "$P" --out "$K"
"$PY" -u ten_split.py --project "$P" --work "$K"
"$PY" -u ten_train.py --project "$P" --labels "$J/labels" --work "$K"
```

运行目录里的 train/epoch_01.pt 到 epoch_10.pt 均为轻量权重。best.pt 为验证集选中轮次的副本，final.pt 为最后一轮的副本。用 whole_train.initialize 读取原 C 组骨干，再用 whole_train.restore 载入轻量权重。latest.pt 额外保存优化器与历史，复用原运行目录可从上一完整轮次恢复。不要把其他实验的断点拷到本次训练目录。

训练与复核完成后，可从分支目录运行以下命令生成逐轮、分层及逐点结果。

```bash
"$PY" "$D/ten_summary.py" --project "$P" --work "$K"
```
