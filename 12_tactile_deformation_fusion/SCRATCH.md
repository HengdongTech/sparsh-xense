# TacVerse 全模型从零训练

入口为 [scratch.py](scratch.py)。这个版本随机初始化 Sparsh ViT-B/16、32×32 居中 CNN 和融合头。训练输入只有六通道预处理差分图、背景黑点起点和自动跟踪的位移标注。它使用旧工程中定义的网络结构、输入缓存和数据划分，没有加载预训练参数、P0 特征或以前的 CNN 权重。

## 数据与任务

这是黑点位移监督训练。TacVerse 大缓存中，当前已准备好逐点标注的训练子集有 2,048 对输入、227,815 个有效点，验证集有 448 对输入、50,855 个有效点。每轮使用整个带标注的训练子集。其余无逐点标注的帧没有用于本轮。一次输入由 t 和 t−3 时刻相对背景的差分图组成。局部窗口由已知起点在当前批次裁出。随机水平和垂直翻转同步作用于整帧、起点和位移向量。与冻结版不同，融合输出层采用小幅随机初始化，使全局分支从第 1 步开始接收梯度。

优化目标为加权融合位移损失、0.5 倍加权局部位移损失和 0.15 倍热图交叉熵。AdamW 三组峰值学习率分别为 ViT 0.0001、局部 CNN 0.002、融合头 0.0006。前 10% 步数预热，随后按余弦衰减，批量 16。按验证集大位移 EPE 加 0.3 倍运动点 EPE 和虚动率惩罚选轮。验证集没有超过 12 px 的有效参考点，不能直接按这一档选轮。

## 在 holdon2 上复现

在独立工作树的本目录执行。依赖原工程的虚拟环境、ViT 实现、deformation_20270102/centered.py、标注文件及 ssl_pairs_u8.npy。以下命令会创建新的实验目录。短测失败时停止，正式训练另启进程并重新按种子初始化。

```bash
set -eu
P="$HOME/Projects/TacVerse-xtac-umi-g1-head-view"
PY="$P/.venv/bin/python"
J=$(mktemp -d "$P/fusion-scratch.XXXXXX")
"$PY" -m unittest -v test_fusion test_scratch
"$PY" -u scratch.py --project "$P" --output "$J/smoke" --smoke
test -s "$J/smoke/passed.json"
"$PY" -u scratch.py --project "$P" --output "$J/train" --epochs 20 --batch 16 --seed 20270102
"$PY" -u compare_scratch.py --project "$P" --run "$J"
"$PY" -u transfer_scratch.py --project "$P" --run "$J"
```

短测对同一批次连续更新 8 次，要求损失下降、三路梯度有限且非零，核验图块投影、12 个 Transformer 块的 QKV、CNN 卷积、融合头的全局投影和输出层均发生更新。另起一次随机初始化再重载短测权重，验证两次预测一致。正式训练不读取短测权重。每轮首步再核验更新，选定模型保存在 train/best.pt，每 5 轮更新 train/latest.pt。训练结束后才在两套测试分区打分。

[对照脚本](compare_scratch.py) 会重载最佳模型、逐点复现预测、比较同一网络的局部输出及先前的 32×32 CNN，并按采集序列配对重抽 5,000 次。旧 CNN 只作为评估对照。全局表征单独使用 P0 同规格的位移 MLP 重新拟合。该脚本依赖原有 deformation_20270102 与 encoder_p0_20270101 的评估文件。

[迁移脚本](transfer_scratch.py) 冻结新全局骨干，使用历史 GelSight Mini 的第 1–3 批拟合滑移和力读出，第 4 批验证，第 5、6 批回归测试。GelSight 数据不会更新 TacVerse 模型。实际夹爪闭环操作仍需单独验证。
