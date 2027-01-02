# 全局触觉与局部形变融合训练

[同一 10% 样本上的独立 CNN 对照](../13_tacverse_window32/README.md) 使用随机初始化的 32×32 局部网络，分别训练两个种子各 24 轮。详见[训练数据流和对照结果](../docs/tacverse_window32.md)。

**[冻结全局骨干，用 10% 训练帧对训练十轮](TEN.md)** 只更新新初始化的 CNN 和融合头。[全任务标注、短测和全量训练说明](WHOLE.md) 记录数据准备过程。

## 冻结全局 ViT，训练新 CNN 和融合头

[模型图解](../docs/tacverse_model.md) · [训练数据与评估](../docs/tacverse_data_flow.md)

![冻结 C 组 ViT，新 CNN 预测局部位移，融合头预测修正量](../docs/assets/tacverse_model.svg)

![固定抽取 40,176 对训练输入，十轮后比较验证最优和最后一轮](../docs/assets/tacverse_flow.svg)

## 其他实验设置

**[从随机初始化训练整套模型](SCRATCH.md)** 会同时更新全局 ViT、局部 CNN 和融合头。下文介绍冻结两个编码器的对照方案。

在已有 32×32 居中 CNN 的基础上，加入 C 组 Sparsh 的空间信息，能否进一步降低大位移误差，尤其是超过 12 px 时的误差？

## 实验设计

| 路径 | 输入或输出 | 训练状态 |
|---|---|---|
| C 组 Sparsh | 第 8 块缓存接回第 9–12 块，取末层图块均值、起点所在图块、双线性插值及位置 | 冻结 |
| 居中 CNN | 以背景黑点为中心的 32×32 六通道差分窗口，输出原方向热图和八视图平均位移 | 冻结 |
| 融合头 | 合并全局、图块和局部特征，预测二维位移修正量 | 更新 |

融合头的末层以零初始化。初始位移与原 CNN 一致，训练只更新修正量。基线与融合模型使用相同的有效点。训练按参考位移大小给点加权。0.5、2、4 px 为三个分界，四档权重分别为 1、5、16、24。所有 px 均为预处理后图像上的像素。

## 在 holdon2 上运行

原训练工程提供虚拟环境、模型定义、已冻结的权重和同一批输入的缓存。Git 分支只保存训练代码和测试。先进入独立工作树。

```bash
cd ~/Projects/sparsh-xense-deformation/12_tactile_deformation_fusion
P="$HOME/Projects/TacVerse-xtac-umi-g1-head-view"
PY="$P/.venv/bin/python"
"$PY" -m unittest -v test_fusion
"$PY" train.py --project "$P" --smoke --output "outputs/check-$(date +%Y%m%d-%H%M%S)"
```

冒烟模式在训练和验证分区各取前 32 帧，跑一轮，检查融合头参数更新、冻结分支无梯度及权重重载。冒烟模式的验证数字只用于检查程序。正式实验可执行以下命令。

```bash
"$PY" train.py --project "$P" --epochs 20 --seed 20270102 --lr 0.0003 \
  --output "outputs/fusion-$(date +%Y%m%d-%H%M%S)"
```

每次使用新目录。已存在的输出目录会被拒绝，避免覆盖模型。仅训练融合头，保存 `head.pt` 以及含原 CNN 基线、逐轮验证结果和所选轮次的 `metrics.json`。如果没有对应区间的参考点，指标为 `null`，查看时同时检查点数。

### 原工程依赖

- `encoder_p0_20270101/runs/C/teacher_step003720.safetensors` 为 C 组第 3,720 步权重。
- `deformation_20270102/prepare.py` 和 `centered.py` 分别负责原骨干构建及 32×32 CNN 推理，局部权重为 `deformation_20270102/runs/window32/model.pt`。
- `deformation_20270102/data/` 中需要 train、val 各自的 `.npz` 标签、`.json` 清单、`_tokens.npy` 前八块输出和 `_windows.npy` 对齐窗口。请保留原工程的 `marker_study_20270101` 和相应依赖。

正式训练只用 train 更新参数，按 val 的大位移 EPE 加 0.3 倍运动点 EPE 和虚动率惩罚选轮。虚动率按 0–1 比例记录，惩罚为超过 0.0121 的部分乘 20。原验证集没有超过 12 px 的有效参考点。评估极端形变前要另行锁定模型，再用带有该档样本的独立批次核对编号和误差。此处没有对机器人策略或滑移、力读出做联合训练。
