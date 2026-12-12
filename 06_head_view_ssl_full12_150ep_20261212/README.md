# Sparsh DINO 150 epoch 再训记录

记录时间：2026-12-12 19:43（北京时间）。这一轮在 19:49 收到退出信号，停在 step 246，检查点已保存。它用的是 12 月 7 日的 14 任务缓存，不是 TacVerse 全量。后续改到 `ssl-run-20261212-tacverse-2ep`。

12 月 8 日那一轮已经在 `ssl-run-20261208-full12-150ep` 跑完 23400 步。这一轮按同一套配置从官方基座重新开始，没有读取那次的 `training_state_latest.pt`，也没有改那次的权重。

## 运行

| 项 | 值 |
|---|---|
| 启动 | 2026-12-12 19:35:52 +0800 |
| PID | 3700812 |
| 输出目录 | `/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261212-full12-150ep` |
| 日志 | `train.log`、`training.jsonl`、`training_progress.json` |
| 记录时刻进度 | step 114 / 23400，epoch 1 / 150 |
| 记录时刻每步平均 | 4.042 秒（114 步，已用 461 秒） |
| 记录时刻显存峰值 | 14.98 GiB |
| 第 1 步 | CE 10.4003，KL 0.5087，重建 MSE 0.323412，5.19 秒 |
| 第 114 步 | CE 10.6748，Teacher 熵 10.5057，KL 0.1691，重建 MSE 0.114197，学习率 1.22e-5，4.16 秒 |

起步验证（step 0，权重尚未更新）重建 MSE 0.323513，PSNR 4.90 dB。

查看：

```bash
tail -f /home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261212-full12-150ep/train.log
```

## 预计时长

按记录时刻的平均步时 **4.042 秒/步** 估算。还剩 23286 步，约 **26.1 小时**。从 19:43 起算，步时如果保持不变，大约在 **12 月 13 日 21:50** 跑完。

这个数只含优化步。每个 epoch 结束会做一次 448 样本验证，并且每 250 步或 epoch 结束会写 `training_state_latest.pt`（上一轮这个文件约 1.7GB）。这些写入会再占一些时间，总墙钟会比 26.1 小时长一点。

## 配置

与 `ssl-run-20261208-full12-150ep/config.json` 相同。数据缓存仍是 `ssl-run-20261207/ssl_pairs_u8.npy`，形状 `(42000, 6, 320, 240)`。划分种子 20261208，按任务内 episode 划分。

| 项 | 值 |
|---|---|
| 训练 / 验证 / 测试 | 33586 / 4182 / 4232 |
| batch | 216，无梯度累积 |
| 每 epoch / 总步数 | 156 / 23400 |
| 优化器 | AdamW |
| 学习率 | 30 epoch 内从 1e-5 线性升到 1e-4，再余弦降到 1e-6 |
| 权重衰减 | 二维参数从 0.04 余弦增到 0.4；一维参数为 0 |
| EMA | 0.998 |
| Teacher 温度 | 10 epoch 内从 0.04 升到 0.07；Student 温度 0.1 |
| 视图 | 2 global（mask 0.48–1.0）+ 4 local（mask 0.15–0.48），允许重叠 |
| 损失 | 12 项交叉熵之和 |
| 结构 | ViT-B/16，输入 6×320×240，1 个 register token，768 维，DINO head 65536 |
| 可训练 | 12 个 block 和最终 LayerNorm；patch embed 与 register 冻结 |
| 探针 | DecoderImage，192 维、4 层、6 通道；Teacher 特征 detach，梯度不进编码器 |
| 精度 | bfloat16，Student block 激活检查点 `use_reentrant=False`，注意力 SDPA |
| 初始化 | `/home/holdon/Projects/sparsh-xense/01_checkpoints_and_colab_v2/base/dino_vitbase.safetensors` |
| 基座 SHA256 | `169262848300790daeba9f380d04c4873ec37ca25b034bb8db35e1c28cb6f956` |
| 上游 commit | `fee6a05a97330eca014b59c71ac41596fe3974a7` |

最佳 backbone 要等验证重建 MSE 下降后才会写出。完整训练状态留在运行目录，不进 git。
