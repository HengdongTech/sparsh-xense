# TacVerse 全量预处理与 150 epoch 训练日志

写于 2026-12-12 20:25（北京时间）。解码还在进行，训练还没开始。下面的进度以 `build.log` 最后一行 20:24:10 为准。

输出目录：`/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261212-tacverse-2ep`

构建进程 PID `3761989`，日志 `build.log`。缓存写完后同一进程启动训练，训练进程的标准输出也进这份日志。逐步指标另写 `training.jsonl` 和 `training_progress.json`。

## 预处理

数据根目录 `/home/holdon/Projects/TacVerse-full`。脚本 `build_tacverse_pairs.py` 按 `*/*/meta/info.json` 找任务，要求正好 168 个，然后把 `train_head_view_ssl_resilient.ROOT` 指到这个目录，用原来的 `plan_dataset` 抽样。

19:50:22 开始规划，19:51:24 规划结束：**501944** 对，缓存 **215.4 GiB**。19:51:28 开始解码，**2524** 个视频，**8** 个进程。

抽样规则：

- 四个触觉视频键：左右手各 `tactile_left`、`tactile_right`。
- episode 长度小于 8 帧的丢掉。当前帧从第 3 帧起，步长 4。上一帧是当前帧再往前 3 帧（30 fps 下是 0.1 秒）。背景是该段视频的起点，也就是 episode 第 0 帧。
- 每个 episode、每侧、每个指头先按 `per_ep_cap = max(30, 3000 // (episode 数 × 4) + 8)` 抽一截。一个任务超过 3000 对时，再沿计划均匀抽到 3000。
- 抽到的原始帧是 400×700×3。先做背景差：`(当前 − 背景) / 255 + 0.5`，截到 0–1，再乘 255 得到 uint8。宽大于高，所以顺时针转 90°，裁到 4:3，线性缩放到 320×240。当前帧和上一帧各 3 通道，拼成 `(6, 320, 240)` uint8。

166 个任务是 3000 对。不到 3000 的只有两个：

| 任务 | episode | 对数 |
|---|---:|---:|
| `taccap-g1/taccap-g1-assemble-burger` | 2 | 2624 |
| `taccap-g1/taccap-g1-remove-battery-cover` | 4 | 1320 |

索引先写成 `pair_index.jsonl`（slot、dataset、episode、side、finger、frame），再分配 `ssl_pairs_u8.npy`，形状 `(501944, 6, 320, 240)`。`cache_complete.json` 要等 501944 对全部写完才出现。写到一半的 npy 不能当训练集用。

20:24:10 的进度：视频 1150 / 2524，样本 289125 / 501944，约 147 对/秒。剩下约 21.3 万对，大约还要 **24 分钟**，缓存完成大约在 **20:48**。

## 划分

训练开始时按 `pair_index.jsonl` 写 `split_manifest.json`。同一个 episode 的四指进同一个集合。种子是 `sha256(任务名)[:8] + 20261208`。episode 不少于 3 个的任务：10% 测试，接下来 10% 验证，其余训练。少于 3 个 episode 的 4 个任务全部进训练：

- `taccap-g1/taccap-g1-assemble-burger`（2）
- `taccap-g1/taccap-g1-insert-shoelace-into-eyelets`（2）
- `taccap-g1/taccap-g1-match-number-cards`（2）
- `taccap-g1/taccap-g1-sort-go-stones`（2）

| 划分 | 样本 |
|---|---:|
| train | 401759 |
| val | 50221 |
| test | 49964 |

## 训练

还没开始。缓存完成后启动：

```bash
.venv/bin/python -u train_sparsh_150.py train \
  --out ssl-run-20261212-tacverse-2ep \
  --cache ssl-run-20261212-tacverse-2ep \
  --batch 216 --epochs 150
```

正在跑的构建进程是改脚本之前启动的，它内存里的启动参数仍可能是 `--epochs 2`，日志里也可能先打出旧的 “2-epoch” 字样。训练脚本在写 `config.json` 之前读 `target_epochs.txt`。这个文件现在的内容是 `150`，所以真正写入的 epoch 数是 150。

batch 216，无梯度累积。每个 epoch **1860** 步，150 epoch 共 **279000** 步。每个 epoch 无放回打乱训练集，随机种子 `20261208 + epoch`。

模型和超参与 12 月 8 日 `ssl-run-20261208-full12-150ep` 相同，从官方基座重新开始，不读那次的 `training_state_latest.pt`。

| 项 | 值 |
|---|---|
| 结构 | ViT-B/16，输入 6×320×240，1 个 register token，768 维，DINO head 65536 |
| 可训练 | 12 个 block 和最终 LayerNorm。patch embed 与 register 冻结 |
| 初始化 | `/home/holdon/Projects/sparsh-xense/01_checkpoints_and_colab_v2/base/dino_vitbase.safetensors`，SHA256 `169262848300790daeba9f380d04c4873ec37ca25b034bb8db35e1c28cb6f956`。DINO head 随机初始化后复制给 Teacher |
| 优化器 | Student 与重建探针各自 AdamW。二维参数做权重衰减，一维参数不做。梯度裁剪 1.0 |
| 学习率 | 前 30 epoch 从 1e-5 线性升到 1e-4，之后余弦降到 1e-6 |
| 权重衰减 | 0.04 余弦增到 0.4 |
| DINO | 2 个 global 视图，mask 比例 0.48–1.0；4 个 local 视图，0.15–0.48；允许重叠。Student 温度 0.1。Teacher 温度前 10 epoch 从 0.04 升到 0.07。EMA 0.998。center 动量 0.9。损失是 12 项交叉熵之和 |
| 探针 | `DecoderImage`，192 维、4 层、6 通道。Teacher patch token 先 LayerNorm 再 detach。验证面板 448 个样本，按重建 MSE 留最佳 epoch |
| 精度 | bfloat16。Student 的 12 个 block 用激活检查点（`use_reentrant=False`）。注意力 SDPA |
| 上游 | Sparsh commit `fee6a05a97330eca014b59c71ac41596fe3974a7` |

`schedules()` 里的总步数和 warmup 都按 150 个 epoch 乘每 epoch 步数。这一轮正好跑满 150 epoch，日程和停止步数一致。

step 0 先做一次验证，权重还没更新。之后每个 epoch 结束验证一次。重建 MSE 变好就覆盖 `best_teacher_backbone.safetensors` 和 `best_student_backbone.safetensors`。每 250 步或 epoch 结束写 `training_state_latest.pt`。

12 月 8 日那次稳定后大约 2 秒一步。279000 步按这个速度大约 **155 小时（6.5 天）**。若一步停在开头看到的 4 秒，大约 **310 小时（13 天）**。验证和检查点写入还要再加时间。从约 20:48 开训算，2 秒一步的话大约在 **12 月 19 日** 跑完。

查看：

```bash
tail -f /home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261212-tacverse-2ep/build.log
```
