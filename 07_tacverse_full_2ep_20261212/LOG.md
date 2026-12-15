# TacVerse 全量预处理与 150 epoch 训练日志

更新于 2026-12-15 22:59（北京时间）。训练已于 12 月 15 日中断后恢复并切换至 NVMe 缓存 + 异步预取，当前运行至第 29 个 epoch，**step 53678 / 279000**。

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

索引先写成 `pair_index.jsonl`（slot、dataset、episode、side、finger、frame），再分配 `ssl_pairs_u8.npy`，形状 `(501944, 6, 320, 240)`。`cache_complete.json` 在 20:49:11 写出，501944 对全部写完。

## 划分

20:49:38 已按 `pair_index.jsonl` 写出 `split_manifest.json`。同一个 episode 的四指进同一个集合。种子是 `sha256(任务名)[:8] + 20261208`。episode 不少于 3 个的任务：10% 测试，接下来 10% 验证，其余训练。少于 3 个 episode 的 4 个任务全部进训练：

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

20:49:11 缓存写完。构建进程日志先打了 `start 2-epoch training`，启动命令行也还是 `--epochs 2`，因为这个进程是改脚本之前拉起来的。训练脚本读了 `target_epochs.txt`（内容 `150`）再写配置。`config.json` 里 `epochs` 是 150，`total_steps` 是 279000。

| 项 | 值 |
|---|---|
| 启动 | 2026-12-12 20:49:45 +0800 |
| 训练 PID | 4146024 |
| 构建 PID | 3761989（等训练子进程） |
| 记录时刻 | 21:06:26，step 227 / 279000，epoch 1 / 150 |
| 第 227 步 | 4.16 秒，CE 10.6902，KL 0.3918，重建 MSE 0.041761，学习率 1.036e-5 |
| 已跑步平均 | 4.41 秒/步（227 步，已用 1001 秒） |
| 显存峰值 | 14.98 GiB，此后没有再升高 |
| 重建 MSE | step 0 为 0.323363；step 100 为 0.144372；step 200 为 0.054540；step 227 为 0.041761 |
| step 0 验证 | 448 样本，重建 MSE 0.3233632573059627，PSNR 4.9031 dB。权重尚未更新 |
| 第 1 步检查 | 12 个 block 都已更新。Teacher 不需要梯度。探针梯度没有回到编码器 |

日志在 `build.log`。逐步指标在 `training.jsonl` 和 `training_progress.json`。配置在 `config.json`，划分在 `split_manifest.json`。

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

到 step 227，步时停在 4 秒上下，没有降到 12 月 8 日那次后期的约 2 秒。按现在的 4.41 秒/步，剩下 278773 步大约 **341 小时（14.2 天）**，从 21:06 起算大约在 **12 月 27 日凌晨**。这个平均还不包含检查点：第一次写 `training_state_latest.pt` 在 step 250。每个 epoch 结束的验证也会再加时间。

查看：

```bash
tail -f /home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261212-tacverse-2ep/build.log
```


## 2026-12-15 中断、恢复与 NVMe 异步预取优化

### 1. 上午中断与首次恢复（HDD）

- **中断**：原训练进程（PID `4146024`）从 `2026-12-12 20:49:45` 持续运行约 61.6 小时，于 **`2026-12-15 10:27:51`** 完成 epoch 26 验证（step `48360`，重建 MSE `0.0001122`，PSNR `39.50 dB`）并完整写出 `training_state_latest.pt` 与最佳权重后，在 `10:28:06` 收到 `SIGKILL`（信号 9）退出（系统日志未见 OOM 记录）。
- **HDD 恢复**：`17:45:20` 通过 [resume_tacverse_150.sh](scripts/resume_tacverse_150.sh) 在独立 `tmux` 会话 `sparsh-tacverse-150` 从 `step=48360` 恢复（PID `4057512`），`step=48361` 梯度检查通过；运行至 epoch 28 中段（`step=51180`），期间 epoch 27 验证（`step=50220`）刷新最佳重建 MSE 至 `0.0001112`（PSNR `39.54 dB`）。

### 2. I/O 瓶颈诊断与方案 B 改造（NVMe + 异步预取）

- **瓶颈原因**：`ssl_pairs_u8.npy` 体积 215.4 GiB 超过本机 62 GiB 内存，无法常驻页缓存；文件位于 `/dev/sda`（8TB SATA 机械硬盘 `WUS721208BLE6L4`），且原 `train_sparsh_150.py` 主线程同步随机读取每 batch 216 样本（~95 MiB），导致 `nvidia-smi dmon` 实测 GPU SM 利用率呈 `1% ↔ 100%` 锯齿波动，平均仅约 **40%**，步时长期停在 `~4.4–4.8 秒/步`。
- **NVMe 缓存迁移**：将本机 Samsung 990 PRO 2TB 数据分区 `/dev/nvme0n1p4`（内核 `ntfs3` 读写挂载于 `/media/holdon/8493548EDD180707`，剩余可用 >1 TB）用于存放缓存副本：
  - 目标路径：`/media/holdon/8493548EDD180707/sparsh-cache/ssl-run-20261212-tacverse-2ep/ssl_pairs_u8.npy`（原 HDD 缓存保留未动）。
  - 校验通过：字节数 `231,295,795,328` 完全一致，17 处随机索引抽检逐像素一致；NVMe 随机读 216 样本 batch 耗时 **`0.165 秒`**（相比 HDD 的 ~2.5–3.0 秒提速约 15–18 倍）。
- **异步预取脚本**：新增 [train_sparsh_150_fast.py](scripts/train_sparsh_150_fast.py)（SHA256 `2b19da725edfc6a13472ec2190fe9016a6de6446d2043134a38f9838ad2c05cf`）与启动脚本 [resume_tacverse_150_nvme.sh](scripts/resume_tacverse_150_nvme.sh)，保留原 [train_sparsh_150.py](../05_head_view_ssl_full12_150ep_20261208/scripts/train_sparsh_150.py) 与 `config.json` 不动：
  - 后台线程 `EpochPrefetcher` + 3 块复用 pinned `uint8` 缓冲，按磁盘偏移升序读取后严格还原原始批次顺序，仅传输 `uint8` 到 GPU 后再转 `float32` 除以 `255.0`（已通过逐比特一致性单元测试）。
  - 模型结构、优化器、学习率/WD/温度日程、RNG 种子与检查点格式与原脚本完全一致；运行时元信息记录在运行目录的 `fast_io_runtime.json`。

### 3. 切换恢复与实测进度

`21:24:21` 向旧进程发送 `SIGTERM`，在 `step=51180` 安全落盘退出；`21:39:48` 启动 NVMe 加速续训（PID `4064518`，`tmux` 会话 `sparsh-tacverse-150`），`step=51181` 梯度检查确认 12 个 block 全部更新、Teacher 无梯度、探针梯度隔离。

| 项 | 值 |
|---|---|
| NVMe 续训启动 | 2026-12-15 21:39:48 +0800（从 step 51180 恢复） |
| 当前 PID / tmux | `4064518` / `sparsh-tacverse-150` |
| 记录时刻 | 2026-12-15 22:59:24，**step 53678 / 279000（epoch 29 / 150）** |
| 续训后进度 | 已完成 **2498 步**（用时 4776 秒，含检查点保存与 epoch 28 验证） |
| 平均步时（墙钟） | **`1.91 秒/步`**（纯计算稳态约 `1.86 秒/步`，对比 HDD `~4.5 秒/步` 提速约 **2.4 倍**） |
| GPU 实测 | SM 利用率 **`98%–100%`**，显存带宽 `72%–79%`，功耗 `426–441 W`，温度 `58–67°C`，显存峰值 `15.06 GiB` |
| 最新最佳验证 | epoch 28 / step `52080`（448 样本）：重建 MSE **`0.0001098`**，PSNR **`39.59 dB`**，CE `4.0371`，H `2.2304`，KL `1.8067` |
| 预计剩余时长 | 剩余 225322 步 × `1.91 秒/步` ≈ **5.0 天**（预计 **2026-12-20 晚间**完成，比原预计 12 月 27 日提前约 6–7 天） |

近几个 epoch 验证进展（448 样本面板）：

| epoch | step | CE | Teacher 熵 | KL | 重建 MSE | PSNR (dB) |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 46500 | 4.1217 | 2.3713 | 1.7504 | 0.0001153 | 39.38 |
| 26 | 48360 | 4.0517 | 2.2759 | 1.7758 | 0.0001122 | 39.50 |
| 27 | 50220 | 4.0809 | 2.2387 | 1.8422 | 0.0001112 | 39.54 |
| 28 | 52080 | 4.0371 | 2.2304 | 1.8067 | **0.0001098** | **39.59** |

> **运维注意**：训练期间请勿卸载 `/media/holdon/8493548EDD180707`。若机器重启，先挂载 `/dev/nvme0n1p4` 后执行 `resume_tacverse_150_nvme.sh` 即可从最新检查点续训。
