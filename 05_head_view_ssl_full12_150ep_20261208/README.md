# Sparsh DINO 全 12 层训练启动记录

**本轮算法是 Sparsh DINO。** Student 和 EMA Teacher 均采用 ViT-B/16；Student 学习 Teacher 的 65,536 维输出分布，主损失为视图配对交叉熵。IJEPA 的掩码特征预测目标没有用于本轮训练。

ViT 重建 decoder 是独立的在线探针：输入 detach 后的 Teacher patch 特征，使用自己的 AdamW 优化器计算重建 MSE；其梯度不更新编码器。因而加入重建监控后，主训练算法仍是 DINO。

2026-12-08 01:27（北京时间）已在实验室 RTX 4090 启动独立的 150 epoch 训练。正式训练进程 PID 为 1663803。启动记录是当时的快照，实时进度以远端日志为准。

初始 Git 进度快照采集于 **2026-12-08 01:31:44（北京时间）**，当时为第 68 步，原始快照保留在 [initial_progress_step68.json](results/initial_progress_step68.json)。下文曲线截至中断前；最新优化步骤状态见紧接的晚间更新。

## 150 epoch 优化步骤状态（12 月 8 日晚间更新）

北京时间 **23:45:31** 的 SSH 回传确认：`training_progress.json` 已到 **23,400 / 23,400 步、150 / 150 epoch**，最后一步时间为 **21:12:44**。最后一步训练 loss=25.5728，每配对 CE=2.1311、Teacher 熵=2.0460、KL=0.08507；最后一批有 106 对样本。此次查询的 GPU 占用约 874 MiB、利用率 0%。进度快照见 [training_progress.json](results/training_progress.json)。

**全部优化步骤已完成。** 随后读取最终 `COMPLETED.json`、验证和检查点保存记录的 SSH 请求超时，因此本提交不声称已核验最终保存文件，也不把下面截至第 90 个 epoch 的验证数值当作最终结果。尚需在网络恢复后核对最终检查点、完整验证历史及模型表现。

续训历史：**15:44:20** 成功恢复模型、两个优化器和随机状态，起始步为 14,135，恢复进程 PID=360239；15:45:43 已运行至第 14,154 步，GPU 利用率 100%；**18:59:42** 已到第 19,506 步、第 126 个 epoch，第 19,500 步检查点已成功保存。恢复发生在独立的 `tmux` 会话 `sparsh-dino-150ep`，总目标保持 150 epoch。

## 中断与曲线（2026-12-08 下午更新）

训练在 **10:07:41** 收到退出信号，并于 **10:07:51** 成功保存 `step=14135` 检查点；启动器随后记录退出码 `-9`。机器记录显示 **10:09 关机、10:16 重新启动**。日志不足以确定是谁发送了训练退出信号；此次检查未发现 CUDA OOM 的堆栈。15 点检查时 GPU 仅有桌面进程，训练已停止。

检查点成功读取，包含 Student、Teacher、decoder、两个 AdamW 优化器、center 及随机状态；batch 为 216，每 epoch 为 156 步，数据划分哈希与运行清单相符。已完成 90 个完整 epoch，停在第 91 个 epoch 内的第 95 步，剩余 **9,265 步**，恢复后的目标仍为总计 **150 epoch / 23,400 步**。

![截至 14,135 步的真实训练与验证曲线](figures/loss-step14135.png)

- 共 14,135 个连续训练观测点，无缺步；91 次固定验证面板记录。训练曲线的平滑线为向后 100 步均值，原始值保留在实验室日志。
- 首步训练 loss 为 124.8036，末步为 33.9953，末 100 步均值为 35.4013；loss 是 12 项交叉熵之和。
- 最后一次验证在 `step=14040`：每配对 CE=6.2572、Teacher 熵=4.2915、KL=1.9657，满足 CE=熵+KL。同期训练末 100 步平均每配对 CE=2.9501、KL=0.2565。两组使用不同样本和掩码；验证 KL 与训练 KL 的差距扩大，提示需要检查泛化，不能只凭训练 loss 下降判定效果。
- 验证重建 MSE=0.00025781，PSNR=35.8871 dB。重建 probe 的改善不能单独证明 DINO 表征或下游任务能力提高。

曲线数据摘要见 [loss-summary-step14135.json](results/loss-summary-step14135.json)，历史验证记录见 [validation.jsonl](results/validation.jsonl)，中断时进度见 [interrupted_progress_step14135.json](results/interrupted_progress_step14135.json)。

逐步原始数据见 [training_before_resume_step14135.jsonl](results/training_before_resume_step14135.jsonl)。可用 `scripts/plot_resume_loss.py --source <日志目录> --out <输出目录>` 重绘中断前的图；输入目录需有 `training.jsonl` 和 `validation.jsonl`，该绘图脚本固定核对 1 至 14,135 步的连续性。

## 本轮训练设置

- 训练集：33,586 对；验证集：4,182 对；测试集：4,232 对。14 个任务均纳入，按任务内部的 episode 划分，同一个 episode 的全部手指和帧属于同一个集合。
- 每个 epoch 无放回遍历训练缓存一次，每 epoch 156 步，总计 23,400 步；每个 epoch 最后一批为 106 对。原缓存共 42,000 对，每任务最多采样 3,000 对，150 epoch 的定义针对训练缓存。
- batch=216，梯度累积为 1，常规优化步的有效 batch=216。实测 batch=256 能运行，但剩余显存仅约 1.24 GiB；248 达到预设显存余量门槛，正式训练再预留约 10% batch 余量。216 已通过最大 global/local 视图下的连续 12 步完整压力测试。
- 使用 BF16、PyTorch SDPA 和 Student 激活检查点。batch 压力测试包括反向传播、AdamW 状态和重建探针；216 的张量峰值约 14.99 GiB，测试结束空闲约 3.76 GiB。
- 全部 12 个 Transformer block 和最终 LayerNorm 可训练；patch embedding 与 register token 保持冻结；Teacher 使用 stop-gradient 和 EMA。
- AdamW；学习率从 1e-5 线性 warmup 30 epoch 至 1e-4，之后 cosine 降至 1e-6；权重衰减 cosine 0.04→0.4，bias 等一维编码器参数不施加权重衰减；EMA 固定为 0.998。
- Teacher 温度在前 10 epoch 从 0.04 线性升至 0.07；Student 温度为 0.1；center 动量为 0.9，每优化步更新一次。
- 使用 2 个 global 和 4 个 local 视图。DINO loss 为 12 项交叉熵之和，含相同 global 视图配对；日志同时记录单配对 CE、Teacher 熵及 KL。
- 使用用户接受的上游 ViT 重建 decoder：4 个 block、192 维特征、6 通道输出。它读取 detach 后的 Teacher patch 特征，使用独立 AdamW，重建梯度不更新编码器。
- 每 epoch 在固定的 448 对验证面板上记录重建 MSE、PSNR、CE、Teacher 熵及 KL，并保存两帧的真值/重建对照图。测试集合保留。
- 初始化使用官方 `dino_vitbase.safetensors` 基座；DINO head 重新初始化并复制给 Teacher。这是独立的新实验。预训练权重对应 ViT-B/16，因此保留 /16；与论文表中的 /14、8 张 A100 及其 batch 设置存在差异。

预检已确认：12 个 block 全部发生更新，Teacher 不求梯度，重建梯度未泄漏至 Student；训练两步后保存检查点，在新进程中恢复模型、两个优化器与随机状态，成功继续完成第三步。

远端运行目录：

```text
/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261208-full12-150ep
```

主要文件：`train.log`、`training.jsonl`、`training_progress.json`、`validation.jsonl`、`reconstruction_latest.png`。每 epoch 或每 250 步原子保存 `training_state_latest.pt`，验证重建 MSE 改善时导出 `best_student_backbone.safetensors` 和 `best_teacher_backbone.safetensors`。

在远端终端查看：

```bash
cd /home/holdon/Projects/TacVerse-xtac-umi-g1-head-view
tail -f ssl-run-20261208-full12-150ep/train.log
```

训练进程已经退出时，可用相同环境和原脚本从最近检查点继续；先确认没有同一训练的进程正在运行：

```bash
cd /home/holdon/Projects/TacVerse-xtac-umi-g1-head-view
.venv/bin/python -u train_sparsh_150.py train
```

## 归档文件

- [训练脚本](scripts/train_sparsh_150.py)与[启动器](scripts/launch_sparsh_150.py)。
- [实际配置](results/config.json)、[batch 实测及选择](results/batch_selection.json)。
- [进程重启恢复预检](results/preflight_result.json)、[全部 12 层更新检查](results/gradient_update_check.json)。
- [固定数据划分](results/split_manifest.json)、[逐样本来源清单](results/sample_manifest.json)。
- [训练进度快照](results/training_progress.json)、[验证指标快照](results/validation_latest.json)。两个文件均为归档时刻记录，验证指标中的 `step` 表明它对应哪个检查点。
- `SHA256SUMS`：本目录归档文件的完整性校验值，不包含该校验文件自身。

配置中的基座权重 SHA-256、数据清单 SHA-256、源码固定 commit 和脚本 SHA-256 用于核对运行来源。当前归档含全部优化步骤完成的进度快照，但不含模型权重；最终保存核验状态见晚间更新。

## 部署依赖

这两个脚本是实验室实际运行脚本的快照，包含机器路径。训练入口还从运行根目录导入上一轮的 `run_sparsh_xtac_v2_train_20261207.py` 和 `train_head_view_ssl_resilient.py`；所需文件在 [`04_head_view_ssl_20261207/scripts/`](../04_head_view_ssl_20261207/scripts/)。基座文件、14 个任务数据集、`revisions.tsv`、`sparsh-fee6a05/` 上游源码及 `ssl-run-20261207/ssl_pairs_u8.npy` 缓存须预先准备。

迁移时需要统一调整训练脚本的 `ROOT`、`OLD`、`BASE`、`DEFAULT_OUT` 与启动器的 `OUT`，并使用新的输出目录。启动器先等待 `batch_selection.json`，再依次执行两步训练、重启恢复到第三步，检查通过后启动正式训练；batch 选择由 `train_sparsh_150.py benchmark` 生成。已有正式训练进程运行时，应直接查看其日志。

恢复检查确认了模型、优化器与随机状态的加载及后续更新；未验证 GPU 内核在不同进程间的逐位一致性。EMA 固定为 0.998，Teacher 温度和学习率等调度由全局步数重建，center 每优化步即时更新，无待处理的异步 center 统计。
