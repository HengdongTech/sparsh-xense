# TacVerse 全量 150 epoch

预处理、完整超参数、训练/验证损失审计、NVMe 加速与暂停/续训记录见 [LOG.md](LOG.md)；配置与验证快照归档在 [results/](results/)（[config.json](results/config.json)、[fast_io_runtime.json](results/fast_io_runtime.json)、[validation.jsonl](results/validation.jsonl)、[training_progress.json](results/training_progress.json)、[epoch_metrics.json](results/epoch_metrics.json)、[epoch_metrics.csv](results/epoch_metrics.csv)），训练曲线与最新重建图见 [figures/](figures/)（[loss_and_metrics_ep149.png](figures/loss_and_metrics_ep149.png)、[reconstruction_latest_ep148.png](figures/reconstruction_latest_ep148.png)）。

数据为 `/home/holdon/Projects/TacVerse-full` 全部 168 个任务（501,944 对），输出目录 `/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261212-tacverse-2ep`，目标 150 epoch / 279,000 步。

**当前状态（2026-12-24 22:12）：NVMe 加速训练运行中（PID `2288219`），已进入最后 1% 冲刺阶段。**
- 进度：**step 277,004 / 279,000（epoch 149 / 150，99.28%）**，剩余 `1,996` 步（按本轮墙钟均值 `1.93 秒/步` 预计约 **1.1 小时**，于 **2026-12-24 23:20 左右**完成）；全量 `277,004` 步审计 **`0` 个 NaN/Inf**。
- 训练指标（epoch 148 完整均值 / step 277,004 快照）：`train CE = 1.9466`（step 277,004 为 `1.8115`），`train H = 1.7323`，`train KL = 0.2143`，`recon_mse = 0.0000787`，`grad_norm` 中位数 `4.2`，`lr = 1.02e-6`，`wd = 0.4000`。
- 最佳验证（epoch 147 / step 273,420，448 样本）：重建 MSE **`0.00007640`**（PSNR **`41.17 dB`**），`val CE = 6.4512`，`val H = 4.5620`，`val KL = 1.8891`；最新验证（epoch 148 / step 275,280）：MSE **`0.00007641`**（PSNR **`41.17 dB`**），`val CE = 6.4785`，`val H = 4.5806`，`val KL = 1.8979`。
- 关键观察：跨过 epoch 30 预热期后，`train KL` 从峰值 `1.325`（ep 29）单调回落至 `0.203–0.214`（ep 146–148），`train H` 稳定在 `1.73`（无原型塌缩），验证重建 PSNR 从 `33.60 dB`（ep 1）单调提升至 `41.17 dB`（ep 147–148）；同时 `val H` 随后期训练升至 `4.58`（`val KL` 从 ep 110 峰值 `2.45` 回落至 `1.90`），存在明显 train–val 熵差，下游泛化增益仍需待 150 epoch 完成后经真实/验证下游评测确认。
- 续训与运维脚本：[scripts/resume_tacverse_150_nvme.sh](scripts/resume_tacverse_150_nvme.sh)、[scripts/train_sparsh_150_fast.py](scripts/train_sparsh_150_fast.py)。
