# TacVerse 全量 150 epoch

预处理、完整超参数、训练/验证损失审计、NVMe 加速与暂停/续训记录见 [LOG.md](LOG.md)；配置与验证快照归档在 [results/](results/)（[config.json](results/config.json)、[fast_io_runtime.json](results/fast_io_runtime.json)、[validation.jsonl](results/validation.jsonl)、[training_progress.json](results/training_progress.json)）。

数据为 `/home/holdon/Projects/TacVerse-full` 全部 168 个任务（501,944 对），输出目录 `/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261212-tacverse-2ep`，目标 150 epoch / 279,000 步。

**当前状态（2026-12-16 08:45）：已主动安全暂停，检查点已校验落盘，随时可从 `step 71,939` 续训。**
- 进度：**step 71,939 / 279,000（epoch 39 / 150，25.8%）**；NVMe 切入后持续 11.1 小时推进 20,759 步，墙钟平均 **`1.92 秒/步`**，剩余 207,061 步预计约 **4.6 天**。
- 最佳验证（epoch 38 / step 70,680）：重建 MSE **`0.0001005`**（PSNR **`39.98 dB`**），`CE=4.3387`，`H=2.2298`，`KL=2.1089`；跨过 epoch 30 预热期后，训练 `KL` 已如预期从 `1.325` 回落至 `1.148`，`val H` 稳定在 `2.1–2.23`。
- 可恢复检查点：`training_state_latest.pt`（`step=71939`，SHA256 `c4b0914ec09aeade039e40768bc106e625e78c763d1e8619eecf25c1eacf3eb4`），另已导出 `latest_{teacher,student}_backbone_step71939.safetensors`。
- 后续续训命令：见 [LOG.md](LOG.md) 末尾（使用 [scripts/resume_tacverse_150_nvme.sh](scripts/resume_tacverse_150_nvme.sh)）。
