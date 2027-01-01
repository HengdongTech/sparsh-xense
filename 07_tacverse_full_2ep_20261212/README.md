# TacVerse 全量 150 epoch

**2027-01-01**　[TacVerse 触觉重建评估与下一步实验计划](reconstruction/README.md)汇总了第 50–150 轮的验证指标和 8 组重建图，分析了标记点重影，并将黑点位移评估列为下一步首要实验。

预处理、完整超参数、训练/验证损失审计、NVMe 加速与暂停/续训记录见 [LOG.md](LOG.md)；最终结果与配置快照归档在 [results/](results/)（[COMPLETED.json](results/COMPLETED.json)、[config.json](results/config.json)、[fast_io_runtime.json](results/fast_io_runtime.json)、[validation.jsonl](results/validation.jsonl)、[best_validation.json](results/best_validation.json)、[training_progress.json](results/training_progress.json)、[epoch_metrics.json](results/epoch_metrics.json)、[epoch_metrics.csv](results/epoch_metrics.csv)），全量训练曲线与最终重建图见 [figures/](figures/)（[loss_and_metrics_ep150.png](figures/loss_and_metrics_ep150.png)、[reconstruction_final_ep150.png](figures/reconstruction_final_ep150.png)）。

数据为 `/home/holdon/Projects/TacVerse-full` 全部 168 个任务（501,944 对），输出目录 `/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view/ssl-run-20261212-tacverse-2ep`，目标 150 epoch / 279,000 步。

**最终状态（2026-12-24 23:16）：已完成全部 150 epoch 训练（`TRAIN_COMPLETED`，退出码 `0`），最终检查点与最佳权重已落盘。**
- 进度：**step 279,000 / 279,000（epoch 150 / 150，100.0%）**；全量 `279,000` 步审计 **`0` 个 NaN/Inf**；NVMe + 异步预取阶段单步耗时稳定在 **`1.87–1.96 秒/步`**。
- 最终 epoch 训练均值（epoch 150，1,860 步）：`sum12 = 23.26`，`train CE = 1.9382`，`train H = 1.7312`，`train KL = 0.2070`，`recon_mse = 0.0000786`，`grad_norm` 中位数 `3.1`（最大 `192.1`），`lr = 1.00e-6`，`wd = 0.4000`。
- 最佳与最终验证（epoch 150 / step 279,000，448 样本）：重建 MSE **`0.00007633`**（PSNR **`41.17 dB`**，全训最优），`val CE = 6.4776`，`val H = 4.6187`，`val KL = 1.8589`。
- 关键观察：跨过 epoch 30 预热期后，`train KL` 从峰值 `1.325`（ep 29）单调回落至 `0.207`（ep 150），`train H` 稳定在 `1.73`（无原型塌缩），验证重建 PSNR 从 `33.60 dB`（ep 1）单调提升至 `41.17 dB`（ep 150）；同时 `val H` 随后期训练升至 `4.62`（`val KL` 从 ep 110 峰值 `2.45` 回落至 `1.86`），存在明显 train–val 熵差，下游泛化增益仍需经真实/验证下游评测确认。
- 本机最终产物（位于运行目录，按 `.gitignore` 不直接入普通 Git）：
  - `best_teacher_backbone.safetensors`（330 MB，step `279,000`，SHA256 `72158fcd09f6202750cb471f91101baf520a2e7e1a5bd8f7f27301a45e44601b`）
  - `best_student_backbone.safetensors`（330 MB，step `279,000`，SHA256 `ee44b56c88e52d400402ade2594c9a278f0eec8fcb1f83077348ddb5f54e1b94`）
  - `training_state_latest.pt`（1.65 GiB，step `279,000`，SHA256 `cdc68686a6adea8f20663d1da5f786cd0757fc71e9ce7ab54a8a7ac34588ec3a`）
- 训练与加速脚本：[scripts/resume_tacverse_150_nvme.sh](scripts/resume_tacverse_150_nvme.sh)、[scripts/train_sparsh_150_fast.py](scripts/train_sparsh_150_fast.py)。

![TacVerse 150-epoch final training and validation curves](figures/loss_and_metrics_ep150.png)
