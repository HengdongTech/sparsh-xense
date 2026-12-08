# Sparsh-Xense 实验记录

最新更新：**2026-12-08**。[RTX 4090 全 12 个 block 的 Sparsh DINO 训练](05_head_view_ssl_full12_150ep_20261208/README.md)已运行至 **23,400 / 23,400 步、150 / 150 epoch**，最后一步时间为北京时间 **21:12:44**。batch 216、30 epoch warmup、AdamW、EMA 0.998、权重衰减 0.04→0.4，并使用独立的 ViT 在线重建探针。进度已由 SSH 回传确认；最终检查点保存与最终验证记录的后续读取超时，尚未完成保存核验。

本轮保留兼容预训练权重的 **ViT-B/16**，使用用户接受的 ViT 重建 decoder；150 epoch 针对固定 episode 划分后的缓存训练样本。与论文表中的 ViT-B/14、DPT decoder 和 8 张 A100 配置存在差异。Git 中的进度文件是提交时快照，实时状态以实验室机器日志为准。

**当前主训练算法为 Sparsh DINO**：Student 匹配 EMA Teacher 的输出分布；ViT 重建 decoder 是独立训练、梯度不更新编码器的在线探针。12 月 8 日上午中断时保存到 14,135 步，下午已从该步恢复；[训练/验证曲线与恢复记录](05_head_view_ssl_full12_150ep_20261208/README.md)已补充。中断前的验证 KL 与训练 KL 差距扩大，尚需检查泛化，不能根据训练 loss 的下降或重建改善宣称下游增益。

下列结果对应 [2026-12-07 已完成的 5,000 步实验与诊断](04_head_view_ssl_20261207/README.md)。

完整图文说明：[Markdown](04_head_view_ssl_20261207/docs/Sparsh-DINO-完整架构与训练说明-20261207.md) · [离线 HTML](04_head_view_ssl_20261207/docs/Sparsh-DINO-完整架构与训练说明-20261207.html)（下载后浏览器打开；内嵌全部 7 张图）。

- **训练已完成**：从官方 Sparsh DINO 基座开始，14 个数据集各采样 3,000 对，共 42,000 对；5,000 步、有效 batch 32、BF16，最终编码器严格重载通过。
- **完整损失记录**：[5,000 步曲线](04_head_view_ssl_20261207/figures/loss-5000-steps.svg)，末 500 步均值 64.97（12 个视图配对交叉熵的和）。
- **实测损失分解**：每视图配对 `5.444 = Teacher 熵 4.641 + KL 0.803`；未见完全塌缩，但特征有效秩下降。
- **下游结论**：65 个未参与本次 SSL 的 episode 上，Base MAE 0.1653、Teacher 0.1661，差异置信区间包含零；**尚未证明适配增益**。详见[诊断报告](04_head_view_ssl_20261207/DIAGNOSTICS.md)。
- 代码与小型实验记录纳入 Git；模型权重、数据集和缓存按 `.gitignore` 保留在实验室机器。新归档包含历史运行路径与环境说明，并非 clone 后无需配置即可运行。

以下保留 2026-12-04 历史快照说明；其中“未执行”等状态均指当时的 OXT/A800 工作，不代表此次 Head-view 实验。

---

# Sparsh 当前进度汇总包（2026-12-04 10:53 CST）

本目录为 Sparsh-XTac-v2 截至 **2026-12-04 10:53 CST** 的完整本地快照副本（所有源路径均原样保留未改动）。

## 目录结构

1. **`01_checkpoints_and_colab_v2/`**（Colab T4 400 步适配原件 + 3 份编码器权重，均 329 MB / 174 张量）
   - `sparsh_dino_xtac_student_adapted.safetensors`（400 步适配学生编码器）
   - `sparsh_dino_xtac_teacher_adapted.safetensors`（400 步适配教师编码器）
   - `base/dino_vitbase.safetensors`（官方 DINO ViT-Base 预训练基座）
   - `RESULT_SPARSH_V2.json`、`phase_a1_frozen_ablation.json`、`data_audit.json`、`split_manifest.json`、`run_sparsh_xtac_v2.py`、`SHA256SUMS`
2. **`02_analysis_and_a800_admission/`**（对照分析、真实 OXT 前向与 A800 准入套件）
   - `A3-MATCHED-COMPARISON-20261203.md`：同预处理/同分母下冻结 vs 学生 vs 教师 32 行开发对照
   - `real-input-20261204/`（10:44 最新）：固定 OXT ZIP 3/3 与原学生真实 train 前向 3/3 实测收据（`REPORT.md`、`forward.json` 等）
   - `A800-ADMISSION.md`、`check_a800_inputs.py`、`read_oxt_train_batch.py`、`admit_one_update.py`、`oxt-train-admission-candidates.json`、`upstream-fee6a05-source.tar.gz`
3. **`03_audit_and_logs/`**（独立审查与流水记录）
   - `DOUBLECHECK-20261203.md`、`SCHEDULED-LOG.md`、`WAITING_INPUT`

## 当前进度摘要（实证边界）

- **已完成**：Colab 400/400 步 SSL 适配与严格重载；A3 同口径对照（19 train / 6 dev episode；`global` P1 夹爪 MAE `0.14788 → 0.14769`，`P2 Δ夹爪` 触觉+状态 `0.01491` 劣于纯状态基线 `0.01419`，未证实稳定适配增益）；10:44 本地固定 OXT ZIP 3/3 解码与学生编码器真实 train 批前向 3/3 通过（更新数为 0）。
- **未执行**：真实单步更新/保存/新进程重载（0/1）、A800 多卡长训、正式留出（6 sealed episode 未参与拟合）及真机验证。
- **许可提醒**：Sparsh 预训练权重为 `CC BY-NC 4.0`（非商用），`Vertax/TacVerse_OXT` 为 `CC BY-SA 4.0`。

## 完整性复验命令

```sh
cd /Users/ztc/Downloads/Sparsh-当前进度-20261204
shasum -a 256 -c SHA256SUMS
(cd 01_checkpoints_and_colab_v2 && shasum -a 256 -c SHA256SUMS)
```
