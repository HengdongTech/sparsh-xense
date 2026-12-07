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
