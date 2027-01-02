# Sparsh-Xense 实验记录

## 2027-01-02 · TacVerse 10% 独立训练局部 CNN

[模型结构与数据流](docs/tacverse_window32.md) · [实验对照与统计](13_tacverse_window32/README.md) · [训练协议](13_tacverse_window32/PROTOCOL.md) · [训练入口](13_tacverse_window32/run.sh)

在固定的 40,176 对输入上独立训练 32×32 CNN。主实验的强变化集大位移误差由 0.785 降至 0.729 px，虚动率由 1.74% 升至 2.22%。超过 12 px 的误差上升，旧权重继续保留。

## 2027-01-02 · 全局触觉与局部形变融合训练

[10% 样本训练十轮](12_tactile_deformation_fusion/TEN.md) · [模型结构图](docs/tacverse_model.md) · [数据流图](docs/tacverse_data_flow.md)

<details>
<summary>展开查看本次 10% 实验的模型结构与数据流</summary>

冻结 C 组 ViT，训练新的局部 CNN 与融合头。融合头根据全局特征和局部证据修正每个黑点的位移。

![全局 ViT、局部 CNN 与残差融合头](docs/assets/tacverse_model.svg)

本次从 168 个任务中抽取固定的 40,176 对输入，共训练十轮。验证集选轮，两个既有测试子集用于回归检查。

![从原训练分区抽样到位移评估的数据流](docs/assets/tacverse_flow.svg)

</details>

[训练入口与运行说明](12_tactile_deformation_fusion/README.md) · [融合头](12_tactile_deformation_fusion/fusion.py) · [测试](12_tactile_deformation_fusion/test_fusion.py)

[全模型从零训练](12_tactile_deformation_fusion/SCRATCH.md) 使用 TacVerse 的 2,048 对带位移标注的输入，三个模块共同更新。另有冻结 C 组 Sparsh 和局部 CNN、只训练融合头的对照入口。

## 2027-01-01 · Teacher 表征、滑移识别与接触力估计

在 TacVerse 上，第 150 轮 Teacher 的黑点位移平均误差从训练前的 1.423 降至 1.205 像素。在 GelSight Mini 半球压头的 305 条留出轨迹上，训练前的 Sparsh 在滑移识别和接触力估计两项任务上表现更好。

| GelSight Mini 测试指标 | 训练前 Sparsh | 第 150 轮 Teacher |
|---|---:|---:|
| 滑移识别 F1，线性分类器 ↑ | 0.971 | 0.782 |
| 三维力向量平均误差，MLP ↓ | 0.070 N | 0.106 N |

滑移标签通过摩擦锥方法推导，三轴力由 ATI Nano17 实测。TacVerse 的 SDK 力值来自图像推算，不能据此判断 Xense 夹爪的实际牛顿精度。

- [Teacher 表征评估](10_tacverse_teacher_repr_20270101/README.md) · [位移指标](10_tacverse_teacher_repr_20270101/all_local.csv) · [表征复核包](10_tacverse_teacher_repr_20270101/TacVerse_teacher_repr.zip)
- [滑移与接触力专项报告](11_tacverse_slip_force_20270101/README.md) · [主测试指标](11_tacverse_slip_force_20270101/metrics.csv) · [六批轮换对照图](11_tacverse_slip_force_20270101/rotation.png) · [专项复核包](11_tacverse_slip_force_20270101/TacVerse_slip_force.zip)

## 2027-01-01 · TacVerse 触觉重建与黑点跟踪复测 v2

[中文复测报告](09_tacverse_eval_v2_20270101/README.md)说明 RGB PSNR、共同匹配点 EPE 和接触区域 MAE 的计算方法。新增 192 条留出序列中，54 条含运动点。逐帧复查时，在固定的 1,576 个运动点上，CNN 将平均端点误差从 0.435 降至 0.384 像素。参考位置由自动跟踪得到，仍需人工核验。

[下载完整复测包](09_tacverse_eval_v2_20270101/TacVerse_eval_v2.zip) · [评估指标](09_tacverse_eval_v2_20270101/metrics.csv) · [同点比较](09_tacverse_eval_v2_20270101/paired.csv) · [逐点误差](09_tacverse_eval_v2_20270101/points.csv) · [复现说明](09_tacverse_eval_v2_20270101/RUN.md)

解压后打开 `case71.html`，可以固定同一张 CNN 图片，切换跟踪历史来查看卷尺样本的误差变化。

## 2027-01-01 · 触觉标记点位移与重建对照（原版）

以下结果保留原版跟踪器的计分方式。新版修正了匹配距离精度及空分组计分，跨版本比较请参阅上方的复测报告。

[中文实验报告](08_tacverse_marker_study_20270101/README.md)覆盖 192 条独立测试序列。对原模型与卷积细化共同匹配的 1,346 个运动点，平均位移误差从 0.328 降至 0.300 像素。[卷尺样本的逐帧对照](08_tacverse_marker_study_20270101/motion03.png)记录了细化后误差上升的案例。

[完整实验包 ZIP](08_tacverse_marker_study_20270101/TacVerse_marker_study.zip) · [评估指标 CSV](08_tacverse_marker_study_20270101/summary.csv) · [逐序列结果 CSV](08_tacverse_marker_study_20270101/sequences.csv) · [CNN 细化权重](08_tacverse_marker_study_20270101/cnn_best.pt)

## 第 150 轮模型与训练记录

**2027-01-01**　[TacVerse 触觉重建评估与下一步实验计划](07_tacverse_full_2ep_20261212/reconstruction/README.md)汇总了第 50–150 轮的验证指标和 8 组重建图，分析了标记点重影，并将黑点位移评估列为下一步首要实验。

训练记录：**2026-12-25**。**TacVerse 全量 168 任务（501,944 对）的 150 epoch Sparsh DINO 训练已于 2026-12-24 23:16 圆满完成**（`279,000 / 279,000` 步，`150 / 150` epoch，`0` 个 NaN/Inf，正常退出码 `0`）。完整超参数、多轮无损续训记录、全量损失审计与最终指标见 [07_tacverse_full_2ep_20261212/README.md](07_tacverse_full_2ep_20261212/README.md) 与 [LOG.md](07_tacverse_full_2ep_20261212/LOG.md)：

- **最终训练指标（Epoch 150 均值）**：`train CE = 1.9382`（`sum12 = 23.26`），`train H = 1.7312`，`train KL = 0.2070`，`recon_mse = 0.0000786`，`grad_norm` 中位数 `3.1`，`lr = 1.00e-6`，`wd = 0.4000`。
- **最终 / 最佳验证（Epoch 150 / step 279,000，448 样本）**：重建 MSE **`0.00007633`**（PSNR **`41.17 dB`**，较 12-08 14 任务实验最优 `35.89 dB` 提升 `+5.28 dB`），`val CE = 6.4776`，`val H = 4.6187`，`val KL = 1.8589`（详见 [COMPLETED.json](07_tacverse_full_2ep_20261212/results/COMPLETED.json)、[epoch_metrics.csv](07_tacverse_full_2ep_20261212/results/epoch_metrics.csv) 与 [validation.jsonl](07_tacverse_full_2ep_20261212/results/validation.jsonl)）。
- **下游提示**：虽然训练 KL 降至 `0.207`、重建 PSNR 达 `41.17 dB`，但验证集仍存在 train–val 熵差（`train H = 1.73` vs `val H = 4.62`），最终下游泛化增益仍需对本机已落盘的 `best_{teacher,student}_backbone.safetensors` 做下游任务评测验证。

![TacVerse 150-epoch final training and validation curves](07_tacverse_full_2ep_20261212/figures/loss_and_metrics_ep150.png)

---

### 历史实验：2026-12-08 14 任务 150 epoch（`05_head_view_ssl_full12_150ep_20261208`）

150 epoch 的重建记录和两份最佳 backbone 已在 `main` 的 `00e1789`。训练过程见 [RTX 4090 全 12 个 block 的 Sparsh DINO 训练](05_head_view_ssl_full12_150ep_20261208/README.md)：已运行至 **23,400 / 23,400 步、150 / 150 epoch**，最后一步时间为北京时间 **21:12:44**。batch 216、30 epoch warmup、AdamW、EMA 0.998、权重衰减 0.04→0.4，并使用独立的 ViT 在线重建探针。进度已由 SSH 回传确认；最终检查点保存与最终验证记录的后续读取超时，尚未完成保存核验。

本轮保留兼容预训练权重的 **ViT-B/16**，使用用户接受的 ViT 重建 decoder；150 epoch 针对固定 episode 划分后的缓存训练样本。与论文表中的 ViT-B/14、DPT decoder 和 8 张 A100 配置存在差异。Git 中的进度文件是提交时快照，实时状态以实验室机器日志为准。

**当前主训练算法为 Sparsh DINO**：Student 匹配 EMA Teacher 的输出分布；ViT 重建 decoder 是独立训练、梯度不更新编码器的在线探针。12 月 8 日上午中断时保存到 14,135 步，下午已从该步恢复；[训练/验证曲线与恢复记录](05_head_view_ssl_full12_150ep_20261208/README.md)已补充。中断前的验证 KL 与训练 KL 差距扩大，尚需检查泛化，不能根据训练 loss 的下降或重建改善宣称下游增益。

下列结果对应 [2026-12-07 已完成的 5,000 步实验与诊断](04_head_view_ssl_20261207/README.md)。

完整图文说明：[Markdown](04_head_view_ssl_20261207/docs/Sparsh-DINO-完整架构与训练说明-20261207.md) · [离线 HTML](04_head_view_ssl_20261207/docs/Sparsh-DINO-完整架构与训练说明-20261207.html)（下载后浏览器打开；内嵌全部 7 张图）。

- **训练已完成**：从官方 Sparsh DINO 基座开始，14 个数据集各采样 3,000 对，共 42,000 对；5,000 步、有效 batch 32、BF16，最终编码器严格重载通过。
- **完整损失记录**：[5,000 步曲线](04_head_view_ssl_20261207/figures/loss-5000-steps.svg)，末 500 步均值 64.97（12 个视图配对交叉熵的和）。
- **实测损失分解**：每视图配对 `5.444 = Teacher 熵 4.641 + KL 0.803`；未见完全塌缩，但特征有效秩下降。
- **下游结论**：65 个未参与本次 SSL 的 episode 上，Base MAE 0.1653、Teacher 0.1661，差异置信区间包含零；**尚未证明适配增益**。详见[诊断报告](04_head_view_ssl_20261207/DIAGNOSTICS.md)。
- 代码与小型实验记录纳入 Git。5,000 步那次的模型权重、数据集和缓存按 `.gitignore` 留在实验室机器。150 epoch 的两份最佳 backbone 另按下面的 Git LFS 例外入库。新归档包含历史运行路径与环境说明，并非 clone 后无需配置即可运行。

## 150 epoch 权重与重建记录

2026-12-11 推到 `main`，提交 `00e1789`。这次一起上去的是 [GENERATION.md](xtac-umi-g1-head-view-150ep/GENERATION.md)、对比图，以及两个 backbone：

- `xtac-umi-g1-head-view-150ep/best_teacher_backbone.safetensors`
- `xtac-umi-g1-head-view-150ep/best_student_backbone.safetensors`

两个权重各 330MB，走 Git LFS，没有直接进 git 对象。仓库里原来的 `*.safetensors` 忽略规则还在，只把这两个文件放了出来。

GitHub 提示这个仓库已经迁到 `git@github.com:HengdongTech/sparsh-xense.git`。那次推送仍然写进了 `main`，当时本地和远程一致。

2026-12-04 的 Colab / OXT / A800 档案已经清掉。当时在 T4 上跑了 400 步，只更新末 4 个 block；6 个开发 episode 上夹爪开度 MAE 从 0.14788 到 0.14769，预测夹爪变化时仍不如纯状态基线。A800 没有启动。结论记在 [record20261205.md](record20261205.md)。12 月 8 日的 150 epoch 是从官方基座重新开始，不是从那次的 student/teacher 续训。

`01_checkpoints_and_colab_v2/` 现在只留 `base/dino_vitbase.safetensors`。`05_head_view_ssl_full12_150ep_20261208/scripts/train_sparsh_150.py` 用它做初始化。Sparsh 预训练权重为 CC BY-NC 4.0。
