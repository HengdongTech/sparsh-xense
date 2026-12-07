# 14 任务 Head-view Sparsh DINO 适配与诊断

本目录记录 2026 年 12 月 7 日在实验室 RTX 4090 上完成的实验。原有 Colab/OXT 的 400 步实验保留在 `01_checkpoints_and_colab_v2/`；本次使用新数据，从官方 `facebook/sparsh-dino-base` 权重开始，不是从旧实验第 401 步续训。

## 完整架构与训练说明（2026-12-08 更新）

- [Markdown 单文件文档](docs/Sparsh-DINO-完整架构与训练说明-20261207.md)
- [离线 HTML 单文件文档](docs/Sparsh-DINO-完整架构与训练说明-20261207.html)：下载后用浏览器打开。

两份文档均内嵌 7 张图，包含 Teacher/Student 架构、两帧六通道输入、300 个 patch token、全局/局部视图、65,536 维投影、训练循环与 Teacher 熵/KL。GitHub 网页可能不渲染 Markdown 中的 data URI 图片；请下载离线 HTML 查看完整图文。文件名日期对应实验日期，正文标明最新修订日期。

## 结果

- 14/14 数据集在下载时固定到 [`revisions.tsv`](revisions.tsv) 中的提交。全部文件名与大小已对照 Hugging Face 验证；并未对整个数据集做逐文件哈希检查。
- 每任务采样 3,000 对触觉帧，共 42,000 对；双手、双指、stride 4、相隔 3 帧，使用 episode 第 0 帧做背景差分和 `official_43` 预处理。
- 5,000 个优化步骤，micro-batch 16、梯度累积 2、有效 batch 32；BF16；解冻最后 4 个 Transformer block 和最终 norm。
- 正式 GPU 迭代耗时 907.4 秒，不含约 37 分钟的视频预处理；训练记录的峰值张量显存约 5.43 GB，不等于整卡显存使用量。
- Student、EMA Teacher 的最终编码器已保存并通过重载前向一致性检查。训练状态每 500 步原子覆盖保存一次。

![完整 5000 步损失曲线](figures/loss-5000-steps.svg)

首步 loss 125.3822，末步 58.9130，末 500 步均值 64.9747。loss 是 6 个 Student 视图与 2 个 Teacher 视图的 12 项交叉熵之和，每项在 batch 内求平均。不同的损失归一化方式不能直接比较绝对数值。

![冻结模型诊断与下游测试](figures/diagnostics.svg)

冻结最终模型重新抽样诊断的每配对交叉熵为 **5.444 = Teacher 熵 4.641 + KL 0.803**，并非历史最后一步的逐项重放。未见完全塌缩，但有效秩从 Base 59.49 降至 Teacher 33.87。

下游夹爪开度线性探针的严格未见测试共 65 个 episode、66 个样本，只覆盖 3 个任务。Base MAE 为 0.165258，Teacher 为 0.166138；episode 平均 MAE 差的 95% bootstrap 区间为 [-0.003124, +0.005474]，包含零。**本实验未证明适配优于原始基座，不能只根据 loss 下降宣称提升。** 详细方法与边界见 [DIAGNOSTICS.md](DIAGNOSTICS.md)。

## 目录内容

- `scripts/`：实际实验中使用的训练入口、runner 副本、解码回退、预检、下载续传及冻结诊断脚本。
- `results/RESULT_HEAD_VIEW_SSL.json`：本次训练的正式结果与最终编码器 SHA-256。
- `results/pair_manifest.json`、`revisions.tsv`：采样口径与数据集版本。
- `results/loss_history.json`：完整 5,000 点训练损失，无插值。
- `results/loss_components.json`：按任务、掩码及视图类型聚合的 CE/熵/KL 与特征指标；逐样本诊断保留在实验室机器。
- `results/probes.json`、`results/probe_split_manifest.json`：下游结果、训练抽样 RNG 核对和 episode 划分。
- `results/environment.json`：实验后采集的关键依赖版本，scikit-learn 在诊断阶段安装。
- `figures/`：可直接查看的曲线与诊断图。
- `SHA256SUMS`：本目录所有归档文件的校验值，不包含该校验文件自身。

## 运行条件与复现边界

这些脚本是实验快照，包含硬编码的历史机器路径；它们不是无需配置的通用训练包。历史运行根目录为 `/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view`，输出为 `ssl-run-20261207/`。基座历史路径位于 `/home/holdon/Projects/Sparsh-当前进度-20261204/01_checkpoints_and_colab_v2/base/`；迁移机器或重命名项目后必须调整。

重新运行前，需要：

1. 在运行根目录准备 `revisions.tsv` 对应的 14 个数据集、官方基座权重及固定到 `fee6a05a97330eca014b59c71ac41596fe3974a7` 的 Sparsh 上游源码，后者位于 `sparsh-fee6a05/`。
2. 根据 `results/environment.json` 配置环境，并核查相应数据与权重许可。遵循根目录既有许可说明和各上游许可。
3. 把本目录 `scripts/` 中需要执行的脚本复制到运行根目录，统一调整 `ROOT`、`OUT`、`BASE_WEIGHTS` 及启动脚本中的路径。
4. 使用新的输出目录重新运行预检；不要把旧 `preflight/result.json` 或旧样本缓存误当作新配置的验证。
5. 正式训练入口是 `train_head_view_ssl_resilient.py`，其中 `SSL_STEPS = 5000`；底层 runner 的函数默认值仍是 400，直接运行旧 runner CLI 不等同本次实验。

`launch_head_view_ssl_20261207.sh` 对同一输出目录加锁，预检通过后启动训练；它检查已有结果以避免覆盖。样本缓存复用只检查文件是否存在，**更换数据或预处理配置必须换输出目录**。并行诊断不是训练恢复入口。

已知随机跳转视频解码错误通过重新打开视频、顺序解码回退修复；全部目标帧必须取齐，否则报错。首次报错视频的 SHA-256 与上游一致，说明不是该视频的下载损坏。未对所有视频做完整哈希认证。

## 权重和训练状态

模型权重、`training_state_latest.pt`、19 GB 样本缓存、原始视频、特征缓存和原始日志不纳入 Git。最终权重信息见 `results/RESULT_HEAD_VIEW_SSL.json`：

- Student：`3caa1de528aa331496e0b686486d1da32b4d3ef21159ddb3baa39f09d9834fcd`
- Teacher：`d575a8e6a5cbcefeeab38eefa32f7693d2d7b1807155ad48c7c7c094edc8c846`

保存的训练状态包含模型、优化器、调度器、随机状态和 loss 历史，但**尚未实现或验证精确中断续训路径**：Teacher 调度生成器及延迟 center 更新统计并未完整序列化。已验证的是最终编码器重载、冻结诊断和训练抽样 RNG 重放一致，不能据此声称支持逐位一致续训。

在本目录核对归档文件：

```bash
sha256sum -c SHA256SUMS
```

根目录旧 `SHA256SUMS` 还包含不随 Git 分发的历史大文件，不应把那些本地文件缺失误认为此归档损坏。
