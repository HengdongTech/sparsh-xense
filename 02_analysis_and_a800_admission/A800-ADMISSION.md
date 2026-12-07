# Sparsh-XTac-v2 / A800 准入交接（2026-12-04，北京时间）

**阻断，未签 READY。** 原 Orca self/Codex owner。2026-12-03 的 T4 400/400 不重跑；本轮 0 新更新、无 A800、无正式留出、无 LFS 重传。

## 原件与独立 CPU 验收

- 原入口 `run_sparsh_xtac_v2.py` SHA256 `7ea1e0aa7f829f7ef396997f1b1fbeed7e15284c4f016e70e002e26bc0de9c03`，与下载归档副本 `cmp` 通过。上游工作树 `/Users/ztc/repos/sparsh-tacverse-1203` 的 tracked tree 干净，HEAD `fee6a05a97330eca014b59c71ac41596fe3974a7`，上游仓内 `LICENSE.md` 为 CC BY-NC 4.0；原权重和衍生权重按非商业研究限制交接。另需确认目标用途和 OXT 数据许可。完整原收据和两权重在 `/Users/ztc/Downloads/Sparsh-FTP1-20261203/colab-progress/20261203/sparsh`，可经授权直接交接，不依赖尚未验收的 Git LFS。
- `facebook/sparsh-dino-base` 历史固定 revision `89e38eaade8eeedfa0f9c8857a76f57a2acd8206`（同级历史项目 `../sparsh-tacverse-20261203/README.md`），本机缓存 SHA `169262848300790daeba9f380d04c4873ec37ca25b034bb8db35e1c28cb6f956` 已核。`facebook/sparsh-dinov2-base` 只用于历史 A1 比较，源脚本预期 SHA `82757e36c703f7d844a32b83eb04fa48ef7afe5029f4350814774e1a8372a83c`，本轮未核本体。
- 新进程 CPU 检查 **3/3**：base / student / teacher 各 174 张量，SHA 与原收据绑定，严格加载，固定**合成**输入 `[1,6,320,240]` → `[1,300,768]`，每份 230,400/230,400 有限。没有运行真数据前向或更新。本机环境 Python 3.12.13 / torch 2.7.1 / safetensors 0.8.0 / einops 0.8.2 / OmegaConf 2.3.1；不是原 Colab 的完整依赖锁。

```sh
cd /Users/ztc/notes/机器人实验/xense-a800-20261117/dual-colab-sparsh-ftp1-20261203
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 PYTHONPATH="$HOME/.cache/xense-sparsh/deps" \
  /Users/ztc/Library/Caches/recap-stage2-20261130/venv/bin/python -B sparsh/check_a800_inputs.py \
  /Users/ztc/repos/sparsh-tacverse-1203 \
  /Users/ztc/Downloads/Sparsh-FTP1-20261203/colab-progress/20261203/sparsh \
  "$HOME/.cache/xense-sparsh/dino_vitbase.safetensors"
```

## 数据、训练和接续边界

| Vertax/TacVerse_OXT 原 ZIP 文件名（文件字节由 SHA 固定） | 预期 SHA256 | train/dev/sealed episode |
|---|---|---|
| `xtac-umi-g1-insert-rubber-stopper.zip` | `86119ade55c52ef9cd5132fd1017f0841e03ec71530377f22bfdcc45057c3644` | 6/2/2 |
| `xtac-umi-g1-stack-three-blocks.zip` | `e1c349a1155b11f80fe0c72bb77dd3fc92d412e1170a49a40e39e0ea0254904d` | 6/2/2 |
| `xtac-umi-g1-block-to-box.zip` | `1ca1c6aec7a146b2bbf7d15e46e2eabaec2bfef460fb848626f40b316032e76e` | 7/2/2 |

`split_manifest.json` seed 42，三任务按 episode 互斥且覆盖 31/31（19/6/6），本轮只核元数据，未打开任何帧。原 A2 仅取 train episode，`bg_diff/official_43` 加固定 `/255`；原 A3 的线性探针 scaler 在整个外层 train 上拟合，**不是**每个 GroupKFold 内折独立拟合；无外层 dev/sealed 统计进入 scaler，但训练内 CV 选择可能偏乐观。原 A3 开发 1,200/600 样本、6 个 dev episode，不证明扩大训练收益。

原入口参数（**历史复现说明，不执行**）：`python -B sparsh/run_sparsh_xtac_v2.py --workdir /content/sparsh_v2 --drive-out /content/drive/MyDrive/Sparsh-XTac-v2-20261203 --ssl-steps 400 --probe-stride 8 --max-probe-per-store 550`。只有从官方 DINO base 起跑的全流程；用 `--workdir` 指向私有新 staging 也会自动安装/下载，不能直接当离线接续入口。历史项目依赖项以 `ensure_deps()` 为准，尤其是 `zarr`、`numcodecs`、`imagecodecs`、`av`、`oxt_h264_codec`、Lightning、scikit-learn、OpenCV、Pillow。原 codec 下载 `main` 且无文件 SHA，需另定源码 revision/哈希和 wheel lock。

原训练单 Tesla T4，FP16 AMP，有效 batch 32（16×2）；末 4 块＋norm 和 DINO head，AdamW backbone/head LR `1.5e-5/1e-4`，cosine 调度（详见 runner），seed 42；原 RESULT 记录末层及 norm 更新、block 0 不变、EMA 分离、同进程双重载。**保存的是 student/EMA teacher 编码器**，没有 head、optimizer、调度/更新步、scaler、采样器和 RNG 状态，不能精确恢复 400→401。若另获授权，只能把明确选定的编码器（建议 student）当新 run 的初始化，重建 head/optimizer/EMA 等并从新 step 0 开始；已有 400 步不重算。

建议验收目标（非资源或训练授权）：**单卡** A800、BF16 AMP（预先断言设备能力）、有效 batch 32；T4 总容量 15.64 GB，归档无原训练峰值收据，A800 未实测峰值。下面单列可重算的状态占用下限，不作为可运行或峰值结论。多卡无证据、未列入单卡准入。

## 离线训练批入口（原调度第 15 轮）

`read_oxt_train_batch.py` 不联网、不解包、不创建优化器。核原 split/audit SHA 后只允许 train episode；有原 ZIP 时再核整包 SHA、Zarr episode 边界及触觉 schema，取指定 train episode 右腕两指，构造 `bg_diff/official_43`、间隔 3 的 32 对样本，返回 batch 和 task/episode/frame/finger 收据。它是单批验收入口，不替代原 A2 全量采样。以下第一条实测只核元数据；加 `--zip` 的数据分支未运行。

```sh
cd /Users/ztc/notes/机器人实验/xense-a800-20261117/dual-colab-sparsh-ftp1-20261203
D="$HOME/Downloads/Sparsh-FTP1-20261203/colab-progress/20261203/sparsh"
python3 -B sparsh/read_oxt_train_batch.py "$D" xtac-umi-g1-insert-rubber-stopper 0
# 等原 owner 提供固定 ZIP、Zarr 3 / H264 codec 环境及独立确认的 codec SHA 后运行：
HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 python -B sparsh/read_oxt_train_batch.py "$D" \
  xtac-umi-g1-insert-rubber-stopper 0 --zip "$OXT_STOPPER_ZIP" \
  --sparsh-repo "$HOME/repos/sparsh-tacverse-1203" --codec-sha256 "$OWNER_CODEC_ZARR3_SHA" --student-forward
```

原本机归档及 Sparsh 缓存未找到这些 ZIP 或固定 codec；候选缓存 venv 有 PyAV/OpenCV/torch，缺 `zarr` 和 `oxt_h264_codec`，不等于原 Colab 缺失。下一项：原 owner 交任一匹配 ZIP 和固定 codec/环境，先验真实 train batch（当前 **0/1**），然后在原授权范围内验单步参数差、保存和新进程重载（当前 **0/1**）。缺真实 batch 或预算签认不启动更新、不签 READY。

第 16 轮加固定 checkout 与 `zarr3.py` 字节门；`--student-forward` 从原学生 SHA 严格加载，CPU FP32 每 4 样本前向，验合计 `[32,300,768]` 有限 token。省略该开关只验数据。仅绑定 `zarr3.py`，不代替 codec 包、PyAV/FFmpeg 和 wheel 锁。原 checkout 绑定 **1/1**，本机文件/张量夹具 **2/2**，错 codec SHA、缺 codec、错 shape、NaN 拒绝 **4/4**；另验证不带 ZIP 时拒绝前向。公共 codec 源单次连接 6 秒超时，未得到可核 revision/文件，未重试。真实训练批和实数前向均 **0/1**。

## 离线源码包（原调度第 28 轮）

`sparsh/upstream-fee6a05-source.tar.gz`，109,667 B，SHA256 `1a2ecd7a3e362de5e4eef06b82b21a796869ec3c5aa9ac1fabe65086618e066a`。只取固定 commit 的 `tactile_ssl/`、`config/`、训练入口、依赖声明、README 与上游许可；不含 Git 历史、权重、数据或 wheel，不是完整 checkout。归档内部 commit **1/1**、文件对照 Git blob **162/162**。不改原 runner；其 `--sparsh-repo` 仍须传固定 Git checkout，不把解包目录伪装成 checkout。

```sh
shasum -a 256 sparsh/upstream-fee6a05-source.tar.gz
gzip -dc sparsh/upstream-fee6a05-source.tar.gz | git get-tar-commit-id
```

## 单批候选清单（原调度第 29 轮）

`sparsh/oxt-train-admission-candidates.json`（SHA256 `2bb6978ee5aa4a42b8258b8d4a6c4aeaa676766977c3400e721f0359bcdc12ed`）绑定原 split/audit SHA 和三个预期 ZIP SHA。复用 `read_oxt_train_batch.contract()` 核实 **19/19** 个 train episode（6+6+7）均容得下批规格：从 episode 起点 +3 开始每 4 帧取一次，共 16 帧、每帧两指、共 32 对，前帧与背景均不越界。三个任务都可从其原 ZIP 验一批，不必等齐三包。清单不调用 dev/sealed 取帧，不核 ZIP 字节、不解码，真实批/前向仍 **0/1**。原 owner 下一项：按清单从任一个可交的固定 ZIP 验首批，或先沿原函数补单步初始化及异进程重载入口；真实更新仍要求明确预算、已验批和锁定环境。

## 单步 CPU 准入入口（原调度第 30 轮）

`sparsh/admit_one_update.py`（SHA256 `bf7a6651609bc94d62e3fbb00b6a9f61d98feac919b5bfc6b6a5c3f867cbd8ba`）复用固定原 runner，只允许 CPU FP32 1 步（原 CPU 路径从 32 对已验候选中有放回采 4 对，累积 1），从归档学生编码器初始化，重新初始化 head、optimizer、scheduler 和 EMA；不是 400→401 续训，不是目标 A800 批量。先核真实 train 批和有限前向，再验原 runner 的冻层保持、末层／norm 变化和同进程双重载；另起 CPU Python 进程核新文件双 SHA、严格加载和合成零输入有限性。`ATTEMPT.json` 留失败痕，同一授权输出目录不重复运行；两个重载均完成才落 `RECEIPT.json`。没有测量 A800 显存、速度或多卡行为。

```sh
cd /Users/ztc/notes/机器人实验/xense-a800-20261117/dual-colab-sparsh-ftp1-20261203
python3 -B sparsh/admit_one_update.py self-check
# 以下未执行。应在原 owner 持锁且 ZIP、锁定环境和本次 CPU 预算均已签认时运行；
# 使用原 owner 批准的墙钟上限，失败或超时保留尝试目录，不重试。
HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 "$OWNER_LOCKED_PYTHON" -B sparsh/admit_one_update.py update \
  --archive "$D" --repo "$HOME/repos/sparsh-tacverse-1203" --zip-path "$OXT_STOPPER_ZIP" \
  --task xtac-umi-g1-insert-rubber-stopper --episode 0 --codec-sha "$OWNER_CODEC_ZARR3_SHA" \
  --budget-path "$OWNER_CPU_BUDGET_JSON" --budget-sha "$OWNER_CPU_BUDGET_SHA" --out "$OWNER_PRIVATE_NEW_DIR"
```

`D` 为上述原下载目录。预算 JSON 由原 owner 提供，独立渠道确认 SHA；键为 `route`（`Sparsh-XTac-v2`）、`source_ref`、`device`（`cpu`）、`max_updates`（整数 `1`）、`task`、`episode`、`student_sha256`、`zip_sha256`、`codec_zarr3_sha256`、`output`（私有新目录的规范绝对路径）。脚本不代签授权，也不代替环境锁或外部墙钟限制。预算夹具 **1/1**、拒绝 **7/7**；桩编排 **1/1**、同目录重跑拒绝 **1/1**，未调用优化器或模型重载。真实 train 批/前向和实际更新/保存/新进程重载仍均 **0/1**。缺任一原 ZIP、固定 codec/环境及原 owner CPU 预算签认时不执行。

第 31 轮对齐 `SCHEDULED.md` 的锁回执字段和上述单步入口：在本轮原 Orca pane 内调用 `check_project_gate()` **1/1**，独立替换线程或 pane 均拒绝 **2/2**。后续取锁须登记 `terminal_pane`；不改原 owner，不是预算签认或训练证据。

## 本机缓存环境验收（原调度第 32 轮）

以下命令在固定 checkout 中核 adaptation 的五个符号来源，结果 **5/5**；不构造模型、不打开数据、不创建优化器。`XFORMERS_DISABLED=1` 使用原入口的本机桩，不证明 A800 兼容：

```sh
cd /Users/ztc/notes/机器人实验/xense-a800-20261117/dual-colab-sparsh-ftp1-20261203
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 \
  PYTHONPATH="$PWD/sparsh:$HOME/.cache/xense-sparsh/deps" \
  "$HOME/Library/Caches/recap-stage2-20261130/venv/bin/python" -B - <<'PY'
import importlib
from pathlib import Path
from read_oxt_train_batch import bind_sparsh

repo = Path.home() / 'repos/sparsh-tacverse-1203'
bind_sparsh(repo)
from tactile_ssl.algorithm.dino import DINOModule
from tactile_ssl.model import vit_base
from tactile_ssl.model.layers import DINOHead
from tactile_ssl.model.custom_scheduler import CosineWDSchedule, WarmupCosineScheduler

for symbol in (DINOModule, vit_base, DINOHead, CosineWDSchedule, WarmupCosineScheduler):
    assert Path(importlib.import_module(symbol.__module__).__file__).resolve().is_relative_to(repo)
print('pinned adaptation imports 5/5; no model, optimizer or data opened')
PY
```

同一 Python 3.12.13/macOS 缓存经 `importlib.metadata.version` 和 `importlib.util.find_spec` 确认：torch 2.7.1、safetensors 0.8.0、numpy 2.2.6、einops 0.8.2、omegaconf 2.3.1、lightning 2.6.1、av 15.1.0 可发现；`zarr`、`numcodecs`、`imagecodecs`、`oxt_h264_codec` **0/4 可发现**。这是环境缺口收据，不是完整依赖锁；不安装、不拿历史浮动 codec 补位。原 owner 需交任一匹配 SHA 的原 ZIP、固定 codec 与锁定环境，先验真实 train 批；单步仍需本次 CPU 预算签认。真实批/前向、更新/保存/异进程重载各 **0/1**。

## 单卡显存静态下限（原调度第 33 轮）

只读既有已校验归档的两个 Safetensors header（**2/2**，各 **174** 个 F32 张量）和原 RESULT；未加载 tensor 数据、模型或样本。按原 runner 的 FP32 权重（BF16 仅 autocast）、双 backbone/head、末四块与 norm 更新：backbone 可训练 **28,359,168**、head **23,138,560** 参数，两项均与原 RESULT 一致。双 backbone/head **875,156,480 B**，两份 AdamW 一/二阶矩 **411,981,824 B**，合计 **1.199 GiB**；若该两项与全部 FP32 梯度 **205,990,912 B** 同时驻留，已计 **1.391 GiB**。这不是训练或重载峰值估计，未计激活、mask、临时内核、optimizer workspace、加载副本和 allocator；原 T4 峰值收据未取到，A800 未实测。

```sh
cd "$HOME/Downloads/Sparsh-FTP1-20261203/colab-progress/20261203/sparsh"
python3 -B - <<'PY'
import json, math
from pathlib import Path

run = json.loads(Path('RESULT_SPARSH_V2.json').read_text())['phase_a2_ssl_adaptation']
headers = []
for role in ('student', 'teacher'):
    with Path(f'sparsh_dino_xtac_{role}_adapted.safetensors').open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        assert 0 < size < 1_000_000
        header = json.loads(stream.read(size))
    header.pop('__metadata__', None)
    assert len(header) == 174
    assert all(item['dtype'] == 'F32' and math.prod(item['shape']) * 4 == item['data_offsets'][1] - item['data_offsets'][0] for item in header.values())
    headers.append(header)
assert headers[0] == headers[1]
backbone = headers[0]
blocks = sorted({int(key.split('.')[1]) for key in backbone if key.startswith('blocks.')})
assert blocks == list(range(12)) and run['unfreeze_last_k_blocks'] == 4
prefixes = tuple(f'blocks.{index}.' for index in blocks[-4:]) + ('norm.',)
trainable = sum(math.prod(item['shape']) for key, item in backbone.items() if key.startswith(prefixes))
head = 2048 * (768 + 1) + 2048 * (2048 + 1) + 256 * (2048 + 1) + 65536 * (256 + 1)
assert (trainable, head) == (run['trainable_backbone_params'], run['trainable_head_params'])
weights = 2 * sum(item['data_offsets'][1] - item['data_offsets'][0] for item in backbone.values()) + 8 * head
adam, grad = 8 * (trainable + head), 4 * (trainable + head)
print(weights, adam, grad, round((weights + adam) / 2**30, 3), round((weights + adam + grad) / 2**30, 3))
PY
```
- 2026-12-04T10:44:44+08:00｜Sparsh 交互补件（非定时轮）｜Codex 核固定 OXT ZIP 3/3、原学生真实 train 前向 3/3（三任务各 32 对）；更新 0，未动 A800、FTP-1 或暂停表。下一步待原 owner 单步 CPU 预算。/Users/ztc/notes/机器人实验/xense-a800-20261117/dual-colab-sparsh-ftp1-20261203/sparsh/real-input-20261204/REPORT.md
