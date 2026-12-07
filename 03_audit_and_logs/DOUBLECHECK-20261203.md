# Sparsh / FTP-1：双路只读复核（2026-12-03）

## 14:40 CST 用户暂停：Sparsh v2、FTP-1 v1 均 HOLD

暂停两任务的新运行、重试和自动接续；下方原 owner 下一步仅存档，须用户明确恢复后方可执行。保留原控制暂停标志、所有已存证据和运行时临时文件，不删除实例。本次未重连或执行 notebook；无云端进程退出或停止计费回执，不能将本地 HOLD 当作 VM 已停。

阶段验收：重新核对原终端快照 SHA（见下），Sparsh 只接收 SSL 400/400 步的日志，不接受重载、下游收益或全任务完成；FTP-1 接收 PIL 异常证据和既有本机两腕缩放 2/2 的局部验证，不接受云端修复生效或微调完成。本机项目和下载目录未发现本轮两个命名的最终 RESULT 文件：0/2。不用旧 notebook 的结果补齐。

**裁决：工程进度有证据，触觉适配收益未证实；暂不据此扩大到 8×A800。** 本地项目收到的最终 RESULT JSON 为 0/2；没有查询远端实时 PID、刷新 Colab、修改实验脚本或发起训练。下列来源是当时的终端快照，不是当前在线状态。未把同一 notebook 里更早的 XTAC_T4_RESULT、FTP_W_ACTION 或其他窗口的结果归入本次。

## 分轨证据

| 路线 | 当时能核实的事实 | 不能据此认定 |
|---|---|---|
| Sparsh v2（A） | `/tmp/tab_end_out.json` 终端末段 `[05:49:25] SSL step 400/400`，末步 loss=126.9125、grad_norm=3.175、峰值显存标作 5.37 GB。A 脚本 SHA 与交接一致。 | 日志止于训练步数；尚无本轮本地 checkpoint 重载收据或 A3 同一 dev 样本上冻结 vs 适配的比较。 |
| FTP-1 v1（B） | `/tmp/mon14_CHROME.json` 列出 `independent_norm_stats_all_t0_zscore.json` 与 `train_val_split.json`；`/tmp/mon17_CHROME.json` 显示样本缩放进入 PIL 后抛 `TypeError: Cannot handle this data type: (1, 1, 3), <f4`。 | 文件名不等于已验证统计量/划分；后续本机脚本 SHA 已变，未取得该版本在原 Colab 的上传、执行和 B2/B3 退出收据。已确认的微调步数未知，不记作 80 步。 |

核验原文件（Mac）：

```sh
shasum -a 256 sparsh/run_sparsh_xtac_v2.py ftp1/run_ftp1_xtac_v1.py /tmp/tab_end_out.json /tmp/mon14_CHROME.json /tmp/mon17_CHROME.json
```

依次为 `7ea1e0aa7f829f7ef396997f1b1fbeed7e15284c4f016e70e002e26bc0de9c03`、`fcd1632503a20acb5012977a5da02618c5640460f4c11fb14aab6269c13157ee`、`9852684023e4e0df366a4ccc3221aba1c3f00c93580313f3e612eb748db00c2e`、`c1b9ce9dfa059e071dac930d24faae322dacb7ba4279facfcc427c0160da71d8`、`762409ec51ba533657bb1b80ef8b1bf759fc9a9966e6396c67b5388ed6af789c`。B 交接时的 SHA 前缀为 `ebcbf9aa`，不能用旧日志证明现版已运行。

## 静态核查：问题、影响与最小修正

| 级别 | 代码位置（A/B 为上表脚本） | 发现与处理 |
|---|---|---|
| BLOCKER | A:1361；B:865 | 两份结果未取回，不能比较模型或批准扩算。先由原 owner 提供 RESULT、SHA256SUMS、退出/重载与阶段日志。 |
| HIGH | A:303、334、1243、1246 | 划分前审计会读手关节标签（含后来 sealed 的 episode）；没有证据说它们进入拟合，也不能写“sealed 从未查看”。正式留出应先划分，再仅对 train/dev 做内容审计。 |
| HIGH | A:723、737、773、786、1304 | scaler 用所有训练 episode 拟合再做组间交叉验证；选型分数不是完全折外。把 scaler 与 probe 放入每一折再重算；不能据此说 dev 标签泄漏。 |
| HIGH | B:546、630；`/tmp/ftp1_src/data_loader.py:605` | 最多取 12 个迭代，未保存 episode/frame ID；加载器可以循环，错配偏移不保证跨 episode。保存并核对唯一 ID、不同 episode 的配对以及每任务分母。 |
| HIGH | B:345、567、673；`/tmp/ftp1_src/zarr_train_ftp1_utils.py:1000` | 权重下载未绑定不可变版本，非严格加载可能跳过参数，桥接为空仍进入名为 bridged 的探针。记录 revision、权重 SHA、允许缺失的键；未桥接则标记 SKIP 而非有效比较。 |
| MEDIUM | A:541、865；B:32、426 | A 目标是手关节及同侧腕部位移，不是力、滑移或闭环成功；跨任务乱序不能排除任务身份。B 只有两个任务，A 有三个，不直接横比；norm 缓存须与本次 split、数据和配置绑定。 |

通过项（方法而非结果）：A 的 SSL 按 train episode 取样，预处理按 `train_cv_mae` 选；官方 DINO 前向、反传、EMA 与重载断言都存在（A:942、1121、1185）。B 的比较以 val loader 动作为参考，三个输入条件复用相同扩散噪声（B:600–636）；优化器实际调用见 B:765–772。不能把这些代码路径当作已执行记录。

## FTP-1 图像缩放：可重放的 CPU 检查

上游 `dataset_zarr.py:1640` 生成 `float32 [-1,1]`；`transforms.py:190` 按模块属性调用 resize。下例从**现版脚本**抽取该函数，与本机 openpi-client 的 PIL 实现对照，不导入训练入口、不联网。合成 RGB 只用于检验 dtype/尺寸，不是千觉真实样本。2026-12-03 实测原函数复现 Colab 同类异常；三项断言通过，尺寸 `(2,224,224,3)`、对照最大绝对误差 `0.0`。本机 openpi-client 文件 SHA `d48b4bd7f44e79fe6db8a8e07c9161144fa250be686e1245014a8b47e6171977`；未核远端依赖哈希。

```sh
cd /Users/ztc/notes/机器人实验/xense-a800-20261117/dual-colab-sparsh-ftp1-20261203
python3 - <<'PY'
import ast, runpy, typing
from pathlib import Path
import numpy as np
path = Path('ftp1/run_ftp1_xtac_v1.py')
node = next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef) and n.name == '_float_safe_resize_with_pad')
orig = runpy.run_path(str(Path.home() / 'repos/openpi-upstream-20261114/packages/openpi-client/src/openpi_client/image_tools.py'))['resize_with_pad']
ctx = {'np': np, 'Any': typing.Any, '_orig_resize_with_pad': orig}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ctx)
resize = ctx[node.name]
rgb = np.random.default_rng(42).integers(0, 256, (2,400,700,3), dtype=np.uint8)
img = rgb.astype(np.float32)/255*2-1
try: orig(img,224,224)
except TypeError as exc: assert 'Cannot handle this data type' in str(exc)
else: raise AssertionError('original failure not reproduced')
out = resize(img,224,224)
assert np.array_equal(out,orig(rgb,224,224).astype(np.float32)/255*2-1) and out.shape == (2,224,224,3)
assert resize(out,224,224) is out
assert np.array_equal(resize(rgb,224,224),orig(rgb,224,224))
print('CPU resize 3/3')
import hashlib
sample = Path('../ftp1-colab/xtac-e0-f303-raw-v1.npz')
assert hashlib.sha256(sample.read_bytes()).hexdigest() == '56b858aff481e70351e34d8d7c7d6e948c8f6f8cda9f3c5cdc3b1242d039b34f'
with np.load(sample, allow_pickle=False) as data:
    assert (int(data['episode_index']), int(data['frame_index'])) == (0, 303)
    for view in ('left_wrist', 'right_wrist'):
        pixels = data[view]
        assert pixels.shape == (480,640,3) and pixels.dtype == np.uint8
        result = resize(pixels.astype(np.float32)/255*2-1,224,224)
        reference = orig(pixels,224,224).astype(np.float32)/255*2-1
        assert result.shape == (224,224,3) and result.std() > 0 and np.isfinite(result).all()
        np.testing.assert_array_equal(result, reference)
        print(view, hashlib.sha256(result.astype('<f4').tobytes()).hexdigest())
PY
```

**真实图像增量（2026-12-03）**：翻书 episode 0 / frame 303 的左右腕 **2/2 路**通过，`float32` 输出与 uint8 参考逐像素相同，最大绝对误差均为 0。输出小端 float32 字节 SHA256：左 `fa17876a9fc9c17c55742ad5cfce20ecd4109fd57df433cbe01c5160419ceb4c`，右 `1f79df2094a3aee24456e696bbddae74b6b3fad148619d4aba4e3607ecf880b3`。复用已归档的 NPZ，仅解包两幅相机图及两个 ID，未将触觉、状态或未来标签送入测试。**一个时刻、两路腕部相机，不是两个 episode**。翻书不在本次 B 路的两个 OXT 任务内，未运行策略前向。另尝试获取原任务 `insert-rubber-stopper` ZIP，本次在限时内仅收到 663902 / 77456711 字节，不作数据来源，未解包、不重试。优先从原会话取现有 split、统计量和带 ID 的 val 样本。

## 下一步（原 owner，不新起运行）

1. A：先取 `MyDrive/Sparsh-XTac-v2-20261203` 或原 `/content` 输出的 `RESULT_SPARSH_V2.json`、SHA 清单、重载证据；对照相同 dev episode 的冻结/适配结果。若未写完，先保全已有权重，不重训 400 步。
2. B：先核原会话 run.log、进程、脚本 SHA 与 `MyDrive/FTP1-XTac-v1-20261203`。若仍运行只取结果；若旧进程已退出、当前版本无成功结果，原 owner 先用一个带 episode/frame ID 的真实 val batch 走完 resize、前向和有限值检查，再决定是否接 B3。不要为修 PIL 重算统计。
3. 放大前：补独立 episode 的配对统计、基模和桥接参数清单、split/norm 哈希；再核多卡每 rank 的采样与有效 batch。许可证、色序、解码器跨 episode 边界及真实传感器语义未在本轮独立验收。未进行 A800、硬件或新 Colab 操作。
