# 双 Colab 原任务接续流水

## 2026-12-03 22:17 轮（CST）

- 原 Orca run `acf6185b-8a55-4050-b947-8d18675e9883`，owner 为原 Orca self/Codex pane。核 `SCHEDULED.md` 22:13 的两路窄授权、最新可见同范围用户指令和本地 HOLD/DONE；未见后续双路 STOP。22:19 原子取得 `.scheduled-active`；全局 `COLAB_CONTROL_PAUSED.flag` 原样保留。
- **A · Sparsh-XTac-v2｜已产出 A3 对照。** 原 Drive 归档 `shasum -a 256 -c SHA256SUMS` **6/6**，包括原结果和两权重；原 A2 400/400、严格重载通过，不重训。`sparsh/A3-MATCHED-COMPARISON-20261203.md` SHA256 `c4bb2030786cb478f8d8de8d37f7e82dc28976c91f5cf2322afb651a711452d5`；相同预处理与样本，冻结/学生/教师、两种特征汇总、32 行开发指标，训练 1,200 / 开发 600 条，开发 6 个 episode，未启用正式留出。
- **A · LFS｜未收口。** 原中转 `4090b:~/work/colab-publish-20261203` 只检查本任务发布目录；开始前无匹配上传进程/锁，原分支 `chore/oc-sparsh-ftp1-progress-20261203` GitHub 回读 `6f0c51739bdb8a752164dc9b0123a9b89af8a40d`，未登记 LFS 指针。中转站学生大小 345,040,040 B（该站 SHA 未回读），旧教师仅 88,735,744 / 345,040,040 B。只将已校验本机教师流向独立临时文件 `.teacher.f2d8ec3d.acf6185b.safetensors`；135 秒超时 `124`，一次事后只读查验遇 `Broken pipe` 并超时 `124`。该临时文件字节数、远端尾进程和持锁状态未确认；不认定对象已传，不覆盖旧残件，不重试，未推 Git 分支、未改 main。**解锁：原发布 owner 提供同一中转会话的恢复回执**（能回读并确认前驱进程/锁终态、完整工作异本和 SHA）；只补缺对象，最终从该分支回读 2/2 对象 SHA。
- **B · FTP1-XTac-v1｜未启动。** 原 Chrome 无该 Colab 标签；原 Drive 账户精确搜索 `FTP1-XTac-v1-20261203` 无匹配，Tabbit 该查询显示无法刷新。不能判定文件不存在或 VM 退出。核旧快照 `/tmp/mon14_CHROME.json` SHA `c1b9ce9dfa059e071dac930d24faae322dacb7ba4279facfcc427c0160da71d8`（`/content/ftp1_v1/run.log`、split/norm 路径），`/tmp/mon17_CHROME.json` SHA `762409ec51ba533657bb1b80ef8b1bf759fc9a9966e6396c67b5388ed6af789c`（PIL 异常），本机修复 runner SHA `fcd1632503a20acb5012977a5da02618c5640460f4c11fb14aab6269c13157ee`（两本机副本相同，非云端脚本回执）。未取到原 RESULT、原日志正文、split/norm 正文或 checkpoint；原进程、设备与剩余授权预算未知。真实 OXT val 前向本轮 **0/1 个所需 batch**；B2/B3 没有新运行，不将旧合成推理或翻书 2/2 算入。**解锁：原 owner 恢复本轮原会话/Drive 的可读入口**，带来源身份取原件；先确认无重复进程、设备和原授权，才使用带 episode/frame ID 的真实 val batch 验修复。只有验证通过且原余量签认后才接 B2/B3，累计上限 80 不是配额授权。
- 下一轮：两个剩余动作都无可执行输入，置本目录 `HOLD`、不置 `DONE`；保留原调度配置，由原 owner 对满足解锁条件的路线单独验收后才解除项目门。未开启新 Colab、训练、其他调度、四机实验、A800、真机或正式留出。
- 2026-12-03T22:28:37+08:00｜用户解除双任务项目 HOLD；原件留于 HOLD.released-20261203-222837。原 Orca 预检通过，下次 22:40。保留全局暂停、原 owner、登录/预算与锁门；未手动触发。
- 2026-12-04T01:51+08:00｜[scheduled 修复，用户专项授权] 核实 `.scheduled-active/owner` 登记的 `orca_run=ebec3a67-7faf-4774-aa8a-b000a8ca6bee` / `codex_thread=01a23c59-45e6-7d10-836c-207905f5e4d1` 已于 `2026-12-03T14:44:27.783Z`（22:44:27 CST）因上游断流（`stream disconnected before completion`）到达 `task_complete` 且无活跃子命令进程，但未释放锁，导致 run #4–#11 连续 8 轮 `skipped_precheck`。已将僵尸锁归档至 `.scheduled-active.stale-20261204-0151`，并将 `032be3e0` 预检升级为只读 `precheck_colab_scheduled.py`（支持 35 分钟 TTL 与 `task_complete` 僵尸锁识别，防止后续断流永久死锁）。未修改实验脚本/权重或触发新训练。

- 2026-12-04T02:02:52+08:00｜032be3e0 已停表并回读；30 分钟只允许核锁，不授权按龄强拆。A 本机重验 Drive 原归档 6/6，A3 比较 SHA c4bb2030…；4090B 指定 LFS 残件只读 stat 一次，12s wall timeout/124，字节数及远端 SHA UNKNOWN，不再传或清理。B 原真实 OXT 验证 0/1；仅原 owner 恢复入口或另获新授权才处理。收据 scheduled-fix-20261204/。
- 2026-12-04T02:11:18+08:00｜按用户授权恢复双 Colab 原20分钟调度 032be3e0-ee57-41a2-8784-82ca8b464ac9，即时首轮 89dca369-60d4-4731-88db-f1bd1053bf93 状态 dispatched；未以派发作为训练证明。/Users/ztc/notes/机器人实验/xense-a800-20261117/dual-colab-sparsh-ftp1-20261203/SCHEDULED.md

## 2026-12-04T02:14:31+0800｜原调度第 12 轮

- 依 02:10 授权，核 Orca run 89dca369-60d4-4731-88db-f1bd1053bf93 与当前 pane 一致，原 owner 为 self；无 HOLD/DONE、无现役前驱锁，原子取得锁并登记线程 01a23d1a-5354-7822-af98-2d4f505082b0。旧归档锁未动。
- Sparsh：任务目录和原本机归档未发现新发布回执，跳过 LFS；不重复远端 stat、上传、训练、A3 或归档。
- FTP-1：原任务和原归档入口未见新原件；只读观察 Chrome 现有标签，无原 FTP-1 Colab 标签，已打开的列表显示「无法刷新」，未重发搜索。不据此判定云端文件不存在或 VM 退出。真实 OXT val 仍 0/1，B2/B3 未启动；待原 owner 恢复同一会话或 Drive 的可读入口，先核原件、进程、设备与原预算，再验证真实 batch。
- 保留原 20 分钟调度、全局暂停和原预算；不重复派发、不新建实例、不置 HOLD/DONE。

## 2026-12-04 02:24–02:31 CST｜准入首轮（原调度第 14 轮）

- 原 run `cefbc73d-a643-4330-9ec4-83db212ab9ee` 与当前 pane 匹配，沿原 Orca self owner。无 HOLD/DONE，02:24 原子取得 `.scheduled-active`，线程 `01a23d25-2c2a-7f20-93e1-4a3c4ea11f6e`；未动已归档前驱锁。
- **A · Sparsh｜待准备（非 READY）。** 新交接 `sparsh/A800-ADMISSION.md` SHA `a1c41936052b93a7a214597387ae656f6f01bfe3e9e87d07be92c1034dbc45b5`；可复跑脚本 `sparsh/check_a800_inputs.py` SHA `b568f3fa57873187de0614e11c6b56a15e3d3c007632acf0e2f9b84f5d653e0c`，按交接命令用既有 Python 3.12.13 venv，exit 0：base/student/teacher 的 SHA、严格 CPU 重载 **3/3**，合成输出每份 230,400/230,400 有限；原 manifest 互斥覆盖 **31/31**（19/6/6），未开任何帧。首次系统 Python 缺 einops，换已存在的缓存 venv；检查脚本的输出断言修为原函数真实形状 `[1,300,768]`。证实保存的是编码器，不可续 400→401；内折 scaler 未隔离已明示。原 owner 下轮查固定 OXT/codec 缓存并准备只读离线 train 路径；真实页批更新、保存/新进程重载及训练环境锁仍缺，不重跑 A3/400 步、不重传 LFS。
- **B · FTP-1｜阻断（非 READY）。** 新交接 `ftp1/A800-ADMISSION.md` SHA `b5df99bc7ca53c882d5470f20eb201485dc57ffe7436e6427b80ee818bf84400`；`cmp` 本机修复 runner 两副本通过，`python3 -B ftp1/run_ftp1_xtac_v1.py --help` exit 0；历史 pin 的两个配置 SHA **2/2**，主权重及配套仅引用原 T4 收据，未下载，公开 revision API 单次 12 s 超时，本轮不重试。拆出 split/norm/桥接键绑定要求，并查出旧入口没有 val-only 门、无法精确恢复、Drive 导出略过 delta 子目录。原 OXT val **0/1**、B2/B3 无更新；不再探测已知失败的原登录/搜索。原 owner 继续准备可隔离的 val-only 入口；原会话/Drive 可读及前驱、设备、预算确认后才验真实 batch。
- 本轮 0/2 READY，不置 HOLD/DONE；不新开 Colab、不启动 A800、无新训练更新、未使用正式留出。保持原 20 分钟调度和全局暂停标记；只释放本轮 own lock。

## 2026-12-04 02:41–02:46 CST｜准入第 2 轮（原调度第 15 轮）

- Orca run `5c8339e8-6573-4fa3-891f-90a2ecbba598` 匹配当前 pane，沿原 self owner；上轮已终态，检查无 HOLD/DONE 后 `mkdir .scheduled-active`，登记线程 `01a23d34-f7ad-7a42-ac31-2cd2ba6473c6`。
- **A · Sparsh｜待准备（非 READY）。** 交付 `sparsh/read_oxt_train_batch.py`（`9041ab46d584d6c4b2d60cb6906c13b17f1af3d4776a08c6bf010348aca99987`）及更新的 `sparsh/A800-ADMISSION.md`。`python3 -B sparsh/read_oxt_train_batch.py <原归档> <task> <episode>` 用三任务真实元数据选批 **3/3**（episode 0/2/0，每份计划 16 帧×2 指）；拒绝 dev、sealed、错误 ZIP **3/3**，两原 runner 与原归档 `cmp` 通过。指定本机归档、Sparsh 缓存和候选 venv 未找到原 ZIP 或固定 H264 codec，venv 亦缺 Zarr；没打开帧。真实 train batch **0/1**、更新/保存/新进程重载 **0/1**。下一项：原 owner 交匹配 ZIP 和固定 codec/环境，先跑只读真实 train 批，原余额签认后才接最小训练验收；不重复 400 步、A3 或 LFS。
- **B · FTP-1｜阻断（非 READY）。** 交付 `ftp1/check_oxt_val_inputs.py`（`53234ad2c22e8292bd5bfed751b63e8484d545bf2d7ca5fe6fe4a361fb753fb6`）及更新的 `ftp1/A800-ADMISSION.md`。`python3 -B ftp1/check_oxt_val_inputs.py <原owner清单> --owner-sha256 <独立SHA>` 是只读字节验收门；临时夹具 `verify` **16/16**，拒绝 owner SHA 错、缺角色、路径越界、篡改字节 **4/4**。真实原件 **0/16**、真实 val **0/1**，未执行 B2/B3。下一项：沿固定上游 loader 接单批 val-only 前向入口；仍须原 owner 提供原件并核原前驱、设备和预算，不重复旧登录/搜索/公开 API 失败。
- 准入 **0/2 READY**。不置 HOLD/DONE；原表回读 `enabled=true`、`*/20 * * * *`，下轮 2026-12-04 03:00 CST。无新训练、A800 或 Colab，未使用正式留出；原暂停标记及他人锁未改。

## 2026-12-04 03:01 CST｜准入第 3 轮（原调度第 16 轮）

- 原 run `acbfc33c-f2b1-4c18-a46a-22a3bfbab3be` 的 pane 与当前匹配，前轮 completed；无 HOLD/DONE，原子取得 `.scheduled-active`，线程 `01a23d47-4406-70d2-98e7-2ddf0026f579`。两原 runner 与下载归档 `cmp` **2/2**，两新入口 AST **2/2**。
- **A · Sparsh｜待准备，非 READY。** `sparsh/read_oxt_train_batch.py` SHA `17ccc2994d382d90c81b0eba73b990d178a969c9d031d87217f7d909bdcf273b`，更新后的 `sparsh/A800-ADMISSION.md` 给完整离线命令。真实 stopper split/audit 元数据选择 **1/1**；固定 checkout **1/1**， codec/有限 token 夹具 **2/2**，负例 **4/4**；无 ZIP 时禁止前向。新入口可核 codec `zarr3.py` 字节、严格载原学生并以 CPU FP32 取 `[32,300,768]` 有限 token 收据，不做更新。公共 codec 源单次连接超时，未取得可核文件，未重试。仍需原 owner 提供匹配 ZIP、原 codec/锁定环境（含独立 SHA）；真实批/前向 **0/1**，更新/保存/新进程重载 **0/1**，不重跑 400 步/A3 或 LFS。
- **B · FTP-1｜阻断，非 READY。** `ftp1/check_oxt_val_inputs.py` SHA `58425d006c89689f2ad0e4e8624e291f3997483f10088ff29718f908a9bc6a94`，命令见 `ftp1/A800-ADMISSION.md`。回读历史固定上游源码 **2/2**：通用 loader 会先建 train；val 也需要共享 norm，且全局 episode 依赖未排序的 Zarr 枚举。输入门补共享 norm 及 val-only membership，夹具 **17/17**、成员 **1/1**、拒绝 **6/6**。真实原件 **0/17**、真实验证前向 **0/1**。原 owner 须交原包及有序 store/episode 身份图，不能自行排序替换；随后才在私有暂存沿只读 val 路径做一批 resize/动作有限性。未重试旧登录/搜索、未启动 B2/B3。
- 准入 **0/2 READY**。无新训练、A800 或新 Colab；没置 HOLD/DONE、没改表。原表 `enabled=true`，下一轮 2026-12-04 03:20 CST。本轮仅释放自己持有的锁。
- 2026-12-04T03:10:58+08:00｜保持02:21准入授权及原20分钟周期；补 WAITING_INPUT 外部等待门，原 owner 判断两路均无本地可推进项时置标志。隔离测试：仍有工作/双路等待无新输入/新WAKE/HOLD → 0/1/0/1，未访问浏览器、未触发模型。

## 2026-12-04 07:07 CST｜A800 准入（原调度第 28 轮）

- 当前 pane 对应原 Orca self run 7342e7c8-e734-460e-8748-22d7f3036d8d；#27 completed 且 native task_complete。另核旧 #20 状态仍 dispatched，但同 pane 线程 01a23d90-838b-7792-bf98-68916e43aac8 于 04:26:08 CST native task_complete、无相关活跃执行子项；未处置其 pane。无 HOLD/DONE/在途锁，07:02 原子 mkdir 取锁，线程 01a23e23-00e3-7d32-af96-80e528b2f57c。两原 runner 与下载归档 cmp **2/2**。
- **A · Sparsh｜待准备，非 READY。** 新产物 sparsh/upstream-fee6a05-source.tar.gz（109,667 B，SHA 1a2ecd7a3e362de5e4eef06b82b21a796869ec3c5aa9ac1fabe65086618e066a），包含训练源码、配置、依赖声明与许可。gzip -dc 后 git get-tar-commit-id **1/1**，逐个与固定 commit blob 比对 **162/162**。未重跑 A2/A3、既有 CPU 重载或 LFS。原 owner 下一项：交固定 ZIP、codec/环境及独立 SHA，执行既有只读真实批入口；真实批/前向 **0/1**，真实更新/保存/新进程重载 **0/1**。
- **B · FTP-1｜阻断，非 READY。** 扩展 ftp1/check_oxt_val_inputs.py（SHA e67820026fde5b52c1cfbe7f15d567f09e4a262140b492a3b60d80bb8fab6321），由 owner 独立签认的清单再绑定原有序 Zarr、固定任务 ZIP 与 store 内 episode/frame 界限。CLI --help 通过；离线夹具字节 **18/18**、帧身份 **2/2**、旧路径 **1/1**、拒绝 **9/9**。真实原件 **0/18**、真实 val **0/1**，未重试旧入口或启动 B2/B3。原 owner 下一项：在私有暂存实现 val-only loader 的运行时 ID 对齐（实际过滤后索引必须匹配），等原包与前驱/设备/预算证据齐备后才执行真实前向。
- **0/2 READY**；不置 HOLD/DONE/WAITING_INPUT，不停表，原表 enabled=true、每 20 分钟，下轮 2026-12-04 07:20 CST。未启动训练/A800、新建 Colab、动他人锁或使用正式留出。

## 2026-12-04 07:26 CST｜A800 准入（原调度第 29 轮）

- 当前 pane 与原 Orca self run `44b5ab0f-5695-4bb8-86bd-341b65ca87ce` 匹配；第 28 轮 Orca completed 且 native task_complete（07:08:59 CST）；无 HOLD/DONE/在途锁，07:21 原子 mkdir 取锁（线程 `01a23e35-50a7-7431-95c2-4039a4afce91`）。两原 runner 对下载归档 cmp **2/2**，无新下载原件；不重跑 A2/A3、LFS 或旧失败路径。
- **A · Sparsh｜待准备，非 READY。** 新产物 `sparsh/oxt-train-admission-candidates.json` SHA256 `2bb6978ee5aa4a42b8258b8d4a6c4aeaa676766977c3400e721f0359bcdc12ed`。复用原元数据入口并独立回读，**19/19** train episode（6+6+7，任务 **3/3**）的 32 对批候选不越界，dev/sealed **0** 条。无 ZIP 校验、解码或前向；真实批/前向 **0/1**、更新/保存/新进程重载 **0/1**。沿原 owner 可先补离线单步初始化及新进程重载入口；执行仍须任一原 SHA ZIP、固定 codec/环境和原预算签认。
- **B · FTP-1｜阻断，非 READY。** 新产物 `ftp1/read_bound_val_frame.py` SHA256 `1dbacf209a6076ea1159663be9befcbbf90a32a95405e876850ec22e2d357118`。固定 loader 文件 SHA **2/2**；`python3 -B ftp1/read_bound_val_frame.py` 对实际 loader 字段的夹具 **1/1**、读前拒绝 **7/7**。只按已验 owner 顺序、实际 val 索引与 episode 边界取一条；过滤的帧不替换。真实原件 **0/18**、真实 val 前向 **0/1**，未运行 B2/B3。下一项：接私有 staging 与只读 resize/有限性收据；真实执行等原 owner 补齐原始绑定、前驱终态、设备与预算。
- **0/2 READY**；不置 HOLD/DONE/WAITING_INPUT，不停表。原表回读 enabled=true，下一轮 2026-12-04 07:40 CST。无新训练、A800 或新 Colab，未动他人锁或使用正式留出。

## 2026-12-04 07:46 CST｜A800 准入（原调度第 30 轮）

- 当前 pane 与原 Orca self run 49ebe881-3612-4e86-8a37-43d545e8d284 匹配；第 29 轮 Orca completed；2026-12-04T07:41:05+0800 原子 mkdir 取锁（线程 01a23e47-a0c7-71b0-9500-d3d0c59e8e7f）。两个原 runner 与下载归档 cmp **2/2**，未重跑 A2/A3、LFS 或原入口失败。
- **A · Sparsh｜待准备，非 READY。** 新产物 `sparsh/admit_one_update.py`，SHA256 bf7a6651609bc94d62e3fbb00b6a9f61d98feac919b5bfc6b6a5c3f867cbd8ba。CPU FP32、预算绑定单步且用新目录，仅从归档学生初始化；同进程参数差／保存后另起进程验双 SHA 和严格重载，不是精确续训。`python3 -B sparsh/admit_one_update.py self-check`：预算夹具 **1/1**、拒绝 **7/7**；桩编排 **1/1**、同目录重复拒绝 **1/1**，未调用优化器或模型重载。真实批/前向 **0/1**，实际更新/保存/新进程重载 **0/1**。解锁：原 owner 提供任一匹配 ZIP、固定 codec/环境及签认本次 CPU 预算。
- **B · FTP-1｜阻断，非 READY。** 新产物 `ftp1/probe_bound_val_resize.py`，SHA256 5096955953d45a28c86f75a84249ad0b447f961f8287e38129aa0a7d15c5b1b1。接原索引门和单帧 resize；用缓存 venv 执行 `python -B ftp1/probe_bound_val_resize.py`：Pillow 旧异常复现 **1/1**、修复 **1/1**、拒绝 **6/6**，相机输出有限 **150,528/150,528**。属于合成夹具及标签检查，不是模型动作前向。真实原件 **0/18**，真实 val resize/前向各 **0/1**。下一项先做原 ZIP、split/norm 的私有只读暂存；真实执行等原 owner 补原件、前驱终态、设备与预算。未启动 B2/B3。
- **0/2 READY**；不置 HOLD/DONE/WAITING_INPUT，不停表。原表 enabled=true、原周期 20 分钟，下轮 2026-12-04 08:00 CST。无新训练、A800、Colab 或正式留出。

## 2026-12-04 08:05 CST｜A800 准入（原调度第 31 轮）

- 原 run `a68b34b1-ed33-4782-9506-704736dd17b2` 对应当前原 Orca self pane，第 30 轮 Orca completed；无 HOLD/DONE/WAITING_INPUT/在途锁，08:01:04 CST 原子 `mkdir` 取锁，线程 `01a23e59-f0e4-7941-8cec-ae12ad78a395`。两原 runner 对下载归档 `cmp` **2/2**、指定下载目录无新交包。不重跑 A2/A3、LFS、旧登录/搜索和原失败入口。
- **A · Sparsh｜待准备，非 READY。** 对齐 `SCHEDULED.md` 锁回执与单步入口，补登记 `terminal_pane`（新版文档 SHA256 `7031cb47264ef351f4511fe8ff5fc7b77f0c6aaa9c9d06094ef3698735a806a3`）；本机 `python3 -B` 调用 `admit_one_update.check_project_gate()` 在本轮实际锁下 **1/1**，分别替换 `ORCA_PANE_KEY`、`CODEX_THREAD_ID` 拒绝 **2/2**。未执行模型或优化器。真实 train 批/前向 **0/1**，更新/保存/新进程重载 **0/1**。原 owner 须交匹配 ZIP、固定 codec/环境及本次 CPU 预算；先只读验真批，再按签认执行最小更新。
- **B · FTP-1｜阻断，非 READY。** `ftp1/check_oxt_val_inputs.py` 增加原 ZIP 与原 split/norm 等 8 件私有暂存，SHA256 `d57916be3d2c9a02ae6e32d9681dbef227f2778794efb8d1d86922fe80bf839b`。`python3 -B ftp1/test_stage_oxt_val_inputs.py`：合成清单绑定 **18/18**、只读复制和逐件回读 SHA **8/8**、拒绝 **7/7**，CLI `--help` 退出 0；未解包或跑模型。真实原件 **0/18**、真实 val resize/前向各 **0/1**。下一项接私有布局、固定 val-only loader 与桥接/有限性；真实执行仍等原 owner 补原件、前驱终态、设备与原预算，未启动 B2/B3。
- **0/2 READY**；不置 HOLD/DONE/WAITING_INPUT，不停表。原表回读 enabled=true、`*/20 * * * *`，下轮 2026-12-04 08:20 CST。无新训练、A800、新 Colab 或正式留出。本轮只释放本轮锁。

## 2026-12-04 08:26 CST｜A800 准入（原调度第 32 轮）

- 原 Orca self run `d51c9ea7-a00f-427e-89ce-c1e1322e6cc6` 匹配本轮 pane，前驱 #31 completed；08:21:06 CST 原子取锁，线程 `01a23e6c-3f62-7ce0-9292-1e1fa6f014e0`。原 runner 对下载归档 `cmp` **2/2**，指定目录无新交包。未重试 LFS、旧入口、已完成训练或 A3。
- **A · Sparsh｜阻断，非 READY。** `sparsh/A800-ADMISSION.md` 补固定 checkout 的缓存环境实测和可运行命令：CPU adaptation 符号来源 **5/5**；ZIP 解码栈 `zarr/numcodecs/imagecodecs/oxt_h264_codec` 可发现 **0/4**，未安装或替换 codec。真实 train 批/前向及更新/保存/异进程重载各 **0/1**；原 owner 需交匹配 ZIP、固定 codec/环境，先只读验批，单步另需本次 CPU 预算签认。
- **B · FTP-1｜阻断，非 READY。** 新增 `ftp1/plan_val_layout.py` SHA256 `9ed94fb6fa1736da52151c505bfd2daf2ab67a6fcf27badeb0318e4c7b11d2ae`；`python3 -B ftp1/test_stage_oxt_val_inputs.py`：原件绑定夹具 **18/18**、只读暂存 **8/8**、布局两种根 **2/2**、布局拒绝 **4/4**，无解包/取帧或模型。真实原件 **0/18**，真实 val resize/前向各 **0/1**；下一项接私有布局与固定 val-only loader，核实际枚举顺序再接桥接/前向，真实执行仍需原件、前驱终态、设备及预算验明。未启动 B2/B3。
- **0/2 READY**；不置 HOLD、DONE 或 WAITING_INPUT，不停表；原表回读 enabled=true、下轮 2026-12-04 08:40 CST。本轮仅释放本轮锁。无新训练、A800、新 Colab 或正式留出。

## 2026-12-04 08:40 轮 CST｜A800 准入（原调度第 33 轮）

- 原 Orca self run `2d17be82-643a-41b7-abd0-1a562f3acfc6` 对应当前 pane，#32 completed；08:41:48 CST 原子取锁，线程 `01a23e7e-8eb9-7311-a17c-9638fd4c9cf0`。两原 runner 对下载归档 `cmp` **2/2**；指定目录无新交包。未重试既有 LFS、登录、公开下载或已完成 A2/A3。
- **A · Sparsh｜阻断，非 READY。** `sparsh/A800-ADMISSION.md` 新增可重算的单卡显存静态下限（SHA256 `9648e3c84fea8979f932b2b2826f8f78592e51523896ae1f46a2b38a20efc838`）；文内 `python3 -B` 读 header **2/2**、每份 174 张量，可训练组与原 RESULT **2/2**：双 backbone/head＋AdamW 矩 **1.199 GiB**，若同时驻留完整 FP32 梯度 **1.391 GiB**。不含激活或工作区，不是实测峰值。真实 train 批、前向、更新/保存/异进程重载各 **0/1**；原 owner 交匹配 ZIP 及锁定 codec/环境后只读验批，单步仍需当次预算签认。
- **B · FTP-1｜阻断，非 READY。** `ftp1/plan_val_layout.py` 新增私有 `--out`（SHA256 `4935c9a94b2e99f8495068305fca7b6ee894ca456cd9e7e4681d24d4d015877f`）。`python3 -B ftp1/test_stage_oxt_val_inputs.py`：合成解包文件 **4/4**、norm/split/触觉配置回读 **4/4**、派生配置 **1/1**；拒绝错序、覆盖和源内输出 **3/3**。真实原件 **0/18**、真实 resize/前向各 **0/1**；下一项接固定 val-only loader，禁 LMDB 缓存和 split 生成，核实际枚举及原索引，真实执行仍须原件、原前驱终态、设备与预算。未启动 B2/B3。
- **0/2 READY**；未置 HOLD、DONE 或 WAITING_INPUT，未停表；原表回读 `enabled=true`，下轮 2026-12-04 09:00 CST。无新训练、A800、新 Colab 或正式留出；只释放本轮锁。

## 2026-12-04 09:00 轮 CST｜A800 准入（原调度第 34 轮）

- 原 Orca self run `77ac608c-6c49-4e9a-9912-619f0cca5ad8` 对应当前 pane，#33 completed；09:01:38 CST 原子取锁，线程 `01a23e90-de6e-76e0-b3c3-0fe6d8d1fa7d`。两原 runner 与下载归档 `cmp` **2/2**，指定目录未见新交包。未重试原失败入口、LFS 或已完成 A2/A3。
- **A · Sparsh｜阻断，非 READY。** 本轮不重跑：真实 train 批/前向、单步更新/保存/异进程重载各 **0/1**。原 owner 需任一匹配 ZIP、固定 codec/环境才可先只读验批；单步另需当次 CPU 预算签认。原 `sparsh/A800-ADMISSION.md` 保留。
- **B · FTP-1｜阻断，非 READY。** `ftp1/read_bound_val_frame.py` 接私有布局与固定 val-only loader，SHA256 `841e41c6ee45e7fa2a19060433bab42a5e313bbed75c51391610c51494104aeb`。`python3 -B ftp1/test_stage_oxt_val_inputs.py`：桩构造、加载 norm、身份绑定后读一条 **3/3**，错误 SHA、split 生成、split 路径替换、外部 norm、篡改 norm 拒绝 **5/5**；原索引门 **1/1**、拒绝 **7/7**，Pillow 合成修复 **1/1**、拒绝 **6/6**。真实原件 **0/18**、真实 OXT resize/前向各 **0/1**。下一项接锁定 CPU/codec 的预处理驱动，把同一条真实样本交 resize 检查，完成后再接桥接及前向；真实运行仍等原 owner 补齐原件、核前驱终态、设备和预算。未启动 B2/B3。
- **0/2 READY**；未置 HOLD、DONE 或 WAITING_INPUT，未停表。原表回读 `enabled=true`，下轮 2026-12-04 09:20 CST。无新训练、A800、新 Colab 或正式留出。

## 2026-12-04 09:20 轮 CST｜A800 准入（原调度第 35 轮）

- 原 Orca self run `bf228c1e-bd34-46fc-b94b-9b1e32053b8f` 对应当前 pane，前驱第 34 轮 `completed`；09:21:06 CST 原子取锁，线程 `01a23ea3-2eb6-7160-9acc-3606fa014d40`。两原 runner 对下载归档 `cmp` **2/2**；指定归档未见新增原件。未重试旧入口、公开下载、LFS、A2/A3 或训练。
- **A · Sparsh｜阻断，非 READY。** 沿已交付 `sparsh/A800-ADMISSION.md`：真实 train 批/前向 **0/1**、更新/保存/异进程重载 **0/1**。原 owner 交匹配 ZIP、固定 codec/环境后先只读验批；真实单步另需当次 CPU 预算签认。本轮不重做先前验收。
- **B · FTP-1｜阻断，非 READY。** `ftp1/probe_bound_val_resize.py` 接原 pane/线程、CPU 单样本预算、固定 checkout、原 lock/codec 字节和私有 val 布局，复用原身份读取和同一帧 resize 检查。源码 SHA256 `01f2f5c19bd95e193320224471c8f9e2649cf5da81b9b0b87fe585e36db9ebe4`。`$HOME/Library/Caches/recap-stage2-20261130/venv/bin/python -B ftp1/probe_bound_val_resize.py --self-check`：合成身份 **1/1**、owner/预算接受 **2/2**、拒绝 **8/8**；Pillow 旧故障、修复各 **1/1**、拒绝 **6/6**。`python3 -B ftp1/test_stage_oxt_val_inputs.py`：桩构造/norm/取帧 **3/3**、构造前拒绝 **5/5**。真实原件 **0/18**、真实 resize/模型前向各 **0/1**；真实驱动未执行，仍需原件、离线环境、前驱终态与设备/预算证据。下一轮可先做 Xense 桥接 role/key/shape 离线门，不依赖新 ZIP；未启动 B2/B3。
- **0/2 READY**；未置 HOLD、DONE 或 WAITING_INPUT，未停表。原表回读 `enabled=true`，下轮 2026-12-04 09:40 CST。无新训练、A800、新 Colab 或正式留出。

## 2026-12-04 09:40 轮 CST｜A800 准入（原调度第 36 轮）

- 原 Orca self run `610cab61-6586-4e45-b62a-26c6d337be35` 匹配当前 pane，前驱第 35 轮 `completed`；09:41:28 CST 原子取锁，线程 `01a23eb5-7eaa-7013-855b-36a20e4dcd6c`。两原 runner 和下载归档 `cmp` **2/2**；指定归档未见新增原件。未重试旧入口、公开下载、LFS 或已完成 A2/A3。
- **A · Sparsh｜阻断，非 READY。** 未重做旧验收。真实 train 批/前向、更新/保存/异进程重载各 **0/1**；原 owner 交任一匹配 ZIP、固定 codec/环境后先只读验批，单步另需当次 CPU 预算签认。沿用 `sparsh/A800-ADMISSION.md`。
- **B · FTP-1｜阻断，非 READY。** 新增 `ftp1/check_xense_bridge.py`（SHA256 `3cbf4268b80c28c2bfee7ee2bd2adaf63eaff17c9fc7ebc3dd6394b0ef7dc255`），只核显式 Xense 角色、唯一 tokenizer 和 GelSightMini 捐赠文件的严格 key/shape。`CUDA_VISIBLE_DEVICES='' "$HOME/Library/Caches/recap-stage2-20261130/venv/bin/python" -B ftp1/check_xense_bridge.py --self-check`：合成角色/目标 **1/1**、张量 **2/2**、错误绑定拒绝 **7/7**；现有 `python3 -B ftp1/test_stage_oxt_val_inputs.py` 回归通过（合成原件绑定 **18/18**、桩加载器 **3/3**）。真实原件 **0/18**、真实 resize／桥接兼容性／前向各 **0/1**，未加载权重。下一轮可把桥接角色绑定到同一 val 样本的传感器、面积和形状；真实验证仍需原 owner 给原件、确认前驱终态与设备／预算。未启动 B2/B3。
- **0/2 READY**；未置 HOLD、DONE 或 WAITING_INPUT，原表回读 `enabled=true`，下轮 2026-12-04 10:00 CST。无新训练、A800、新 Colab 或正式留出。
- 2026-12-04T09:58:16+08:00｜[用户授权停表] 依据用户 09:57:51「同意」指令，在 10:00 第 37 轮触发前落盘 `WAITING_INPUT` 并将 `032be3e0-ee57-41a2-8784-82ca8b464ac9` 回读设为 `enabled=false`（备份见 `scheduled-fix-20261204/032be3e0-{before,after}-stop-0958.json`）；核实无活跃 `.scheduled-active` 锁，当前全机 Orca 自动化启用数为 0。保留既有离线准入脚本与全局暂停标志，待真实 OXT ZIP/固定 codec 或原 FTP-1 会话/Drive 原件就绪后再恢复。
