# TacVerse 全量 150 epoch

预处理、完整超参数、训练/验证损失审计、中断恢复与 NVMe 加速记录在 [LOG.md](LOG.md)；配置与验证快照归档在 [results/](results/)（[config.json](results/config.json)、[fast_io_runtime.json](results/fast_io_runtime.json)、[validation.jsonl](results/validation.jsonl)）。

数据是 `/home/holdon/Projects/TacVerse-full` 的 168 个任务，501944 对，输出目录 `ssl-run-20261212-tacverse-2ep`，目标 150 epoch / 279000 步。12 月 15 日 10:28 在 epoch 26 末（step 48360）因 `SIGKILL` 中断；17:45 恢复后定位到机械硬盘随机读瓶颈，随后将 215.4 GiB 缓存复制至本机 NVMe SSD 并切换至异步预取脚本 [train_sparsh_150_fast.py](scripts/train_sparsh_150_fast.py) 从 step 51180 续训（PID `4064518`，`tmux` 会话 `sparsh-tacverse-150`）。23:19:47 进度为 **step 54295 / 279000（epoch 30 / 150）**，最佳验证（epoch 29 / step 53940）重建 MSE **`0.0001084`**（PSNR **`39.65 dB`**），平均 **`1.93 秒/步`**（GPU 利用率 ~98%），剩余预计约 **5.0 天**。
