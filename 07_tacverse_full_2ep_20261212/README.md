# TacVerse 全量 150 epoch

预处理、中断恢复与 NVMe 加速记录在 [LOG.md](LOG.md)。

数据是 `/home/holdon/Projects/TacVerse-full` 的 168 个任务，501944 对，输出目录 `ssl-run-20261212-tacverse-2ep`，目标 150 epoch / 279000 步。12 月 15 日 10:28 在 epoch 26 末（step 48360）因 `SIGKILL` 中断；17:45 恢复后定位到机械硬盘随机读瓶颈，随后将 215.4 GiB 缓存复制至本机 NVMe SSD 并切换至异步预取脚本 [train_sparsh_150_fast.py](scripts/train_sparsh_150_fast.py) 从 step 51180 续训（PID `4064518`，`tmux` 会话 `sparsh-tacverse-150`）。22:59:24 进度为 **step 53678 / 279000（epoch 29 / 150）**，最佳验证（epoch 28 / step 52080）重建 MSE **`0.0001098`**（PSNR **`39.59 dB`**），平均 **`1.91 秒/步`**（GPU 利用率 ~98%），剩余预计约 **5.0 天**。
