# Sparsh 真实输入验收｜2026-12-04｜前向通过，A800 未放行

来自原 runner 已登记的 HF 镜像，固定数据集 revision `12dec5890f9eb363e8ad004e293055977cf7ab50`。三个 ZIP 的整包 SHA-256 与训练原件清单 3/3 相符；codec 源码与该 revision 的 Git blob 3/3 相符，安装后 `zarr3.py` SHA-256 `9254db2dec3554581bb1de84a08bb3f216678f87ae2a874f8b5aae92df292687`。原件和独立 Mac 解码环境在 `/Users/ztc/Downloads/Sparsh-FTP1-20261203/oxt-pinned-12dec589`。未改原训练环境，未证明此次 codec 与历史 Colab 未固定的 main 逐字节相同。

使用原 `read_oxt_train_batch.py` 和历史学生权重：插胶塞 episode 0、叠三块 episode 2、方块入箱 episode 0，每任务 16 帧 × 右夹爪两指 = 32 对，三批均为原划分的 train。三份 JSON 含帧号和 SHA；每批得到 `[32,300,768]`，7,372,800/7,372,800 有限，CPU FP32，优化器更新 0。本次未取 dev 或 sealed 帧，不是收益评估。

复跑首批：
```sh
P="$HOME/notes/机器人实验/xense-a800-20261117/dual-colab-sparsh-ftp1-20261203"
R="$HOME/Downloads/Sparsh-FTP1-20261203/oxt-pinned-12dec589"
D="$HOME/Downloads/Sparsh-FTP1-20261203/colab-progress/20261203/sparsh"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 PYTHONPATH="$R/decode-site:$HOME/.cache/xense-sparsh/deps" "$HOME/Library/Caches/recap-stage2-20261130/venv/bin/python" -B "$P/sparsh/read_oxt_train_batch.py" "$D" xtac-umi-g1-insert-rubber-stopper 0 --zip "$R/TacVerse_OXT/xtac-umi-g1-insert-rubber-stopper.zip" --sparsh-repo "$HOME/repos/sparsh-tacverse-1203" --codec-sha256 9254db2dec3554581bb1de84a08bb3f216678f87ae2a874f8b5aae92df292687 --student-forward
```

下一步仅原 owner 在签认一次 CPU 更新预算和独立输出目录、持原锁后，沿 `sparsh/admit_one_update.py` 做真批 1 步、保存并异进程重载。没有代签、开 A800、恢复自动化或修改 WAITING_INPUT，FTP-1 不在本次范围。
