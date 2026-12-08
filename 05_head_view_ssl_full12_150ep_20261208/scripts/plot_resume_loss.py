"""绘制中断前的真实训练与验证曲线，平滑仅使用已经观测到的历史值。"""
import json
import os
import argparse
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/sparsh-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

WORK = Path('/home/summer/Documents/Codex/2026-12-06/ff')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, default=WORK / 'work/train150/pre-resume-14135')
parser.add_argument('--out', type=Path, default=WORK / 'outputs/train150')
args = parser.parse_args()
SOURCE, OUT = args.source, args.out
OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(line) for line in (SOURCE/'training.jsonl').read_text().splitlines()]
valid = [json.loads(line) for line in (SOURCE/'validation.jsonl').read_text().splitlines()]
steps = np.array([row['step'] for row in rows])
vsteps = np.array([row['step'] for row in valid])
assert np.array_equal(steps, np.arange(1, 14136))
window = 100


def values(records, key):
    result = np.array([row[key] for row in records], dtype=float)
    assert np.isfinite(result).all()
    return result


def smooth(array):
    return np.convolve(array, np.ones(window)/window, mode='valid')


font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family': font.get_name(), 'font.size': 10, 'axes.unicode_minus': False,
                     'svg.fonttype': 'path'})
fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=160)
fig.patch.set_facecolor('white')
fig.subplots_adjust(left=.07, right=.975, top=.83, bottom=.13, wspace=.23, hspace=.38)
fig.text(.07, .96, 'Sparsh DINO · 中断前的训练与验证曲线', fontsize=22, weight='bold', color='#172635')
fig.text(.07, .911, '14,135 / 23,400 步  ·  已完成 90 个 epoch，停于第 91 个  ·  batch 216  ·  ViT-B/16 全 12 层更新', color='#50616d', fontsize=11)
fig.text(.07, .871, '实线：训练向后 100 步均值；浅线：逐步观测；橙色圆点：每 epoch 的固定验证面板（448 对）', color='#50616d', fontsize=10)
blue, orange, gray = '#176b91', '#c66a25', '#b0bcc8'

ax = axes[0, 0]
loss = values(rows, 'ssl_loss_sum12')
ax.plot(steps, loss, color=gray, lw=.35, alpha=.38, rasterized=True)
ax.plot(steps[window-1:], smooth(loss), color=blue, lw=1.8, label='训练 loss（12 项 CE 求和）')
ax.plot(vsteps, values(valid, 'ce_per_pair')*12, color=orange, lw=1.6, marker='o', ms=2.5,
        label='验证 loss（每项 CE × 12）')
ax.set_title('DINO 交叉熵：训练与验证', loc='left', weight='bold')
ax.set_ylabel('12 项交叉熵之和（无量纲）')
ax.legend(frameon=False, fontsize=9)

ax = axes[0, 1]
kl = values(rows, 'kl_per_pair')
ax.plot(steps, kl, color=gray, lw=.35, alpha=.28, rasterized=True)
ax.plot(steps[window-1:], smooth(kl), color=blue, lw=1.8, label='训练 KL，100 步均值')
ax.plot(vsteps, values(valid, 'kl_per_pair'), color=orange, lw=1.6, marker='o', ms=2.5, label='验证 KL')
ax.set_title('Teacher → Student 的 KL：留意泛化差距', loc='left', weight='bold')
ax.set_ylabel('每视图配对 KL（nat）')
ax.legend(frameon=False, fontsize=9)

ax = axes[1, 0]
mse = values(rows, 'reconstruction_mse')
ax.plot(steps, mse, color=gray, lw=.35, alpha=.35, rasterized=True)
ax.plot(steps[window-1:], smooth(mse), color=blue, lw=1.8, label='训练重建 MSE，100 步均值')
ax.plot(vsteps, values(valid, 'reconstruction_mse'), color=orange, lw=1.6, marker='o', ms=2.5, label='验证重建 MSE')
ax.set_yscale('log')
ax.set_title('独立 ViT 重建探针', loc='left', weight='bold')
ax.set_ylabel('像素 MSE（0–1 输入，对数轴）')
ax.legend(frameon=False, fontsize=9)

ax = axes[1, 1]
ax.plot(vsteps, values(valid, 'reconstruction_psnr'), color=orange, lw=1.8, marker='o', ms=2.5,
        label='验证重建 PSNR')
ax.set_title('验证重建图像质量', loc='left', weight='bold')
ax.set_ylabel('PSNR（dB，越高越好）')
ax.legend(frameon=False, fontsize=9)

for ax in axes.flat:
    ax.set_xlabel('优化步数')
    ax.set_xlim(0, 14135)
    ax.grid(axis='y', color='#e5e9ed', lw=.7)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#c5cdd5')
    ax.tick_params(colors='#50616d')

fig.text(.07, .067, '来源：远端 training.jsonl / validation.jsonl；训练截至 2026-12-08 10:07:41，最后验证为 step 14,040（北京时间）。', fontsize=9, color='#5e6b76')
fig.text(.07, .035, '数据无插值；横轴仅包含已运行部分。训练与验证使用不同样本/掩码；重建改善不能单独证明下游能力提升。', fontsize=9, color='#5e6b76')
for ext in ('png', 'svg'):
    fig.savefig(OUT/f'sparsh-dino-loss-step14135.{ext}', dpi=160, facecolor='white')
plt.close(fig)
summary = {'completed_steps': len(rows), 'target_steps': 23400, 'completed_epochs': 90,
           'current_epoch': 91, 'first_loss_sum12': loss[0], 'last_loss_sum12': loss[-1],
           'last100_mean_loss_sum12': float(loss[-100:].mean()),
           'last100_mean_ce_per_pair': float(values(rows, 'ce_per_pair')[-100:].mean()),
           'last100_mean_teacher_entropy': float(values(rows, 'teacher_entropy')[-100:].mean()),
           'last100_mean_kl_per_pair': float(kl[-100:].mean()),
           'last_training': rows[-1], 'first_validation': valid[0], 'last_validation': valid[-1],
           'validation_min_kl': min(valid, key=lambda x:x['kl_per_pair']),
           'smoothing': '向后 100 步算术平均，前 99 步不绘制平滑线'}
(OUT/'loss-summary-step14135.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(summary, ensure_ascii=False))
