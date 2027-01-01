"""由卷尺样本的连续跟踪数据复核异常点并画出末帧配对。"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

root = Path(__file__).resolve().parent
stats = json.loads((root / 'dense.json').read_text())
base, cnn = [np.load(root / f'dense_{k}.npy') for k in ('base', 'cnn')]
assert np.array_equal(base[:, :5], cnn[:, :5])
motion = np.linalg.norm(base[:, 2:4] - base[:, :2], axis=1) > .5
keep = motion & (base[:, 4] > 0) & (base[:, 7] > 0) & (cnn[:, 7] > 0)
errors = np.stack([np.linalg.norm(a[:, 5:7] - a[:, 2:4], axis=1) for a in (base, cnn)])
i = np.flatnonzero(keep)[np.argmax(errors[1, keep])]
assert i == 71 and keep.sum() == 91
print('起点、参考终点', base[i, :4], '两条路径的端点误差', errors[:, i])
print('正式均值', errors[:, keep].mean(axis=1), '中位数', np.median(errors[:, keep], axis=1))
print('其余点均值', errors[:, keep & (np.arange(len(base)) != i)].mean(axis=1))
print('误差下降点数', (errors[1, keep] < errors[0, keep]).sum())

normal, bold = [FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+s+'.ttc')
                for s in ('Regular', 'Bold')]
fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), dpi=150, facecolor='#f6f8fa')
fig.subplots_adjust(top=.75, bottom=.18, left=.09, right=.96, wspace=.24)
ink, teal, orange = '#163148', '#006d70', '#ad5500'
ref = base[i, 2:4]
fig.text(.048, .90, '卷尺样本  /  同一个起始编号，末帧选中了不同的候选点', fontproperties=bold, fontsize=17, color=ink)
fig.text(.048, .83, '蓝绿色实心点为选中点，橙色空心圈为未配对候选，黑色十字为参考终点。两图均为局部坐标。', fontproperties=normal, fontsize=11, color=ink)
for j, (ax, name, k, a) in enumerate(zip(axes, ['原模型', 'CNN 细化'], ['base', 'cnn'], [base, cnn])):
    selected = a[i, 5:7]
    # 对照另一条路径选中的位置，找出本路径最近的未配对候选，仅用于事后诊断。
    candidates = np.asarray(stats[k]['extras'])
    dist = np.linalg.norm(candidates - (base if j else cnn)[i, 5:7], axis=1)
    other = candidates[np.argmin(dist)]
    print(name, '选中', selected, '未配对', other, '未配对点距参考', np.linalg.norm(other-ref))
    ax.set(xlim=(85, 111), ylim=(226, 202), xticks=[86,90,94,98,102,106,110], yticks=[204,208,212,216,220,224])
    ax.tick_params(labelsize=9, colors=ink, length=0, pad=6)
    ax.grid(color='#e7ebef')
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_title(f'{name}    EPE {errors[j, i]:.3f} px', fontproperties=bold, color=ink, fontsize=12, loc='left', pad=9)
    ax.plot(*np.stack([selected,ref]).T, color=teal, linewidth=1.8, linestyle='--', zorder=2)
    ax.scatter(*other, edgecolors=orange, facecolors='none', linewidths=2, s=78, zorder=4)
    ax.scatter(*selected, color=teal, s=52, zorder=4)
    ax.scatter(*ref, marker='+', color='black', s=88, linewidths=1.8, zorder=5)
    for xy, text, color in [(selected,'选中',teal),(other,'未配对',orange)]:
        ax.text(xy[0]+1,xy[1]-.65,f'{text}  ({xy[0]:.2f}, {xy[1]:.2f})',fontproperties=normal,fontsize=10,color=color)
    ax.text(ref[0]+1,ref[1]+1.25,'参考  (93.59, 222.16)',fontproperties=normal,fontsize=10,color=ink)
fig.text(.048,.055,'单位为像素，横轴 x 向右、纵轴 y 向下。虚线连接选中点与参考终点，表示误差距离。',fontproperties=normal,fontsize=10,color=ink)
fig.savefig(root / 'endpoint03.png')
