"""绘制六个批次轮换的线性探针结果，不改变任何评分。"""
import csv
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
d=Path(__file__).resolve().parent
with (d/'rotate.csv').open() as f:
    rows=list(csv.DictReader(f))
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
ink='#163246';muted='#506875'
pal=['#235e8b','#bf5226']
fig=plt.figure(figsize=(11.6,5.4),dpi=145,facecolor='#f7fafb')
def label(x,y,text,size=11,heavy=False,c=ink):
    fig.text(x,y,text,fontproperties=bold if heavy else font,fontsize=size,color=c)
label(.044,.902,'GelSight Mini   /   六次轮换检验',19,True)
label(.044,.832,'相同的线性读出方法，每次留出一个完整采集批次。每组颜色对应同一个编码器。',11,False,muted)
label(.045,.733,'当前滑移识别   ·   F1 越高越好',13,True)
label(.525,.733,'三维力向量平均误差   ·   越低越好（N）',13,True)
for i,(metric,limits) in enumerate([('f1',(0,1.05)),('vector',(0,1.05))]):
    ax=fig.add_axes([.065+i*.485,.29,.402,.385])
    ax.set_facecolor('#f7fafb')
    ax.set_ylim(*limits)
    ax.set_xlim(.4,6.6)
    ax.tick_params(length=0,labelsize=10,colors=muted,pad=5)
    ax.set_xticks(np.arange(1,7),[f'批次 {n}' for n in range(1,7)],fontproperties=font)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.grid(axis='y',color='#dfe7ea',lw=.9)
    ax.set_axisbelow(True)
    for j,name in enumerate(['initial','teacher']):
        y=np.array([float(r[metric]) for r in rows if r['name']==name])
        bars=ax.bar(np.arange(1,7)+(j-.5)*.37,y,width=.34,color=pal[j],zorder=2)
        for b in [bars[0]]:
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+.018,f'{b.get_height():.2f}',ha='center',fontsize=9,color=pal[j])
for i,s in enumerate(['训练前 Sparsh','第 150 轮 Teacher']):
    x=.065+i*.21
    fig.patches.append(plt.Rectangle((x,.158),.015,.032,transform=fig.transFigure,fc=pal[i]))
    label(x+.021,.158,s,11,True,pal[i])
label(.045,.064,'补充分析使用 4 批训练、1 批验证、1 批测试。主测试另用第 5、6 批联合留出，数值见报告。',10,False,muted)
fig.savefig(d/'rotation.png',metadata={'Title':'GelSight Mini 六批轮换'})
