"""按训练步数汇总 TacVerse 重建验证日志，复核最终轮的独立推理。"""
import csv
import hashlib
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

log = Path('../results/validation.jsonl')
assert hashlib.sha256(log.read_bytes()).hexdigest() == '0c94155b968cc34681e0661e9854b3d5ba1f7a7e594c08f2f9b5eb2a07fcb5b5'
data = [json.loads(line) for line in log.read_text().splitlines()]
assert [r['step'] for r in data] == [1860*i for i in range(151)]
assert all(r['samples']==448 and abs(-10*math.log10(r['reconstruction_mse'])-r['reconstruction_psnr'])<1e-10 for r in data)
retest=json.loads(Path('retest.json').read_text())
assert retest['validation']['mse']==data[-1]['reconstruction_mse']
assert retest['test8']['mse']==retest['test8_original_mse']
assert len(set(retest['val_slots']))==448 and set(retest['slots']).isdisjoint(retest['val_slots'])
mse=np.array([r['reconstruction_mse'] for r in data])
psnr=-10*np.log10(mse)
ts=np.arange(50,151,10)
with open('epochs.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f, lineterminator='\n')
    w.writerow(['轮次','训练步数','验证样本对数','六通道 MSE','PSNR (dB)','比前10轮增加 (dB)','比第50轮 MSE 降低 (%)','来源'])
    for e in ts:
        w.writerow([e,data[e]['step'],448,mse[e],psnr[e],(psnr[e]-psnr[e-10] if e>50 else ''),100*(1-mse[e]/mse[50]),'训练验证日志及本次复测' if e==150 else '训练验证日志'])

regular,bold=[FontProperties(fname=f'/usr/share/fonts/opentype/noto/NotoSansCJK-{s}.ttc') for s in ('Regular','Bold')]
ink='#142f44'
teal='#007669'
fig, ax = plt.subplots(figsize=(12.6,6.5),dpi=140)
fig.subplots_adjust(left=.092,right=.952,top=.765,bottom=.18)
def txt(x,y,s,size=11,weight=False,c=ink):
    fig.text(x,y,s,color=c,fontproperties=bold if weight else regular,fontsize=size)
txt(.046,.90,'TacVerse 触觉重建  /  第 50 至 150 轮',21,True)
txt(.046,.831,'固定验证集  ·  448 组帧对     /     Teacher + DecoderImage     /     六通道背景差分图',12)
txt(.695,.90,'+0.839 dB     MSE 降低 17.57%',15,True,teal)
ax.set(xlim=(47,153),ylim=(40.045,41.32),xticks=ts,yticks=np.arange(40.2,41.3,.2))
ax.grid(axis='y',color='#e3ebee',lw=.85)
ax.tick_params(length=0,pad=8,colors=ink,labelsize=11)
ax.set_ylabel('PSNR (dB)',labelpad=14,color=ink,size=11)
for spine in ax.spines.values(): spine.set_visible(False)
ax.plot(range(50,151),psnr[50:],color='#99adbd',lw=1.5,label='每轮验证')
ax.plot(ts,psnr[ts],color=teal,marker='o',mec='white',ms=8,lw=2.3,label='每 10 轮采样')
ax.scatter(150,psnr[150],s=160,facecolors='none',edgecolors=teal,lw=1.4,zorder=5)
for e in ts:
    ax.annotate(f'{psnr[e]:.3f}',(e,psnr[e]),xytext=(0,11),textcoords='offset points',ha='center',color=teal,size=10,weight='bold')
ax.annotate('第 69 轮回落至 40.136 dB',(69,psnr[69]),xytext=(77,40.13),va='center',color=ink,fontsize=11,fontproperties=regular,arrowprops={'arrowstyle':'-','color':ink})
ax.legend(loc='upper left',prop=regular,ncol=2,frameon=False,labelcolor=ink)
txt(.046,.048,'横轴为训练轮次。第 150 轮已在 RTX 4090 上复测，数值与原日志一致。其余点取自训练时的验证日志。',10,False,'#415967')
fig.savefig('epochs.png')
