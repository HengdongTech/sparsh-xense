"""根据模型的原尺寸输出与测得的位移绘制诊断图。"""
from pathlib import Path
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np,json
base=Path('.')
font,bold=[FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+k+'.ttc') for k in ('Regular','Bold')]
ink='#15344a'
def title(x,y,s,size=12,heavy=False,c=ink):
    fig.text(x,y,s,fontproperties=bold if heavy else font,fontsize=size,color=c)
def read(kind):
    return np.array(Image.open(base/'images'/kind/'03.png'))
def axes(x,y,w=240,h=320):
    ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    ax.axis('off')
    return ax
def load(f):return json.loads(Path(f).read_text())
def start(w,h):
    global W,H,fig
    W,H=w,h
    fig=plt.figure(figsize=(W/100,H/100),dpi=130,facecolor='#f5f7f9')
def finish(name):
    fig.savefig(base/name)
    plt.close(fig)
order=['ref','base','cnn','clip','float','cond','rgb','lowclip','lowfloat']
names=['真实接触帧','第 150 轮原模型','卷积细化','截断差分','浮点差分','带背景的 RGB','直接 RGB','低学习率截断差分','低学习率浮点差分']
if all((base/'images'/k/'03.png').exists() for k in order):
    start(840,1300)
    title(.046,.957,'03  操作卷尺    /    同一帧的重建对照',20,True)
    title(.046,.927,'同一视野，未做增强。分数按当前帧的 RGB 像素计算。',12)
    for j,(k,name) in enumerate(zip(order,names)):
        x=36+j%3*264;y=140+390*(j//3)
        arr=read(k)
        axes(x,y).imshow(arr,interpolation='none')
        title(x/W,1-(y-12)/H,name,12,True)
        if j:
            err=abs(arr.astype(float)-read('ref'))
            psnr=-10*np.log10(np.mean(err**2)/255**2)
            title(x/W,1-(y+22+320)/H,f'{psnr:.2f} dB     MAE  {err.mean():.2f}',11,False,'#126758')
    finish('reconstruction03.png')
if Path('dense.json').exists():
    results=load('dense.json')
    start(1130,770)
    title(.036,.937,'03  操作卷尺    /    从起始背景到目标帧的标记点位移',19,True)
    title(.036,.887,'箭头从起始位置指向最后一帧的黑点位置。下方计数只针对最后一帧。',12)
    for j,k in enumerate(['ref','base','cnn']):
        x=40+j*367
        arr=np.load('dense_base.npy' if k=='ref' else 'dense_'+k+'.npy')
        ax=axes(x,154,316,421)
        ax.imshow(read(k),interpolation='none')
        b=arr[:,:2];v=arr[:,4]>0
        p,w=(arr[:,2:4],v) if k=='ref' else (arr[:,5:7],arr[:,7]>0)
        m=v&w
        U=p[m]-b[m]
        ax.quiver(b[m,0],b[m,1],U[:,0],U[:,1],angles='xy',scale_units='xy',scale=1,width=.0048,headwidth=3.7,headlength=4.2,color='#123446' if k=='ref' else '#005d62')
        ax.scatter(*b[v&~w].T,marker='x',s=32,lw=1.6,c='#c43931')
        title(x/W,.824,names[j],13,True)
        if k!='ref':
            z=results[k]
            extra=np.array(z['extras'])
            if len(extra):ax.scatter(*extra.T,s=40,facecolors='none',edgecolors='#ffc62a',linewidths=1.35)
            # 黄圈从重建侧全部检测中计数，EPE 仅使用两侧均有效的运动点。
            paired=int(w.sum())
            detected=paired+len(extra)
            title(x/W,.211,f"未配对 {len(extra)} 个  /  检测到 {detected} 个（{z['extra']:.2f}%）",11,True)
            title(x/W,.169,f"已配对 {paired} 个    ·    EPE {z['epe']:.2f} px（{z['matched']} 点）",11)
        else:
            title(x/W,.211,f'可信参考点 {v.sum()} 个  /  起始点 {len(v)} 个',11,True)
            title(x/W,.169,'EPE 衡量已配对运动点的平均位移误差。',11)
        ax.set(xlim=(-.5,239.5),ylim=(319.5,-.5))
    title(.036,.097,'黄圈',12,True,'#905d00')
    title(.098,.097,'重建图中检测到的疑似黑点，未能对应到起始编号。残影、强形变或新进入视野的点都可能产生黄圈。',11)
    title(.036,.046,'红叉',12,True,'#b92f28')
    title(.098,.046,'有可信参考轨迹，但在重建图中未找到对应点。两种方法都漏掉了同一个运动点。',11)
    finish('motion03.png')
start(1120,1130)
title(.034,.954,'卷积细化前后   /   8 组触觉重建',20,True)
title(.034,.923,'每组左侧为原模型，右侧为卷积细化。图下标注当前帧的 RGB PSNR。',12)
cases=['整理笔套装','插入定位销','操作卷尺','拆卸线束','整理笔和便签','辣椒','零食饮料补货','擦拭手机']
for i in range(8):
    x=39+i%2*540;y=117+i//2*253
    def frame(k):
        return np.asarray(Image.open(base/'images'/k/f'{i+1:02d}.png'))
    title(x/W,1-(y+33)/H,'%02d'%(i+1),19,True,'#126758')
    title(x/W,1-(y+65)/H,cases[i],12,True)
    for j,k in enumerate(['base','cnn']):
        a=frame(k);rx=x+132+j*190
        axes(rx,y,162,216).imshow(a,interpolation='bilinear')
        psnr=-10*np.log10(np.mean((a.astype(float)-frame('ref'))**2)/255**2)
        title(rx/W,1-(y+234)/H,('原模型  ' if not j else '细化后  ')+f'{psnr:.2f} dB',10,False,ink if not j else '#126758')
finish('eight.png')
