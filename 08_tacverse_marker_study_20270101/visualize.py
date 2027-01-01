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
    start(1130,674)
    title(.036,.927,'03  操作卷尺    /    从起始背景到目标帧的标记点位移',19,True)
    title(.036,.87,'在连续视频中独立跟踪。箭头以起始位置为原点，长度按实际像素绘制。',12)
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
        title(x/W,.80,names[j],13,True)
        if k!='ref':
            z=results[k]
            extra=np.array(z['extras'])
            if len(extra):ax.scatter(*extra.T,s=40,facecolors='none',edgecolors='#ffc62a',linewidths=1.35)
            title(x/W,.1,f"运动点 EPE {z['epe']:.2f} px    未配对候选 {len(extra)} 个",11,True)
        else:title(x/W,.1,f'可信参考点 {v.sum()} / {len(v)}',11,True)
        ax.set(xlim=(-.5,239.5),ylim=(319.5,-.5))
    title(.036,.035,'黄圈为重建中未配对的候选点，红叉为未匹配的参考点。未配对候选也可能来自图像边缘。',11)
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
