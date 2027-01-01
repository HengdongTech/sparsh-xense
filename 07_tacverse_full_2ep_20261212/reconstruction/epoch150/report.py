"""汇总测试样本，核对 PNG 并绘制同尺度对照图。"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

rows = json.loads(Path('results.json').read_text())['samples']
names = ['整理笔套装','插入定位销','操作卷尺','拆卸线束','整理笔和便签','辣椒','零食饮料补货','擦拭手机']
regular, bold = [FontProperties(fname=f'/usr/share/fonts/opentype/noto/NotoSansCJK-{s}.ttc') for s in ('Regular','Bold')]
def read(folder,i):
    a = np.array(Image.open(f'{folder}/{i+1:02}.png'))
    assert a.shape == (320,240,3)
    return a
assert len(rows) == 8
for t in ['current']:
    for i, row in enumerate(rows):
        ref = read('reference_'+t,i)
        pred = read('rgb_'+t,i)
        base = read('background',i)
        probe = read('probe_'+t,i)
        assert np.max(np.abs(np.clip(base.astype(int)+probe-127,0,255)-pred))<=1
        err = np.abs(ref.astype(float)-pred)
        assert abs(err.mean()-row[t]['rgb_mae']) < 1e-6
        assert abs(-10*np.log10((err**2).mean()/255**2)-row[t]['rgb_psnr_db']) < 1e-6
    print(t, np.mean([row[t]['rgb_psnr_db'] for row in rows]), np.mean([row[t]['rgb_mae'] for row in rows]))

def label(x,y,s,sz,b=False,c='#142e3e'):
    fig.text(x/W,1-y/H,s,va='center',fontproperties=bold if b else regular,fontsize=sz*0.72,color=c)
def show(a,x,y,w=240):
    h=w*4/3
    ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    ax.imshow(a,interpolation='none')
    ax.set_axis_off()
W,H = 1072,880
fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor='#f4f6f8')
label(32,38,'触觉图像重建',30,True)
label(610,40,'TacVerse    /    Sparsh DINO    /    Epoch 150    /    RGB',17,True,'#306775')
for i,r in enumerate(rows):
    x=32+i%4*256
    y=80+i//4*392
    show(read('rgb_current',i),x,y)
    label(x,y+342,f'{i+1:02}   {names[i]}',18,True)
    label(x+153,y+342,f"{r['current']['rgb_psnr_db']:.2f} dB",16,False,'#306775')
fig.savefig('overview.png')
plt.close(fig)
W,H=1220,2850
fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor='#f4f6f8')
label(30,39,'触觉图像重建对照',30,True)
label(680,41,'TacVerse   /   Sparsh DINO   /   Epoch 150   /   测试集当前帧',17,True,'#306775')
for j,s in enumerate(['参考帧','Probe 差分输出','还原 RGB','绝对误差 × 5']):
    label(190+252*j,92,s,20,True)
for i,r in enumerate(rows):
    y=120+339*i
    label(30,y+50,f'{i+1:02}   '+('XTac' if i<4 else 'TacCap'),18,True,'#306775')
    label(30,y+90,names[i],20,True)
    label(30,y+146,f"序列 {r['episode']}",17)
    label(30,y+178,f"帧 {r['frame']}",17)
    label(30,y+252,f"{r['current']['rgb_psnr_db']:.2f} dB",20,True)
    a,b,c=[read(s+'_current',i) for s in ['reference','probe','rgb']]
    for j,im in enumerate([a,b,c,np.clip(5*np.abs(c.astype(int)-a),0,255).astype('uint8')]):
        show(im,190+252*j,y)
fig.savefig('comparison.png')
