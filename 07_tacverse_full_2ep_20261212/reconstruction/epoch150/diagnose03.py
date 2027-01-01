"""对照相同模型视野的参考帧与重建结果，并测量跨块跳变。"""
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
regular,bold=[FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+k+'.ttc') for k in ['Regular','Bold']]
b,t,p,r=[np.asarray(Image.open(d+'/03.png'),dtype=int) for d in ['background','reference_current','probe_current','rgb_current']]
for im in [t,r]:
    diffs=[np.abs(np.diff(im,axis=i)).swapaxes(i,0) for i in [0,1]]
    for edge in [True,False]:
        regions=[a[(np.arange(1,len(a)+1)%16==0)==edge] for a in diffs]
        print(sum(a.sum() for a in regions)/sum(a.size for a in regions))
fig=plt.figure(figsize=(12,7),dpi=130,facecolor='#f4f6f8')
def text(x,y,s,size=12,heavy=False,c='#163148'):
    fig.text(x,y,s,fontproperties=bold if heavy else regular,fontsize=size,color=c)
text(.04,.925,'03    操作卷尺  /  黑点为什么出现重影？',19,True)
text(.04,.877,'同一位置放大对比    ·    黄框是起始黑点的位置，蓝框是接触后黑点所在的位置。',12)
for j,(im,title) in enumerate([(b,'起始背景'),(t,'真实接触帧'),(r,'重建结果'),(np.abs(r-t)*4,'绝对误差 × 4')]):
    x=.04+j*.237
    text(x,.812,title,14,True)
    ax=fig.add_axes([x,.41,.21,.389])
    ax.imshow(im.clip(0,255),interpolation='nearest')
    ax.set_xlim(92.5,188.5)
    ax.set_ylim(164.5,60.5)
    for ix,iy,co in [(143,106,'#fbd34c'),(141,128,'#21c5ff')]:
        ax.add_patch(Rectangle((ix-6,iy-6),12,12,fc='none',ec=co,lw=1.6))
    ax.axis('off')
text(.04,.332,'同一像素的绿色通道值  /  0–255',14,True)
text(.04,.254,'黄框内  (143, 106)',12,True,'#80600c')
text(.242,.254,'背景 47    →    真实 171    /    重建 129',12)
text(.61,.254,'原位置偏暗，留下点状残影。',12)
text(.04,.185,'蓝框内  (141, 128)',12,True,'#007293')
text(.242,.185,'背景 187  →    真实 7        /    重建 60',12)
text(.61,.185,'新位置偏亮，黑点变浅。',12)
text(.04,.078,'右侧误差图显示了标记点周围的残差和 16 × 16 图块边界。坐标以 240 × 320 模型视野左上角为原点。',11)
fig.savefig('dots03.png')
