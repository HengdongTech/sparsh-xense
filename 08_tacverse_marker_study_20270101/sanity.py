from pathlib import Path
import numpy as np,json,cv2
from PIL import Image
from source.markers import *
path=Path('images')
checks=[]; all8=[]
for i in range(1,9):
    bg,ref,recon=[np.asarray(Image.open(path/d/f'{i:02d}.png')) for d in ['bg','ref','base']]
    b,_=detect(bg)
    for dx,dy in [(2,-3),(-4,2),(1.5,3.25)]:
        # 使用已知像素位移校验测量流程。
        trans=cv2.warpAffine(bg,np.float32([[1,0,dx],[0,1,dy]]),(240,320),borderMode=cv2.BORDER_REPLICATE)
        p,ok,*_=track(b,[trans])
        inside=(b[:,0]>10)&(b[:,0]<230)&(b[:,1]>10)&(b[:,1]<310)
        err=np.linalg.norm((p-b)-[dx,dy],axis=1)
        checks.append(dict(i=i,dx=dx,dy=dy,count=int(inside.sum()),miss=int((inside&~ok).sum()),errors=err[inside&ok].tolist()))
    t=track(b,[ref]); r=track(b,[recon])
    a=score(b,t,r,.5)
    all8.append(a)
    print(i,summarize([a]))
e=[v for row in checks for v in row['errors']]
print('平移',len(e),sum(r['miss'] for r in checks),np.mean(e),np.percentile(e,95))
Path('calibration.json').write_text(json.dumps(checks))
