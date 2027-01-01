"""导出无轨迹叠加的完整卷尺参考，视频供上下文查看，像素标注另用无损帧。"""
import sys
import subprocess
import numpy as np
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(1,str(Path.cwd()))
from dense03 import build
imgs,_=build()
a=np.load(out.parent/'review_marker_20270101_v1/frames_ref.npy',mmap_mode='r')
assert len(imgs)==1408 and np.array_equal(imgs[3:],a)
(out/'annotation').mkdir(exist_ok=True)
subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-framerate','20','-pix_fmt','rgb24',
                '-s','240x320','-i','pipe:0','-an','-c:v','libx264','-preset','slow',
                '-threads','4','-crf','17','-pix_fmt','yuv420p','-g','40','-movflags','+faststart',
                str(out/'annotation/context.mp4')],input=imgs.tobytes(),check=True)
print('完整原始帧已核对',len(imgs))
