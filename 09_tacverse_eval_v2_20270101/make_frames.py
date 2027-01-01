"""对逐帧 RGB 原始像素做哈希校验，然后生成离线标注页数据。"""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image
from markers import detect
out=Path(__file__).resolve().parent
with np.load(out/'frames.npz') as data:
    a=np.cumsum(np.concatenate([data['first'][None],data['diffs']]),axis=0,dtype=np.uint8)
    assert hashlib.sha256(a).hexdigest()==str(data['sha'])
assert len(a)==20
bg=np.array(Image.open(out/'annotation'/'start.png').convert('RGB'))
np.testing.assert_allclose(detect(bg)[0][71],[90.09,184.05],atol=.01)
rows=[]
for frame,im in [(0,bg),*enumerate(a,1388)]:
    buf=BytesIO()
    Image.fromarray(im).save(buf,format='PNG')
    rows.append(dict(frame=frame,src='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()))
(out/'annotation'/'frames.js').write_text('window.FRAMES = '+json.dumps(rows)+';\n')
