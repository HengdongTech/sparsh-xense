"""收集便携复核文件，服务端大型缓存及传输暂存文件不进 ZIP。"""
from pathlib import Path
import hashlib
import json
import zipfile
import re
import sys
root=Path(__file__).resolve().parent
dest=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'TacVerse_eval_v2.zip'
names=[]
for folder in [root,root/'fresh',root/'annotation']:
    for p in folder.iterdir():
        if p.is_file() and p.name not in {'compare.json','head_predictions.npz','lk_tracks.npz','SHA256SUMS'} and p.suffix in {
            '.md','.csv','.json','.py','.npz','.pt','.sh','.html','.cjs','.js','.css','.mp4','.png','.log'}:
            names.append(p.relative_to(root))
for md in [root/'README.md',root/'RUN.md',root/'annotation/README.md']:
    for link in re.findall(r'\]\(([^)]+)\)',md.read_text()):
        assert (md.parent/link).resolve().relative_to(root) in names,link
required=['fresh/endpoints.npz','endpoints.npz','case71.html','head_best.pt','annotation/frames.js','annotation/context.mp4']
assert all(Path(name) in names for name in required)
lines=[hashlib.sha256((root/p).read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in sorted(names)]
(root/'SHA256SUMS').write_text(''.join(lines))
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(names+[Path('SHA256SUMS')]):
        info=zipfile.ZipInfo('tacverse_eval_v2/'+str(p),date_time=(2027,1,1,0,0,0))
        info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,(root/p).read_bytes())
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
print('压缩包复核通过',len(z.namelist()),'项',dest.stat().st_size,'字节')
