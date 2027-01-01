"""按清单打包复核所需的小文件，避免误收原始传感器图像、预测缓存和其他项目材料。"""
from pathlib import Path
import zipfile,hashlib,re,sys
d=Path(__file__).resolve().parent
paths='''README.md RUN.md rotation.png metrics.csv results.json rotate.csv sdk_summary.json sdk_predictions.csv sdk_targets.npz selection.json trace_stats.npz replay_check.json plan.json source_files.json fetch.py gel_io.py extract.py probes.py score.py rotate.py check_weights.py sdk.py verify.py chart.py package.py audit.log extract.log fetch.log rest.log training.log score.log rotate.log sdk_run.log'''.split()
for doc in ['README.md','RUN.md']:
    for url in re.findall(r'\]\(([^)]+)\)',(d/doc).read_text()):
        assert url.startswith('https://') or url in paths,url
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
(d/'SHA256SUMS').write_text(''.join(digest(d/f)+'  '+f+'\n' for f in sorted(paths)))
output=Path(sys.argv[1]) if len(sys.argv)>1 else d.parent/'TacVerse_slip_force.zip'
with zipfile.ZipFile(output,'w') as z:
    for f in sorted(paths+['SHA256SUMS']):
        info=zipfile.ZipInfo('tacverse_slip_force/'+f,date_time=(2027,1,1,0,0,0))
        info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,(d/f).read_bytes())
with zipfile.ZipFile(output) as z:assert z.testzip() is None
print('打包完成',len(paths)+1,digest(output),output.stat().st_size)
