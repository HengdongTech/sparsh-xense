"""仅下载公开的 GelSight Mini 数据分片，按固定版本和 LFS 摘要核验。"""
import concurrent.futures,hashlib,json,sys,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
repo='facebook/gelsight-force-estimation'
rev='136db55485b6501605b1d2648ce0fe44740e302e'
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def load_index():
    p=ROOT/'source_files.json'
    if p.exists():
        return json.loads(p.read_text())
    items=json.loads(subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','30',
        f'https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=true']))
    out={v['path']:dict(size=v['size'],sha256=v['lfs']['oid']) for v in items
         if v['type']=='file' and Path(v['path']).name.startswith('dataset_') and v['path'].endswith('.pkl')}
    assert len(out)>20 and all(len(v['sha256'])==64 for v in out.values())
    p.write_text(json.dumps(out,indent=2))
    return out
def get(name):
    dest=ROOT/'gel'/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    item=files[name]
    if dest.exists() and digest(dest)==item['sha256']:
        return
    t=time.perf_counter()
    tmp=dest.with_suffix('.partial')
    for n in range(3):
        status=subprocess.run(['curl','-fsSL','--connect-timeout','15','--max-time','210',
            f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}?download=true','-o',str(tmp)])
        if status.returncode==0 and tmp.stat().st_size==item['size'] and digest(tmp)==item['sha256']:
            tmp.replace(dest)
            print('已核验',name,item['size'],round(time.perf_counter()-t,1),flush=True)
            return
        time.sleep(n+1)
    raise RuntimeError(name)
if __name__=='__main__':
    files=load_index()
    paths=[name for name in files if name.endswith(('slip_forces.pkl','_00.pkl'))]
    paths.sort(key=lambda k:('slip_forces' not in k,'sphere' not in k,k))
    if '--rest' in sys.argv:
        paths=[name for name in files if name not in paths]
    print('分片',len(paths),'大小',sum(files[p]['size'] for p in paths),flush=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(get,paths))
    print('下载完成')
