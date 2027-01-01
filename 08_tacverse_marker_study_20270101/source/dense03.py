"""对 03 卷尺整段逐帧跟踪，核查稀疏时间锚点是否改变重影与位移结论。"""
from models import *
from markers import *
from read_head_view_batch import preprocess_official_43 as prep,compute_diff
import av
import concurrent.futures as cf
cv2.setNumThreads(1)
def build():
    original=json.loads((root/'recon_test_ep150_20270101/results.json').read_text())['samples'][2]
    time0=original['times']['background']
    last=original['frame']
    fps=last/(original['times']['current']-time0)
    path=root.parent/'TacVerse-full'/original['video']
    imgs=[];diff=[]
    with av.open(str(path)) as c:
        stream=c.streams.video[0]
        c.seek(max(0,int((time0-.1)/float(stream.time_base))),stream=stream,backward=True)
        for frame in c.decode(stream):
            if frame.pts is None:continue
            k=round((float(frame.pts*stream.time_base)-time0)*fps)
            if k<0:continue
            assert k==len(imgs)
            rgb=frame.to_ndarray(format='rgb24')
            if k==0:bg=rgb
            imgs.append(prep(rgb))
            diff.append(prep(compute_diff(rgb,bg,offset=.5)))
            if k==last:break
    assert len(imgs)==last+1
    arr=np.stack(imgs);d=np.stack(diff)
    assert np.array_equal(arr[-1],getframes('diag',2)[1])
    assert np.array_equal(d[-1],cache[original['slot'],:3].transpose(1,2,0))
    return arr,d
def calc(name,seq):
    t=track(b,seq)
    p,v,err,d,c,j=t
    print(name,'匹配',sum(v),'候选',len(d),flush=True)
    return t
if __name__=='__main__':
    imgs,d=build()
    b,_=detect(imgs[0])
    print('原始序列解码完成',len(imgs),flush=True)
    ref=calc('ref',imgs[3:])
    ref[1][:] &= (ref[2]<=6)
    while not Path('done.eval').exists():time.sleep(2)
    import experiment as E
    E.enc,E.base=load()
    E.nets={k:E.loadprobe(k) for k in ('clip','float','rgb','cond')}
    E.cnn=Refine().cuda().eval()
    E.cnn.load_state_dict(torch.load('cnn_best.pt',weights_only=True)['state'])
    E.winner=E.read('selected.json')['winner']
    modes=['base','clip','float','rgb','cond','cnn']
    predictions={k:[] for k in modes}
    with torch.no_grad():
        for i in range(3,len(d),32):
            x=torch.tensor(np.concatenate([d[i:i+32],d[i-3:min(i+32,len(d))-3]],3),device='cuda').permute(0,3,1,2).contiguous().float()/255
            assert tuple(x.shape[1:])==(6,320,240)
            f=features(E.enc,x)
            bg=torch.tensor(imgs[0],device='cuda').permute(2,0,1)[None].float().repeat(len(x),2,1,1)/255
            for k in modes:predictions[k].append(rgb8(E.predict(k,f,bg)))
    print('整段推理结束',flush=True)
    res={}
    with cf.ThreadPoolExecutor(4) as pool:
        jobs={k:pool.submit(calc,k,np.concatenate(predictions[k])) for k in modes}
        for k,job in jobs.items():
            out=job.result()
            row=score(b,ref,out,.5)
            res[k]=summarize([row])
            res[k]['extras']=out[3][~np.isin(np.arange(len(out[3])),out[5])].round(2).tolist()
            np.save('dense_'+k+'.npy',np.column_stack([b,ref[0],ref[1],out[0],out[1]]))
            print(k,res[k]['epe'],res[k]['miss_move'],flush=True)
    Path('dense.json').write_text(json.dumps(res))
