"""生成便于检查的汇总指标和逐点误差表。"""
from pathlib import Path
import csv
import json
import numpy as np
from verify import read,root

def export():
    groups=[(tag,read(tag+'_scores.json')['all']) for tag in ('val','test','diag')]
    groups.append(('fresh',read('fresh/summary.json')['methods']))
    names={'base':'第150轮原模型','cnn':'原模型加CNN','clip':'截断差分','float':'浮点差分',
           'cond':'RGB加背景条件','rgb':'直接RGB','lowclip':'低学习率截断差分','lowfloat':'低学习率浮点差分'}
    with (root/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['分组','方案','代码','样本数','有效参考','参考运动点','匹配运动点','漏检数','运动点漏检率%','未配对候选数','检测候选数',
                   '未配对候选比例%','自身EPE_px','中位数_px','P95_px','角度误差_度','角度样本数','静止漂移_px','静止虚动率%',
                   'PSNR_dB','运动窗口MAE','运动窗口PSNR_dB','图块边界比','参考边界比','小位移参考','小位移匹配','小位移EPE_px',
                   '大位移参考','大位移匹配','大位移EPE_px'])
        for tag,d in groups:
            for k,s in d.items():
                w.writerow([tag,names[k],k,s['n'],s['valid'],s['moving'],s['matched'],s['moving']-s['matched'],
                            *[s[j] for j in ('miss_move','total_extra','total_n_det','extra','epe','p50','p95','angle','n_angle',
                                            'static','false_motion','psnr','roi_mae','roi_psnr','seam','seam_ref')],*s['small'],*s['large']])
    with (root/'points.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['批次','样本索引','背景点号','参考位移_px','原模型EPE_px','CNN_EPE_px','低学习率浮点差分EPE_px','直接位移头EPE_px'])
        for tag,file in [('test','test_paired.npz'),('fresh','fresh/points.npz')]:
            a=np.load(root/file)['rows']
            for row in a:
                w.writerow([tag,int(row[0]),int(row[1]),*[v if np.isfinite(v) else None for v in row[2:]],
                           *([None] if len(row)==6 else [])])
    with (root/'paired.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['批次','比较口径','对照方案','同点数','原模型EPE_px','对照EPE_px','对照减原模型_px','95%下限','95%上限','有数据序列','对照胜出序列'])
        for tag,r in [('test',read('paired.json')['test']),('fresh',read('fresh/summary.json'))]:
            for key,values in r['pairs'].items():
                for k,v in values.items():
                    w.writerow([tag,key,k,v['n'],v['base'],v['other'],v['delta'],*(v['ci95'] or [None,None]),v['episodes'],v['other_wins']])

if __name__=='__main__':
    export()
