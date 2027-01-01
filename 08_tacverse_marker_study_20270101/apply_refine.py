"""单独加载训练好的卷积细化头。输入为第 150 轮探针加回背景后的 RGB 图。"""
from pathlib import Path
import argparse
import hashlib
import torch
from torch import nn
import numpy as np
from PIL import Image

class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GELU(),
                               nn.Conv2d(16,16,3,padding=1),nn.GELU(),nn.Conv2d(16,3,3,padding=1))
    def forward(self,x):
        return (x+self.net(x-.5)).clamp(0,1)

def load_model():
    ckpt=Path(__file__).resolve().parent/'cnn_best.pt'
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest()=='077d8ce3ab99baca30a20310bea7bdea065dbabdb928916b57c94979eea41d46'
    weights=torch.load(ckpt,map_location='cpu',weights_only=True)
    assert weights['source']=='base'
    model=Refine()
    model.load_state_dict(weights['state'])
    return model.eval()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='对第 150 轮的 RGB 重建图执行可选细化。')
    parser.add_argument('src',type=Path)
    parser.add_argument('dst',type=Path)
    args=parser.parse_args()
    if args.dst.exists():parser.error('输出文件已存在，请指定新文件。')
    frame=np.asarray(Image.open(args.src).convert('RGB'))
    if frame.shape!=(320,240,3):parser.error('输入应为宽 240、高 320 的 RGB 重建图。')
    x=torch.tensor(frame,dtype=torch.float32).permute(2,0,1)[None]/255
    with torch.inference_mode():
        result=load_model()(x)[0].permute(1,2,0).mul(255).round().byte().numpy()
    Image.fromarray(result).save(args.dst)
