"""Small U-Net trained locally on disjoint ATLAS videos. Foreground is class 1."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import cv2 as cv

BASE=Path(__file__).resolve().parent/'instrument_model'
SIZE=(256,144)


def pair(inp,out):
    return nn.Sequential(nn.Conv2d(inp,out,3,padding=1,bias=False),nn.BatchNorm2d(out),nn.ReLU(True),
                         nn.Conv2d(out,out,3,padding=1,bias=False),nn.BatchNorm2d(out),nn.ReLU(True))


class InstrumentNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList(pair(i,o) for i,o in [(3,16),(16,32),(32,48),(48,80),(80,128)])
        self.dec=nn.ModuleList(pair(i,o) for i,o in [(128+80,80),(80+48,48),(48+32,32),(32+16,16)])
        self.out=nn.Conv2d(16,1,1)

    def forward(self,x):
        skips=[]
        for i,block in enumerate(self.enc):
            x=block(F.max_pool2d(x,2) if i else x)
            skips.append(x)
        for block,skip in zip(self.dec,skips[-2::-1]):
            x=block(torch.cat([F.interpolate(x,scale_factor=2,mode='nearest'),skip],dim=1))
        return self.out(x)


class Instruments:
    def __init__(self,device=None,weights=BASE/'best.pt'):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.net=InstrumentNet()
        self.net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        self.net.eval().to(self.device,memory_format=torch.channels_last)

    @torch.inference_mode()
    def __call__(self,frames):
        frames=np.stack([cv.resize(x,SIZE,interpolation=cv.INTER_AREA) for x in frames])
        batch=torch.as_tensor(frames,device=self.device).permute(0,3,1,2).float()/127.5-1
        with torch.cuda.amp.autocast(enabled=self.device=='cuda'):
            score=self.net(batch).float().sigmoid()
        return (score[:,0]*255).round().byte().cpu().numpy()
