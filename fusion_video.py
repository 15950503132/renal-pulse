"""Render fused evidence. Cyan represents a VIP prediction even in rejected windows."""
from functools import lru_cache
import os
from pathlib import Path
import json
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from detector import STATUS,FPS
from pipeline import encode,GOLD
from vip_frames import video,CACHE

CYAN=(235,214,35)


@lru_cache(None)
def strip(label,sec):
    im=Image.new('RGB',(640,62),'#112831')
    draw=ImageDraw.Draw(im)
    font=ImageFont.truetype(str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/msyh.ttc'),15)
    tag={4:'4 秒探索',6:'6 秒分析',0:'未判读'}[sec]
    draw.text((12,5),tag+'   /   '+STATUS[label],font=font,fill='white')
    draw.text((12,33),'青色  VIP 静脉预测',font=font,fill='#48e9e3')
    draw.text((205,33),'黄圈  周期运动',font=font,fill='#ffcf4f')
    draw.text((417,33),'仅限研究 · 不可用于手术决策',font=font,fill='#e0e8e8')
    return cv.cvtColor(np.array(im),cv.COLOR_RGB2BGR)


def render(dest,cache):
    data=json.loads((dest/'metrics.json').read_text(encoding='utf8'))
    c,rows=data['config'],data['windows']
    src=Path(c['source'])
    with np.load(cache) as pack:
        prob=pack['prob']
        meta=json.loads(str(pack['meta']))
    if src.stat().st_mtime_ns!=c['mtime'] or any(meta[key]!=c[key] for key in meta):
        raise ValueError('Source or cache changed')
    height=prob.shape[1]*2
    path=dest/'review.mp4'
    if path.is_file():
        return
    temp=dest/'review.part.mp4'
    with encode(temp,(640,height+62)) as send:
        for i,frame in enumerate(video(src,c['start'],c['duration'])):
            idx=i//(2*FPS)-1
            row=rows[idx] if 0<=idx<len(rows) else dict(seconds=0,status='edge',spots=[])
            status,secs=row['status'],row['seconds']
            out=np.vstack((frame,strip(status,secs)))
            binary=cv.resize((prob[i]>=128).astype(np.uint8),(640,height),interpolation=cv.INTER_NEAREST)
            on=binary.astype(bool)
            out[:height][on]=.74*frame[on]+.26*np.array(CYAN)
            contours,_=cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
            cv.drawContours(out,contours,-1,CYAN,1,cv.LINE_AA)
            for spot in row['spots']:
                point=spot['xy'][i-round(row['t']*FPS)+len(spot['xy'])//2]
                cv.circle(out,tuple(np.rint(point).astype(int)),spot['radius'],GOLD,2,cv.LINE_AA)
            cv.putText(out,f"{c['start']+i/FPS:.2f} s",(528,height+21),0,.48,(230,230,230),1,cv.LINE_AA)
            send(out)
    if i+1!=len(prob):
        raise ValueError('Output duration mismatch')
    temp.replace(path)
    print(dest.name,'rendered',flush=True)


if __name__=='__main__':
    cv.setNumThreads(3)
    for p in sorted((Path(__file__).resolve().parent/'fusion_results').glob('*/metrics.json')):
        render(p.parent,CACHE/(p.parent.name+'.npz'))
