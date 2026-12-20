"""Unmodified video, no added motion. Motion fields are computed before any label matching."""
from pathlib import Path
import cv2 as cv
import numpy as np
import json,hashlib
from vip_frames import ATLAS,HERE,video
from public_run import CLIPS,ROOT,MD5
from hybrid import Hybrid

OUT=HERE/'v7_results'
CACHE=HERE/'v7_cache'
def load(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')

def renal():
    for name,pmc,t,duration,label in CLIPS:
        p=ROOT/'sources'/(pmc+'.mp4')
        assert hashlib.md5(p.read_bytes()).hexdigest()==MD5[pmc]
        yield name,p,t,duration,label,pmc
    for name,pmc,label in [('robot','11551323','机器人肾手术教学'),('hand','6397929','肾手术教学')]:
        c=load(HERE/'fusion_results'/name/'metrics.json')['config']
        yield name,Path(c['source']),c['start'],c['duration'],label,pmc

def cache(engine,name,p,start,duration,title,pmc):
    folder=CACHE/name
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'meta.json').exists():return
    cap=cv.VideoCapture(str(p));size=[int(cap.get(3)),int(cap.get(4))];fps=cap.get(5);cap.release()
    parts=[]
    last=None
    total=0
    buf=[]
    def process(buf):
        nonlocal last,total
        gray=[cv.cvtColor(a,6) for a in buf]
        raw=engine.fields(([last] if last is not None else [])+gray)
        scores=engine.masks(buf)
        last=gray[-1]
        thumbs=np.stack([cv.resize(a,(320,180),interpolation=cv.INTER_AREA) for a in gray])
        for j,f in enumerate(buf):
            if (total+j)%20==0:cv.imwrite(str(folder/f'{total+j}.jpg'),f,[cv.IMWRITE_JPEG_QUALITY,95])
        total+=len(buf)
        parts.append((raw,scores,thumbs))
    for image in video(p,start,duration):
        buf.append(cv.resize(image,(640,360),interpolation=cv.INTER_AREA))
        if len(buf)==60:
            process(buf);buf=[]
    if buf:process(buf)
    raw,scores,thumbs=[np.concatenate(v) for v in zip(*parts)]
    assert len(raw)+1==len(thumbs)==total
    changes=np.abs(np.diff(thumbs[:,30:150,53:267].astype('f'),axis=0)).mean((1,2))
    np.savez(folder/'data.npz',raw=raw,scores=scores,thumbs=thumbs,changes=changes)
    save(folder/'meta.json',dict(name=name,video=p.name,source_size=size,source_fps=fps,start=start,n=total,title=title,pmc=pmc))
    print(name,size,total,flush=True)

if __name__=='__main__':
    cv.setNumThreads(3)
    OUT.mkdir(exist_ok=True)
    engine=Hybrid()
    for args in renal():cache(engine,*args)
