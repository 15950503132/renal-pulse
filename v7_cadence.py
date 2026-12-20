"""Reanalyse the entire selected source clip without a temporal resampler."""
import cv2 as cv
import numpy as np
from v7_collect import CACHE,renal,load,save,Hybrid
from hd_video import frames
from v7_motion import process

def rerun():
    name='robot_fat'
    _,src,t,duration,*_=next(x for x in renal() if x[0]==name)
    meta=load(CACHE/name/'meta.json')
    fps=meta['source_fps']
    assert fps==24 and meta['n']==20*duration
    engine=Hybrid()
    for size in [(640,360),(848,480)]:
        tag=f'{name}_24_{size[0]}'
        folder=CACHE/tag
        folder.mkdir(exist_ok=True)
        if not (folder/'meta.json').exists():
            parts=[]
            last=None
            buf=[]
            count=int(duration*fps)
            for i,image in enumerate(frames(src,meta['source_size'],t,count)):
                buf.append(cv.resize(image,size,interpolation=cv.INTER_AREA))
                if len(buf)==48 or i+1==count:
                    gray=[cv.cvtColor(a,6) for a in buf]
                    raw=engine.fields(([last] if last is not None else [])+gray)
                    last=gray[-1]
                    parts.append((raw,engine.masks(buf),np.stack([cv.resize(a,(320,180),interpolation=cv.INTER_AREA) for a in gray])))
                    buf=[]
            raw,scores,thumbs=[np.concatenate(v) for v in zip(*parts)]
            assert len(raw)+1==len(thumbs)==count
            changes=np.abs(np.diff(thumbs[:,30:150,53:267].astype('f'),axis=0)).mean((1,2))
            np.savez(folder/'data.npz',raw=raw,scores=scores,thumbs=thumbs,changes=changes)
            save(folder/'meta.json',dict(meta,name=tag,n=count,analysis_fps=int(fps),analysis_size=size))
        process(tag)

if __name__=='__main__':
    cv.setNumThreads(3)
    rerun()
