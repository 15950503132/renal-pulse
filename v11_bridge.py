"""Audit local surface continuity only. No point is assigned an anatomical label."""
from pathlib import Path
import numpy as np
import cv2 as cv
from v11_cases import ROOT,OUT,save,load
from hd_video import frames
from hybrid import Hybrid,mask_grid
from fractions import Fraction

DIR=ROOT/'public_hilum'
RATE=Fraction(30000,1001)
def track(images,tool):
    # Select surface landmarks on the later frame independently of all candidate points.
    h,w=images[0].shape
    valid=(~tool[-1]).astype('uint8')
    valid[:h//6]=valid[-h//6:]=0
    valid[:,:w//6]=valid[:,-w//6:]=0
    pts=cv.goodFeaturesToTrack(images[-1],300,.006,7,mask=valid,blockSize=7)
    if pts is None:return dict(status='insufficient_features',initial=0)
    pts=pts.reshape(-1,2)
    start=pts.copy()
    ids=np.arange(len(pts))
    reached=0;history=[]
    for step in (-1,1):
        for i in (range(len(images)-1,0,-1) if step<0 else range(len(images)-1)):
            if len(ids)==0:break
            j=i+step
            def move(a,b,p):
                return cv.calcOpticalFlowPyrLK(images[a],images[b],p,None,winSize=(19,19),maxLevel=3)
            dst,ok,err=move(i,j,pts)
            rev,ok2,err2=move(j,i,dst)
            good=(ok[:,0]>0)&(ok2[:,0]>0)&(err[:,0]<18)&(err2[:,0]<18)
            good&=(np.linalg.norm(pts-rev,axis=1)<1)&((dst>10)&(dst<[w-10,h-10])).all(1)
            x,y=np.rint(dst).astype(int).T
            good&=~tool[j][y.clip(0,h-1),x.clip(0,w-1)]
            ids=ids[good];pts=dst[good]
            if j%30==0:history.append([j,len(ids)])
        if step<0:
            reached=len(ids)
    error=np.linalg.norm(start[ids]-pts,axis=1)
    returned=int((error<=3).sum())
    return dict(initial=len(start),backward=reached,returned=returned,
                status='surface_only' if returned>=10 else 'failed',checkpoints=history)

def run():
    cv.setNumThreads(3)
    model=Hybrid()
    out=[]
    for label,lo,hi in [('separation',534,550),('clamp_section',650,668),('clamp_closeup',657,668)]:
        src=DIR/('index.bin' if label=='separation' else 'v11_extended.bin')
        ims=[];scores=[];batch=[]
        for im in frames(src,(1920,1080),lo,1+round(float(RATE)*(hi-lo))):
            ims.append(cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(640,360),interpolation=cv.INTER_AREA))
            batch.append(im)
            if len(batch)==8:
                scores.extend(model.masks(batch));batch=[]
        if batch:scores.extend(model.masks(batch))
        tool=mask_grid(np.stack(scores),(640,360))
        diag=track(ims,tool)
        changes=np.array([cv.absdiff(a,b).mean() for a,b in zip(ims,ims[1:])])
        out.append(dict(name=label,start=lo,end=hi,frames=len(ims),large_change_s=round(lo+changes.argmax()/float(RATE),3),
                   largest_change=round(float(changes.max()),2),verified_anatomy=False,**diag))
        print(out[-1],flush=True)
    save(OUT/'bridge.json',out)
if __name__=='__main__':run()
