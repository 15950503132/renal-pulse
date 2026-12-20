"""Persist visible overlay geometry in source pixels, frame by frame."""
import csv
import gzip
import json
from contextlib import ExitStack
import cv2 as cv
import numpy as np


def contours(mask):
    rings,h=cv.findContours(mask,cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    if h is None:return [],[]
    simple=[cv.approxPolyDP(r,1.0,True) for r in rings]
    return simple,[dict(parent=int(parent),xy=r.reshape(-1,2).tolist())
                   for r,parent in zip(simple,h[0,:,3])]


class Geometry(ExitStack):
    def __init__(self,out,size):
        super().__init__()
        self.size=size
        self.stream=self.enter_context(gzip.open(out/'contours.jsonl.gz','wt',encoding='utf8',compresslevel=3))
        f=self.enter_context((out/'pulse.csv').open('w',encoding='utf-8-sig',newline=''))
        self.writer=csv.writer(f)
        self.writer.writerow(['frame','source_s','window_center','spot_id','x_px','y_px','radius_px','cycles_per_min'])

    def draw(self,im,score,excluded,frame,stamp,row):
        width,height=self.size
        # Distinguish raw model contours from the more conservative exclusion
        # mask used by the tracking algorithm. No claim of HD segmentation.
        pred=cv.resize(score,self.size,interpolation=cv.INTER_LINEAR)
        _,hard=cv.threshold(pred,127,255,cv.THRESH_BINARY)
        lines,raw=contours(hard)
        binary=cv.resize(excluded.astype('uint8'),self.size,interpolation=cv.INTER_NEAREST)
        _,regions=contours(binary)
        if regions:
            tint=cv.addWeighted(im,.84,np.full_like(im,(170,50,245)),.16,0)
            cv.copyTo(tint,binary,im)
        if lines:
            cv.drawContours(im,lines,-1,(189,95,255),max(2,width//700),cv.LINE_AA)
        dots=[]
        if row is not None:
            for i,s in enumerate(row['spots'],1):
                k=frame-row['frame']+len(s['xy'])//2
                x,y=s['xy'][k]
                dots.append([i,x,y,s['radius'],s['bpm']])
                self.writer.writerow([frame,round(stamp,6),row['frame'],i,x,y,s['radius'],s['bpm']])
        self.stream.write(json.dumps(dict(frame=frame,source_s=round(stamp,6),size=self.size,
                                         predicted=raw,excluded=regions,spots=dots),
                                     separators=(',',':'))+'\n')
