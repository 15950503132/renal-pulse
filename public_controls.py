"""Motion recovery controls. Never count planted motion as clinical evidence."""
import csv
import json
from contextlib import closing
import cv2 as cv
import numpy as np
from public_run import ROOT,CLIPS
from vip_frames import video
from wave_phase import PhaseBank,prepare_fields,analyze_phase
from deform import analyze_window
from detector import FPS,WINDOW

def controls(image,amp):
    h,w=image.shape
    y,x=np.mgrid[:h,:w].astype(np.float32)
    cx,cy=w/2,h/2
    bell=np.exp(-((x-cx)**2+(y-cy)**2)/(2*27**2))
    warp=np.sin((x-cx)/92)*np.cos((y-cy)/110)
    warp2=np.sin((y-cy)/86)*np.cos((x-cx)/120)
    frames=[]
    for k in range(WINDOW):
        t=k/FPS
        p=amp*np.sin(2*np.pi*78/60*t)
        tx=3*np.sin(1.7*t)+.65*np.cos(7.5*t)
        ty=2.5*np.sin(1.6*t)
        # Define the nominal centre in output coordinates before applying warp.
        ax=x-tx-.42*p*bell-3*np.sin(t*2.1)*warp
        ay=y-ty-p*bell-3*np.cos(t*2.4)*warp2
        frames.append(cv.remap(image,ax,ay,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT))
        if k==WINDOW//2:
            center=np.array([cx+tx+.42*p,cy+ty+p])
    return frames,center

def run():
    cv.setNumThreads(3)
    bank=PhaseBank()
    results=[]
    for name,source,start,duration,label in CLIPS:
        t=start+duration/2
        with closing(video(ROOT/'sources'/(source+'.mp4'),t,1)) as reader:
            image=cv.cvtColor(next(reader),cv.COLOR_BGR2GRAY)
        for amp in (0,.35,1.):
            grays,target=controls(image,amp)
            r,sec=analyze_phase(grays,prepare_fields(bank,grays))
            f,m=analyze_window(grays,np.zeros((WINDOW,image.shape[0]//2,320),np.uint8))
            for method,res,seconds in [('phase',r,sec),('flow_no_prior',f,m['seconds'])]:
                det=[(float(np.linalg.norm(s.xy[len(s.xy)//2]-target)),float(s.bpm)) for s in res.spots]
                passed=any(d<=20 and abs(peak-78)<=6 for d,peak in det)
                results.append(dict(clip=name,source_s=t,amplitude=amp,method=method,status=res.status,
                             seconds=seconds,count=len(det),hit=int(passed and amp>0),
                             center_error_px=round(min(det)[0],3) if det else None,
                             peak_bpm=min(det)[1] if det else None))
            print(name,amp,r.status,f.status,flush=True)
    with (ROOT/'controls.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (ROOT/'controls.json').write_text(json.dumps(results,indent=2),encoding='utf8')

if __name__=='__main__':
    run()
