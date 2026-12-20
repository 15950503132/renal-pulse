"""Native 1080p texture controls. The waveform is artificial."""
import json
from contextlib import closing
import cv2 as cv
import numpy as np
from hd_run import HERE,ROOT,HD,assess,frames,probe


def experiment(out=ROOT):
    cv.setNumThreads(3)
    name='pfMlLui0jhA_clip_0001'
    c=json.loads((HERE/'fusion_results'/name/'metrics.json').read_text(encoding='utf8'))['config']
    size,rate,start,n=probe(c['source'],c['start'],c['duration'])
    with closing(frames(c['source'],size,start,n)) as video:
        f=next(video)
    engine=HD(size)
    h,w=f.shape[:2]
    y,x=np.indices((h,w),dtype='f')
    target=np.float32([w*.5,h*.5])
    pulse=np.exp(-((x-target[0])**2+(y-target[1])**2)/(2*70**2))
    rows=[]
    for amp in [0,.75,1.5]:
        fields,scores,changes=[],[],[]
        prev=None
        for k in range(6*int(rate)):
            t=k/float(rate)
            dx=3*np.sin(1.1*t)
            dy=2*np.cos(1.55*t)
            p=amp*np.sin(2*np.pi*78/60*t)
            frame=cv.remap(f,x-dx,y-dy-p*pulse,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
            gray=cv.cvtColor(frame,6)
            if k==3*int(rate):center=target+[dx,dy+p]
            if prev is not None:
                changes.append(cv.absdiff(gray,prev).mean())
                fields.extend(engine.fields([prev,gray]))
            scores.append(engine.engine.masks([frame])[0])
            prev=gray
        r,sec,info=assess(np.stack(fields),np.stack(scores),changes,float(rate))
        found=[(round(float(np.linalg.norm((s.xy[len(s.xy)//2]+.5)*engine.scale-.5-center)),2),
                float(s.bpm)) for s in r.spots]
        row=dict(name=name,amplitude=amp,bpm=78,rate=str(rate),size=size,status=r.status,seconds=sec,
                 peaks=found,hit=bool(amp and any(d<=60 and abs(bpm-78)<=6 for d,bpm in found)))
        print(row,flush=True)
        rows.append(row)
    out.mkdir(parents=True,exist_ok=True)
    (out/'controls.json').write_text(json.dumps(rows,indent=1))


if __name__=='__main__':
    experiment()
