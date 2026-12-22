"""Local, paired renal video challenge. No frames or training data are exported."""
from pathlib import Path
import json, hashlib
import numpy as np
import cv2 as cv
from hd_video import frames
from hybrid import Hybrid,mask_grid
from v6_phase import paths_for
from v7_collect import renal,save,load
from v10_phase import detect,spectrum
from v9_phase import detect as previous, features

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'v10_results'
# Center times in seconds. Chosen from six-second windows usable in prior 20fps replay.
CLIPS=[('lap_lower',133),('lap_pole',211),('robot_early',115),('robot_fat',205),
       ('robot',101),('hand',61)]
CASES=[('zero',0,0),('transient',0,2.5)]+[(kind,rate,amp)
    for kind,rate in [('shift',73),('expand',101)] for amp in (.75,1.5,3.)]
def fingerprint(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()

def freeze():
    OUT.mkdir(exist_ok=True)
    setup=dict(clips=CLIPS,cases=CASES,tolerance_1920=60,rate_tolerance=6,
               sha256={f:fingerprint(f) for f in ('v10_phase.py','v10_challenge.py',
                       'v9_phase.py','v6_phase.py','wave_phase.py','hybrid.py','instrument.py',
                       'instrument_model/best.pt')})
    path=OUT/'protocol.json'
    if path.exists():
        if load(path)!=json.loads(json.dumps(setup)):raise ValueError('study parameters changed')
    else:save(path,setup)

def extract(engine,images,fps):
    gray=[cv.cvtColor(im,cv.COLOR_BGR2GRAY) for im in images]
    thumbs=np.stack([cv.resize(g,(320,180),interpolation=cv.INTER_AREA) for g in gray])
    changes=np.abs(np.diff(thumbs[:,30:150,53:267].astype('f'),axis=0)).mean((1,2))
    return dict(raw=engine.fields(gray),scores=engine.masks(images),changes=changes,thumbs=thumbs,fps=fps)

def target(info,n):
    # Pick a densely tracked central patch before spectral analysis.
    p=info['sites'][info['valid']]
    h,w=info['shape']
    mask=np.zeros((h,w),'f')
    x,y=(p//8).astype(int).T
    mask[y,x]=1
    density=cv.GaussianBlur(mask,(0,0),2.5,borderType=cv.BORDER_CONSTANT)[y,x]
    score=density-1.5*np.linalg.norm(p/[w*8,h*8]-.5,axis=1)
    i=score.argmax()
    path=info['path'][:,info['valid']][:,i]
    a=(n-len(path))//2
    return np.pad(path,((a,n-a-len(path)),(0,0)),mode='edge')

def deform(images,path,tools,fps,angle,kind,rate,amp):
    if kind=='zero':return images
    h,w=images[0].shape[:2]
    scale=w/1920
    c,s=np.cos(angle),np.sin(angle)
    out=[]
    for j,(im,(x,y),mask) in enumerate(zip(images,path,tools)):
        t=(j-len(images)//2)/fps
        # Mild frequency drift, non-sinusoidal waveform and curved motion field.
        ph=2*np.pi*(rate*t+.5*t*t)/60
        wave=(np.sin(ph)+.18*np.sin(2*ph))/1.057
        if kind=='transient':wave=np.exp(-.5*((t-.45)/.17)**2)
        a=int(round(290*scale))
        l,r=max(0,int(x)-a),min(w,int(x)+a)
        top,bot=max(0,int(y)-a),min(h,int(y)+a)
        yy,xx=np.mgrid[top:bot,l:r].astype('f')
        dx,dy=(xx-x)/scale,(yy-y)/scale
        u=c*dx+s*dy
        v=-s*dx+c*dy-.001*u*u
        env=np.exp(-.5*((u/95)**2+(v/36)**2))*np.clip((260-abs(u))/50,0,1)
        if kind=='expand':env*=v/36*np.exp(.5)
        if mask.any():
            distance=cv.distanceTransform((~mask).astype('uint8'),cv.DIST_L2,5)
            gate=cv.remap(distance,(xx+.5)*256/w-.5,(yy+.5)*144/h-.5,cv.INTER_LINEAR)
            env*=np.clip((gate-1)/2,0,1)
        shift=scale*amp*wave*env
        img=im.copy()
        img[top:bot,l:r]=cv.remap(im,xx+s*shift,yy-c*shift,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        out.append(img)
    return out

def evaluate(info,status):
    if info is None or info['valid'].sum()<60:
        return dict(status=status if info is None else 'coverage',v9=[],v10=[],plain=[])
    def compact(spots):
        return [{k:s[k] for k in ['x','y','bpm','score','support']} for s in spots]
    return dict(status='ok',seconds=info['seconds'],v9=compact(previous(features(info),info)),
                v10=compact(detect(spectrum(info),info)),plain=compact(detect(spectrum(info,False),info)))

def run():
    freeze()
    cv.setNumThreads(3)
    sources={k:(p,pmc) for k,p,*_,pmc in renal()}
    engine=Hybrid()
    for j,(name,center) in enumerate(CLIPS):
        dst=OUT/(name+'.json')
        if dst.exists():continue
        src,pmc=sources[name]
        meta=load(ROOT/'v7_cache'/name/'meta.json')
        fps=meta['source_fps']
        size=meta['source_size']
        n=2*round(fps*3)
        ims=list(frames(src,size,center-n/(2*fps),n))
        base=extract(engine,ims,fps)
        info,status=paths_for(**base)
        record=dict(name=name,pmc=pmc,center=center,size=size,fps=fps,
                    decoded_sha256=hashlib.sha256(b''.join(im.tobytes() for im in ims)).hexdigest(),
                    cases=[],status=status)
        if info is None or info['valid'].sum()<60:
            record['status']=status if info is None else 'coverage'
            save(dst,record)
            print(name,'unusable',record['status'],flush=True)
            continue
        path=target(info,n)
        tools=mask_grid(base['scores'],(256,144))
        angle=np.deg2rad(17+31*j)
        record.update(target=path[n//2].tolist(),angle_deg=17+31*j,track_seconds=info['seconds'])
        for kind,rate,amp in CASES:
            if kind=='zero':pred=evaluate(info,status)
            else:
                warped=deform(ims,path,tools,fps,angle,kind,rate,amp)
                pred=evaluate(*paths_for(**extract(engine,warped,fps)))
                del warped
            record['cases'].append(dict(kind=kind,rate=rate,amp=amp,**pred))
            print(name,kind,amp,pred['status'],flush=True)
        save(dst,record)
        del ims
if __name__=='__main__':run()
