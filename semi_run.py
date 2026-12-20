"""Matched native video experiments. Detector receives only unlabelled BGR frames and rate."""
import json,hashlib,itertools,time
from pathlib import Path
from fractions import Fraction
import cv2 as cv
import numpy as np
from hd_run import HD,assess,as_native,HERE,BASE
from hd_video import frames,probe
from vip_frames import ATLAS
from hybrid import mask_grid

ROOT=HERE/'semi_results'
SOURCES={'A':('uA6q35o0Yho',207,(1120,706),'脾切除'),
         'B':('pfMlLui0jhA',174.44,(434,425),'半结肠切除')}
FREQ=(60,78,108)
AMPS=(.75,2.25,5.)
SIGMA=58.
SIZE=(1920,1080)
RADIUS=4*int(SIGMA)
AXIS=np.array([.28,.96],np.float32)
THRESHOLD=60
TOL=6


def load(f):return json.loads(f.read_text(encoding='utf8'))


def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=1,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)


def cases():
    yield '00',0,0.
    for i,(freq,amp) in enumerate(itertools.product(FREQ,AMPS)):
        yield '%02d'%(i+1),freq,amp


def source(key):
    name,start,xy,title=SOURCES[key]
    p=next((ATLAS/'raw_data').rglob(name+'.mp4'))
    size,rate,begin,_=probe(p,start,6.1)
    assert size==SIZE
    count=2*round(3*float(rate))
    return p,rate,begin,count


def read_source(key):
    p,rate,start,n=source(key)
    return list(frames(p,SIZE,start,n))


def track(images,center):
    # Independent sparse LK, anchored at the middle of the original sequence.
    # Robust local translation from forward-backward consistent neighbours.
    n=len(images)
    mid=n//2
    xy=np.zeros((n,2),np.float32)
    xy[mid]=center
    gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in images]
    checks=[]
    for sign in (-1,1):
        for j in range(mid+sign,n if sign>0 else -1,sign):
            i=j-sign
            x,y=np.rint(xy[i]).astype(int)
            a=gray[i][y-100:y+100,x-100:x+100]
            pts=cv.goodFeaturesToTrack(a,70,.005,8,blockSize=7)
            if pts is None:raise ValueError('No reference features')
            pts+=np.float32([x-100,y-100])
            params=dict(winSize=(29,29),maxLevel=3)
            dst,ok,err=cv.calcOpticalFlowPyrLK(gray[i],gray[j],pts,None,**params)
            src,back,_=cv.calcOpticalFlowPyrLK(gray[j],gray[i],dst,None,**params)
            good=(ok[:,0]>0)&(back[:,0]>0)&(err[:,0]<22)&(np.linalg.norm((src-pts)[:,0],axis=1)<1.25)
            step=(dst-pts)[good,0]
            if len(step)<6:raise ValueError(f'Insufficient reference points at {j}')
            shift=np.median(step,axis=0)
            xy[j]=xy[i]+shift
            checks.append([len(step),np.linalg.norm(shift),np.median(np.linalg.norm(step-shift,axis=1))])
    quality=np.array(checks)
    return xy,dict(min_support=int(quality[:,0].min()),max_step=float(quality[:,1].max()),
                   median_spread=float(np.median(quality[:,2])))


def prepare(key):
    folder=ROOT/key
    folder.mkdir(exist_ok=True,parents=True)
    p,rate,start,n=source(key)
    images=read_source(key)
    snap=folder/'source.json'
    if snap.exists():return images,load(snap)
    xy,quality=track(images,SOURCES[key][2])
    assert (xy.min(axis=0)>RADIUS+10).all() and (xy.max(axis=0)<np.array(SIZE)-RADIUS-10).all()
    from instrument import Instruments
    model=Instruments()
    scores=np.concatenate([model(images[i:i+8]) for i in range(0,n,8)])
    # Exclude tool pixels from synthetic motion, with a feathered margin.
    tool=mask_grid(scores,(256,144))
    distances=[]
    for pos,m in zip(xy,tool):
        x,y=np.rint(pos/7.5).astype(int)
        distances.append(float(cv.distanceTransform((~m).astype('uint8'),cv.DIST_L2,5)[y,x]*7.5))
    print(key,quality,xy.min(0),xy.max(0),'mask distance',min(distances),flush=True)
    if min(distances)<35:raise ValueError('Injection anchor too close to tool estimate')
    np.savez_compressed(folder/'tool.npz',mask=tool)
    data=dict(name=p.name,group=SOURCES[key][3],source_start=start,rate=str(rate),n=n,size=SIZE,track=xy.tolist(),
              quality=quality,mask_distance_min=min(distances),source_stat=[p.stat().st_size,p.stat().st_mtime_ns])
    save(snap,data)
    out=[]
    for i in [0,n//2,n-1]:
        thumb=cv.resize(images[i],(480,270),interpolation=cv.INTER_AREA)
        cv.circle(thumb,tuple(np.rint(xy[i]/4).astype(int)),15,(230,255,0),2)
        out.append(thumb)
    cv.imwrite(str(folder/'site.jpg'),np.hstack(out))
    return images,data


def displacements(n,rate,freq,amp):
    # Radial envelope with a prescribed peak displacement along a unit vector.
    t=np.arange(n,dtype='f')/float(rate)
    return (amp*np.sin(2*np.pi*freq/60*t))[:,None]*AXIS


def inject(im,site,delta,mask):
    if np.max(np.abs(delta))<1e-6:return im
    # Inverse remap centred at the moved position. At that centre, the
    # backward mapping equals the unmodified tissue point.
    target=site+delta
    x,y=np.rint(target).astype(int)
    r=RADIUS
    y0,x0=y-r,x-r
    yy,xx=np.mgrid[y0:y+r,x0:x+r].astype('f')
    d2=(yy-target[1])**2+(xx-target[0])**2
    env=np.exp(-d2/(2*SIGMA**2))
    if mask.any():
        gate=cv.distanceTransform((~mask).astype('uint8'),cv.DIST_L2,5)
        gate=cv.remap(gate,(xx+.5)/7.5-.5,(yy+.5)/7.5-.5,cv.INTER_LINEAR)
        env*=np.clip((gate-.8)/2.2,0,1)
    out=im.copy()
    out[y0:y+r,x0:x+r]=cv.remap(im,xx-delta[0]*env,yy-delta[1]*env,cv.INTER_LINEAR)
    return out


def sequence(images,doc,tool,freq,amp):
    delta=displacements(len(images),Fraction(doc['rate']),freq,amp)
    for f,pos,d,m in zip(images,np.float32(doc['track']),delta,tool):
        yield inject(f,pos,d,m)


def detect(engine,stream,rate):
    # No position, frequency, pulse amplitude, reference mask or source
    # trajectory can enter the detector. Same full-field V5 thresholds.
    raw=[];scores=[];changes=[]
    last=prev=None
    stream=iter(stream)
    while True:
        batch=list(itertools.islice(stream,8))
        if not batch:break
        gray=[cv.cvtColor(f,6) for f in batch]
        for g in gray:
            thumb=cv.resize(g,(640,360),interpolation=cv.INTER_AREA)
            if prev is not None:
                changes.append(cv.absdiff(prev,thumb)[60:300,106:534].mean())
            prev=thumb
        raw.extend(engine.fields(([last] if last is not None else [])+gray))
        scores.extend(engine.engine.masks(batch))
        last=gray[-1]
    fps=float(rate)
    r,sec,info=assess(np.stack(raw),np.stack(scores),changes,fps)
    return as_native(r,len(scores)//2/fps,engine.scale,sec,fps,info)


def protocol():
    ROOT.mkdir(exist_ok=True)
    plan=dict(sources=SOURCES,frequency=FREQ,amplitude=AMPS,sigma=SIGMA,unit_axis=AXIS.tolist(),radius=THRESHOLD,
              tolerance=TOL,zero_control=True,full_frame=True,hr=None,
              hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      [HERE/s for s in ['hd_phase.py','hybrid.py','detector.py','wave_phase.py','instrument.py','hd_run.py','semi_run.py']]+[BASE/'best.pt']})
    path=ROOT/'protocol.json'
    if path.exists():
        if load(path)!=json.loads(json.dumps(plan)):raise ValueError('Do not mix experiments after configuration change')
    else:save(path,plan)


def run():
    cv.setNumThreads(3)
    protocol()
    engine=HD(SIZE)
    for key in SOURCES:
        imgs,doc=prepare(key)
        folder=ROOT/key
        tool=np.load(folder/'tool.npz')['mask']
        for code,freq,amp in cases():
            result=folder/(code+'.json')
            if result.exists():continue
            t=time.time()
            r=detect(engine,sequence(imgs,doc,tool,freq,amp),Fraction(doc['rate']))
            save(result,r)
            print(key,code,freq,amp,r['status'],r['seconds'],[(s['x'],s['y'],s['bpm']) for s in r['spots']],round(time.time()-t,2),flush=True)
        del imgs


if __name__=='__main__':run()
