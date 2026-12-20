"""End-to-end HD/UHD checks. Synthetic clips are generated at target pixel size."""
import json
import time
from fractions import Fraction
from pathlib import Path
import numpy as np
import cv2 as cv
import torch
from hd_video import encode,probe
from hd_run import HERE,ROOT,single

BASE=HERE/'hd_validation'


def synthetic(path,size,rate):
    w,h=size
    unit=w/640
    rng=np.random.default_rng(1134)
    tex=np.full((h,w),119,np.float32)
    for scale,strength in [(1,2),(2,5),(5,9),(13,14),(44,16),(120,10)]:
        tex+=cv.resize(rng.normal(0,strength,(h//scale,w//scale)).astype('f'),size,interpolation=cv.INTER_CUBIC)
    tex=cv.merge([np.clip(tex*m,0,255).astype('uint8') for m in (.84,1.,1.22)])
    y,x=np.indices((h,w),dtype='f')
    cx,cy=w*.60,h*.46
    bell=np.exp(-((x-cx)**2+(y-cy)**2)/(2*(22*unit)**2))
    with encode(path,size,rate,6*rate) as send:
        for k in range(6*rate):
            t=k/rate
            dx=unit*np.sin(1.4*t)
            dy=unit*np.cos(1.7*t)
            pulse=.60*unit*np.sin(2*np.pi*78/60*t)
            im=cv.remap(tex,x-dx,y-dy-pulse*bell,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
            cv.rectangle(im,(0,0),(w//3,h//15),(30,46,51),-1)
            cv.putText(im,f'SYNTHETIC   {w}x{h}    78/min',(w//100,h//23),0,w/3400,(245,245,245),2,cv.LINE_AA)
            # Machine-readable counter outside the tracking field of view.
            for bit in range(10):
                level=245 if (k>>bit)&1 else 10
                start=w-30*(bit+1)
                im[8:40,start:start+24]=level
            send(im)
            if k==3*rate:target=[cx+dx,cy+dy+pulse]
    return target


def check_frames(file,expected,counter=False):
    size,rate,_,count=probe(file)
    assert (size,rate,count)==expected,(file,size,rate,count,expected)
    cap=cv.VideoCapture(str(file))
    try:
        for k in range(count):
            ok,frame=cap.read()
            assert ok and frame.shape[:2]==size[::-1],(file,k)
            if counter:
                code=sum(int(frame[14:34,size[0]-30*(bit+1)+4:size[0]-30*(bit+1)+20].mean()>128)<<bit for bit in range(10))
                assert code==k,(file,k,code)
        assert not cap.read()[0]
    finally:
        cap.release()


def run(width=3840,rate=25):
    cv.setNumThreads(3)
    size=(width,width*9//16)
    base=BASE/f'{width}_{rate}'
    base.mkdir(parents=True,exist_ok=True)
    src=base/'source.mp4'
    out=base/'result'
    if not (base/'truth.json').exists():
        print('Generating',size,rate,flush=True)
        target=synthetic(src,size,rate)
        (base/'truth.json').write_text(json.dumps(target))
    target=json.loads((base/'truth.json').read_text())
    expected=(size,Fraction(rate),6*rate)
    check_frames(src,expected,True)
    print('Source verified',flush=True)
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter()
    if not (out/'index.html').exists():
        single(src,out,0,6,None)
    elapsed=time.perf_counter()-begin
    check_frames(out/'clip/review.mp4',expected,True)
    data=json.loads((out/'clip/hd.json').read_text(encoding='utf8'))
    row=data['windows'][0]
    peaks=[dict(center=[s['x'],s['y']],bpm=s['bpm'],error=round(float(np.linalg.norm(np.array([s['x'],s['y']])-target)),2)) for s in row['spots']]
    record=dict(size=size,rate=rate,frames=6*rate,counter_verified=True,synthetic=True,
                status=row['status'],peaks=peaks,device=data['device'],amplitude_px=.6*width/640,
                hit=any(abs(x['bpm']-78)<=6 and x['error']<=width/32 for x in peaks))
    if not (base/'validation.json').exists():
        record['analysis_seconds']=round(elapsed,2)
        record['torch_peak_mib']=round(torch.cuda.max_memory_allocated()/2**20,1) if torch.cuda.is_available() else None
        (base/'validation.json').write_text(json.dumps(record,indent=1))
    print(record,flush=True)


def real():
    results=[]
    for f in ROOT.glob('*/hd.json'):
        d=json.loads(f.read_text(encoding='utf8'))
        expected=(tuple(d['size']),Fraction(d['rate']),d['frames'])
        check_frames(f.parent/'review.mp4',expected)
        assert len(d['windows']) and all('status' in r for r in d['windows'])
        results.append([d['name'],d['size'],d['rate'],d['frames']])
    assert len(results)==3 and sum(r[-1] for r in results)==708
    (ROOT/'verification.json').write_text(json.dumps(results,indent=1))
    print(results,flush=True)


if __name__=='__main__':
    run()
    run(1920,30)
    real()
