"""Paired recovery controls on matched real textures and large camera motion."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,json
import numpy as np
import cv2 as cv
from hybrid import Hybrid,analyze,refine
from wave_phase import prepare_fields,analyze_phase
from phase_benchmark import measure
from public_controls import controls
from public_run import CLIPS,ROOT
from vip_frames import video
from phantom import generate
from v4_run import OUT,marked,encode


def stress(seed,bpm,amp):
    images=[]
    for k,(f,truth) in enumerate(generate(6,bpm,amp,seed=seed,deformation=4)):
        t=k/20
        dx=21*np.sin(6.8*t)
        dy=13*np.cos(5.2*t)
        warp=np.float32([[1,0,dx],[0,1,dy]])
        images.append(cv.warpAffine(f,warp,(640,360),borderMode=cv.BORDER_REFLECT_101))
        if k==60:
            target=np.array(truth)+[dx,dy]
    return images,target


def evaluate(engine,images,target,bpm,amp,demo=None):
    gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in images]
    raw=engine.fields(gray)
    scores=engine.masks(images)
    fields,masks=refine(raw,scores)
    r,sec,_=analyze(gray,fields,masks)
    if demo:
        with TemporaryDirectory(dir=demo.parent) as folder:
            temp=Path(folder)/demo.name
            save_demo(temp,images,masks,r,sec)
            temp.replace(demo)
            temp.with_suffix('.jpg').replace(demo.with_suffix('.jpg'))
    plain,s,_=analyze(gray,*refine(raw,None))
    return dict(v4=measure(r,sec,target,bpm,amp>0),unmasked=measure(plain,s,target,bpm,amp>0))


def save_demo(demo,images,masks,r,sec):
    with encode(demo,(640,422)) as send:
        for k,f in enumerate(images):
            im=marked(f,masks[k],r,sec,k,k/20)
            cv.rectangle(im,(0,0),(300,29),(36,35,20),-1)
            cv.putText(im,'SYNTHETIC   78 bpm   0.55 px',(10,21),0,.55,(255,255,255),1,cv.LINE_AA)
            send(im)
            if k==60:
                cv.imencode('.jpg',im)[1].tofile(str(demo.with_suffix('.jpg')))


def run(out=OUT):
    cv.setNumThreads(3)
    out.mkdir(parents=True,exist_ok=True)
    engine=Hybrid()
    rows=[]
    for seed,bpm in [(507,60),(1318,78),(1774,96),(6842,120)]:
        for amp in (0,.55,1.15):
            frames,target=stress(seed,bpm,amp)
            gray=[cv.cvtColor(f,6) for f in frames]
            r,s=analyze_phase(gray,prepare_fields(engine.bank,gray))
            row=dict(group='stress',name=str(seed),amp=amp,bpm=bpm,
                     v3=measure(r,s,target,bpm,amp>0),**evaluate(engine,frames,target,bpm,amp,
                         out/'stress.mp4' if seed==1318 and amp==.55 else None))
            rows.append(row)
            print(seed,amp,row['v3']['status'],row['v4']['status'],row['v4']['hit'],flush=True)
    old=json.loads((ROOT/'controls.json').read_text())
    for name,source,start,duration,label in CLIPS:
        with closing(video(ROOT/'sources'/(source+'.mp4'),start+duration/2,1)) as reader:
            frame=next(reader)
        for amp in (0,.35,1.):
            # Keep colour for the segmentation model, but preserve the exact
            # grayscale remap used by the paired V3 controls.
            channels=[controls(plane,amp)[0] for plane in cv.split(frame)]
            images=[cv.merge(parts) for parts in zip(*channels)]
            gray,target=controls(cv.cvtColor(frame,6),amp)
            del channels
            raw=engine.fields(gray)
            scores=engine.masks(images)
            fields,masks=refine(raw,scores)
            r,t,_=analyze(gray,fields,masks)
            x,y=(target//8).astype(int)
            a,ta,_=analyze(gray,*refine(raw,None))
            prev=next(x for x in old if x['method']=='phase' and x['clip']==name and x['amplitude']==amp)
            row=dict(group='texture',name=name,amp=amp,bpm=78,
                center_masked=bool(masks[60,y,x]),nearby_mask_fraction=round(float(masks[60,y-3:y+4,x-3:x+4].mean()),4),
                v3=dict(status=prev['status'],sec=prev['seconds'],hit=bool(prev['hit']),n=prev['count'],distance=prev['center_error_px'],bpm=prev['peak_bpm']),
                unmasked=measure(a,ta,target,78,amp>0),v4=measure(r,t,target,78,amp>0))
            rows.append(row)
            print(name,amp,row['v3']['status'],r.status,row['v4']['hit'],flush=True)
    (out/'controls.json').write_text(json.dumps(rows,indent=2))
    keys=['v3','unmasked','v4']
    cols=['status','sec','hit','n','distance','bpm']
    with (out/'controls.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['group','name','amp','bpm','center_masked','nearby_mask_fraction']+[k+'_'+c for k in keys for c in cols])
        for r in rows:
            w.writerow([r['group'],r['name'],r['amp'],r['bpm'],r.get('center_masked'),r.get('nearby_mask_fraction')]+[r[k][c] for k in keys for c in cols])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    run(parser.parse_args().out)
