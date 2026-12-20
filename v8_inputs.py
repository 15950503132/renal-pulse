"""Prepare center-frame anatomy maps. Labels and synthetic parameters stay outside the estimator."""
from v7_collect import HERE,CACHE,OUT as OLD,renal,cv,np,load,save
from vip_frames import VIP
from hd_video import frames
from pathlib import Path
import hashlib
OUT=HERE/'v8_results'
INPUT=HERE/'v8_cache'

def center_frames():
    for file in sorted(OLD.glob('*/blind.json')):
        d=load(file)
        tag=d['name']
        if d.get('analysis_fps'):
            p=next(p for n,p,*_ in renal() if n=='robot_fat')
            centers={w['center'] for w in d['windows']}
            for i,f in enumerate(frames(p,d['source_size'],d['start'],d['n'])):
                if i in centers:
                    yield f'{tag}_{i}',cv.resize(f,d['analysis_size'],interpolation=cv.INTER_AREA)
        else:
            for w in d['windows']:
                i=w['center']
                pic=cv.imread(str(CACHE/tag/f'{i}.jpg'))
                assert pic is not None
                yield f'{tag}_{i}',pic

def synthetic_frames():
    from v6_challenge import trials,STUDY,source_c
    from semi_run import ROOT,read_source,inject,displacements,Fraction
    for key in 'ABC':
        folder=(STUDY if key=='C' else ROOT)/key
        d=load(folder/'source.json')
        j=d['n']//2
        f=(source_c() if key=='C' else read_source(key))[j]
        mask=np.load(folder/'tool.npz')['mask'][j]
        for code,rate,amp in trials(key):
            delta=displacements(d['n'],Fraction(d['rate']),rate,amp)[j]
            yield key+code,inject(f,np.float32(d['track'][j]),delta,mask)

def prepare():
    cv.setNumThreads(3)
    OUT.mkdir(exist_ok=True)
    INPUT.mkdir(exist_ok=True)
    net=VIP()
    manifest={}
    for source in (center_frames,synthetic_frames):
        for name,f in source():
            pred=net([f])[0]
            np.save(INPUT/(name+'.npy'),pred)
            cv.imwrite(str(INPUT/(name+'.png')),f)
            manifest[name]=dict(size=list(f.shape[:2][::-1]),sha=hashlib.sha256(f.tobytes()).hexdigest(),
                                area=float((pred>=128).mean()),peak=int(pred.max()))
        print(source.__name__,len(manifest),flush=True)
    save(OUT/'inputs.json',dict(model=net.sha,frames=manifest))
if __name__=='__main__':prepare()
