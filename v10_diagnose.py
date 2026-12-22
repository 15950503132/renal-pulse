"""Post-hoc audit only. These target-aware measurements are never used for detection."""
import hashlib
import numpy as np
import cv2 as cv
from v10_challenge import (CLIPS,OUT,renal,Hybrid,frames,freeze,extract,load,
                           paths_for,mask_grid,deform,target,spectrum,detect)
from v10_eval import write_table

def diagnostic(f,info,pt,rate,width):
    idx=f['fit'].argmax(0)
    peak=f['freqs'][idx]
    fit=f['fit'][idx,np.arange(len(idx))]
    near=np.linalg.norm(f['ref']-pt,axis=1)<=60*width/1920
    band=abs(f['freqs']-rate)<=6
    ok=near&f['ok']
    q=ok&(abs(peak-rate)<=6)
    cut=.45+.06*max(0,6-len(f['t'])/info['fps'])
    return dict(local_tracks=int(ok.sum()),matching_peaks=int(q.sum()),
                best_band_fit=float(f['fit'][band][:,ok].max()) if ok.any() else None,
                best_peak_fit=float(fit[q].max()) if q.any() else None,
                qualifying_seeds=int((q&(fit>=cut)).sum()),cutoff=cut)

def run():
    cv.setNumThreads(3)
    freeze()
    sources={k:p for k,p,*_ in renal()}
    engine=Hybrid()
    rows=[]
    for name,t in CLIPS:
        d=load(OUT/(name+'.json'))
        if d['status']!='ok':continue
        fps=d['fps']
        n=2*round(fps*3)
        images=list(frames(sources[name],d['size'],t-n/(2*fps),n))
        if hashlib.sha256(b''.join(im.tobytes() for im in images)).hexdigest()!=d['decoded_sha256']:
            raise ValueError('source mismatch')
        cv.imwrite(str(OUT/(name+'.png')),images[n//2])
        if all(case['v10'] for case in d['cases'] if case['rate']):continue
        base=extract(engine,images,fps)
        info,status=paths_for(**base)
        path=target(info,n)
        np.testing.assert_allclose(path[n//2],d['target'])
        mask=mask_grid(base['scores'],(256,144))
        for case in d['cases']:
            if case['v10'] or not case['rate']:continue
            k,r,a=case['kind'],case['rate'],case['amp']
            seq=deform(images,path,mask,fps,np.deg2rad(d['angle_deg']),k,r,a)
            data=extract(engine,seq,fps)
            info,status=paths_for(**data)
            f=spectrum(info)
            if detect(f,info):raise ValueError('replay mismatch')
            item=diagnostic(f,info,d['target'],r,d['size'][0])
            rows.append(dict(name=name,kind=k,rate=r,amp=a,**item))
            print(name,k,a,item,flush=True)
            del seq
        del images
    write_table(OUT/'misses.csv',rows)
if __name__=='__main__':run()
