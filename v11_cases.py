"""Generate local paired inputs once, without scoring or access to predictions."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import cv2 as cv
from v10_challenge import (ROOT,CLIPS,CASES,extract,target,deform,renal,frames,
                           load,save,Hybrid,mask_grid,paths_for)
CACHE=ROOT/'v11_cache'
OUT=ROOT/'v11_results'
# New time ranges in two previously studied source videos. Fixed before scoring.
NEW=[('robot_fat',193),('robot_fat',217),('robot_early',129),('robot',119),
     ('fox',534),('fox',550),('fox',562)]
FACTORS=[('zero',0,0),('transient',0,2.5)]+[(k,r,a) for k in ('shift','expand')
         for r in (82,109) for a in (.8,2.4)]

def generate(new):
    cv.setNumThreads(3)
    CACHE.mkdir(exist_ok=True)
    sources={k:p for k,p,*_ in renal()}
    engine=Hybrid()
    hd=None
    for j,(name,center) in enumerate(NEW if new else CLIPS):
        key=f'{name}_{center}'
        path=CACHE/(key+'.json')
        if path.exists():continue
        if name=='fox':
            from hd_phase import HD
            from v6_cache import get_case
            size=(1920,1080)
            if hd is None:hd=HD(size)
            fps=30000/1001
            sources[name]=ROOT/'public_hilum'/'index.bin'
        else:
            meta=load(ROOT/'v7_cache'/name/'meta.json')
            fps=meta['source_fps']
            size=meta['source_size']
        scale=size[0]/640 if name=='fox' else 1.
        def measure(seq):
            if name=='fox':return get_case(hd,iter(seq),fps)
            return extract(engine,seq,fps)
        n=2*round(fps*3)
        images=list(frames(sources[name],size,center-n/(2*fps),n))
        data=measure(images)
        info,status=paths_for(**data)
        digest=hashlib.sha256(b''.join(im.tobytes() for im in images)).hexdigest()
        if not new:
            prev=load(ROOT/'v10_results'/(name+'.json'))
            assert digest==prev['decoded_sha256']
        record=dict(key=key,decoded_sha256=digest,width=size[0],status=status,cases=[])
        if info is None or info['valid'].sum()<60:
            record['status']=status if info is None else 'coverage'
            save(path,record)
            print(key,'excluded',record['status'],flush=True)
            continue
        pts=(target(info,n)+.5)*scale-.5
        if not new:np.testing.assert_allclose(pts[n//2],prev['target'])
        record.update(target=pts[n//2].tolist(),scale=scale)
        masks=mask_grid(data['scores'],(256,144))
        angle=np.deg2rad(32+43*j if new else 17+31*j)
        for i,(k,r,a) in enumerate(FACTORS if new else CASES):
            dst=CACHE/(key+'_'+str(i)+'.npz')
            if k=='zero':item,reason=info,status
            else:
                seq=deform(images,pts,masks,fps,angle,k,r,a)
                item,reason=paths_for(**measure(seq))
                del seq
            if item is not None and item['valid'].sum()<60:item,reason=None,'coverage'
            if item is not None:np.savez_compressed(dst,**item)
            record['cases'].append(dict(name=dst.name,kind=k,rate=r,amp=a,status=reason))
            print(key,i,reason,flush=True)
        save(path,record)
        del images
if __name__=='__main__':
    generate(False)
    generate(True)
