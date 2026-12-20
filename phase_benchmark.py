"""Paired phantom benchmark. Fixed seeds separate from development texture 55."""
import csv
import json
import cv2 as cv
import numpy as np
from detector import WINDOW
from deform import analyze_window
from phantom import generate
from phase_run import OUT
from wave_phase import PhaseBank,prepare_fields,analyze_phase

# Positive cases vary amplitude, frequency and deformation independently.
POS=[(54,.45,0),(78,.25,0),(78,.15,0),(120,.65,0),(144,.35,0),
     (66,.55,6),(78,1.15,6),(96,.35,6),(120,.65,4),(90,.20,3)]
NEG=[('local',78,0,0),('local',78,0,6),('global',78,1.15,0),('diffuse',78,1.15,0),
     ('light',78,1.15,0),('transient',78,1.15,0),('local',24,1.15,0),('local',180,.8,0)]


def measure(r,sec,center,target,positive):
    mid=[s.xy[len(s.xy)//2] for s in r.spots]
    dist=[float(np.linalg.norm(p-center)) for p in mid]
    ix=int(np.argmin(dist)) if dist else None
    freq=float(r.spots[ix].bpm) if dist else None
    hit=bool(positive and dist and dist[ix]<=20 and abs(freq-target)<=6)
    return dict(status=r.status,sec=sec,n=len(mid),hit=hit,
                distance=round(dist[ix],2) if dist else None,bpm=freq)


def benchmark(out=OUT):
    cv.setNumThreads(3)
    bank=PhaseBank()
    rows=[]
    for i,(mode,bpm,amp,warp) in enumerate([('local',*p) for p in POS]+NEG):
        seed=900+i
        images,truth=zip(*generate(6,bpm=bpm,amplitude=amp,deformation=warp,mode=mode,seed=seed))
        gray=[cv.cvtColor(im,cv.COLOR_BGR2GRAY) for im in images]
        # Synthetic texture has no anatomy: use neutral vessel scores.
        flow,meta=analyze_window(gray,np.zeros((WINDOW,180,320),np.uint8))
        phase,seconds=analyze_phase(gray,prepare_fields(bank,gray))
        positive=i<len(POS)
        r=dict(seed=seed,positive=positive,mode=mode,bpm=bpm,amp=amp,warp=warp,
               flow=measure(flow,meta['seconds'],truth[60],bpm,positive),
               phase=measure(phase,seconds,truth[60],bpm,positive))
        rows.append(r)
        print(seed,mode,bpm,amp,warp,r['flow']['status'],r['phase']['status'],flush=True)
    out.mkdir(exist_ok=True,parents=True)
    (out/'phantoms.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    with (out/'phantoms.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','positive','mode','bpm','amp','warp']+
                   [a+'_'+k for a in ['flow','phase'] for k in rows[0]['flow']])
        for r in rows:
            w.writerow(list(r.values())[:6]+list(r['flow'].values())+list(r['phase'].values()))


if __name__=='__main__':
    benchmark()
