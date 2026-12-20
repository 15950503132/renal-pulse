"""Exploratory opposed-motion localisation. No annotations or later frames are read here."""
import numpy as np
import cv2 as cv
from v6_phase import enhance,paths_for
from v61 import analyze
from v7_collect import CACHE,OUT,load,save,renal


def opposed(info):
    path,ref,v,quality=enhance(info)
    n=len(path)
    idx=np.full(info['shape'],-1,int)
    x,y=(ref//8).astype(int).T
    idx[y,x]=np.arange(len(ref))
    idx[~info['fov']]=-1
    t=(np.arange(n)-n//2)/info['fps']
    win=np.hanning(n)
    result=[]
    heat=np.zeros(info['shape'],np.float32)
    # Look for opposed displacement normal to a hypothetical local axis.
    # Average three neighbouring tracks on either side, keeping only pairs
    # physically observed throughout this same window.
    for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
        norm=np.hypot(dx,dy)
        u=np.float32([dx,dy])/norm
        def neighbours(sign):
            ids=[]
            for shift in (-1,0,1):
                a=x+sign*2*dx-shift*dy
                b=y+sign*2*dy+shift*dx
                ids.append(idx[b.clip(0,len(idx)-1),a.clip(0,idx.shape[1]-1)])
            return np.stack(ids,axis=1)
        l,r=neighbours(-1),neighbours(1)
        z=np.where(quality&(l.min(1)>=0)&(r.min(1)>=0))[0]
        if not len(z):continue
        transverse=(v*u).sum(2)
        a=transverse[:,l[z]].mean(2)
        b=transverse[:,r[z]].mean(2)
        diff=(b-a)/2
        spectrum=np.fft.rfft(win[:,None]*diff,n=round(30*info['fps']),axis=0)
        peak=np.abs(spectrum[15:106]).argmax(0)+15
        bpm=2*peak
        osc=np.exp(-2j*np.pi*t[:,None]*bpm/60)
        def iq(q):return 2*(q*osc*win[:,None]).sum(0)/win.sum()
        c,d=iq(a),iq(b)
        opposition=-2*(c*d.conj()).real/(abs(c)**2+abs(d)**2+1e-9)
        response=iq(diff)
        fit=abs(response)**2/(2*(diff**2*win[:,None]).sum(0)/win.sum()+1e-8)
        blocks=np.stack([s.mean(0) for s in np.array_split(diff*osc,3)])
        z0=blocks.mean(0)
        stable=(2*(blocks*z0.conj()).real/(abs(blocks)**2+abs(z0)**2+1e-8)).min(0)
        valid=(bpm>=45)&(bpm<=150)&(bpm*n>=240*info['fps'])&(opposition>.65)&(abs(response)>.07)&(fit>.58)&(stable>.62)
        score=opposition*fit*stable*np.sqrt(abs(response))
        for j in np.where(valid)[0]:
            site=z[j]
            heat[y[site],x[site]]=max(heat[y[site],x[site]],score[j])
            result.append((float(score[j]),int(site),int(bpm[j]),dx,dy,float(opposition[j]),float(fit[j])))
    result.sort(reverse=True)
    spots=[]
    for score,i,bpm,dx,dy,opp,fit in result:
        group={q[1] for q in result if q[3:5]==(dx,dy) and abs(q[2]-bpm)<=6 and np.linalg.norm(ref[q[1]]-ref[i])<=20}
        if len(group)<3:continue
        xy=path[:,sorted(group)].mean(1)
        center=xy[n//2]
        if any(np.linalg.norm(center-[p['x'],p['y']])<55 for p in spots):continue
        ix,iy=(xy//8).astype(int).T
        offset=(len(info['masks'])-n)//2
        if info['masks'][offset+np.arange(n),iy,ix].any() or not info['fov'][iy,ix].all():continue
        spots.append(dict(x=float(center[0]),y=float(center[1]),bpm=bpm,xy=xy.round(2).tolist(),normal=[dx,dy],
                          opposition=opp,fit=fit,support=len(group),score=score,radius=22))
        if len(spots)==3:break
    return spots,heat


def window(data):
    r=analyze(data,np.ones(2,dtype='f'))
    info=None
    if r['status'] in ('quiet','candidate'):
        info,_=paths_for(**data)
        r['opposed'],heat=opposed(info)
    else:
        heat=np.zeros(data['raw'].shape[1:3],'f')
        r['opposed']=[]
    return r,heat


def matches(a,b,step=40):
    x=np.asarray(a['xy']);y=np.asarray(b['xy'])
    mid=min(len(x),len(y))//2
    if abs(a['bpm']-b['bpm'])>6 or mid*2-step<40:return None
    # Only compare observations at identical times in the original stream.
    i=np.arange(step-mid,mid)
    d=np.linalg.norm(x[len(x)//2+i]-y[len(y)//2+i-step],axis=1)
    return float(np.median(d)) if np.median(d)<=20 else None


def process(name):
    f=CACHE/name
    out=OUT/name
    out.mkdir(parents=True,exist_ok=True)
    if (out/'blind.json').exists():return
    meta=load(f/'meta.json')
    with np.load(f/'data.npz') as z:arrays=dict(z)
    rows=[];maps=[]
    fps=meta.get('analysis_fps',20)
    n=6*fps
    for k in range(0,meta['n']-n+1,2*fps):
        data={s:v[k:k+n-int(s in ('raw','changes'))] for s,v in arrays.items()}
        r,heat=window(dict(data,fps=float(fps)))
        r.update(center=k+n//2,source_s=round(meta['start']+(k+n//2)/fps,5))
        for method in ('spots','opposed'):
            for spot in r[method]:
                spot['repeat']=False
                if rows:
                    for prev in rows[-1][method]:
                        error=matches(prev,spot,2*fps)
                        if error is not None:
                            prev['repeat']=spot['repeat']=True
                            spot['previous_offset']=error
        rows.append(r);maps.append(heat)
    np.savez_compressed(out/'response.npz',heat=maps)
    save(out/'blind.json',dict(**meta,windows=rows))
    print(name,len(rows),sum(r['status'] in ('quiet','candidate') for r in rows),
          sum(len(r['spots']) for r in rows),sum(len(r['opposed']) for r in rows),flush=True)


if __name__=='__main__':
    cv.setNumThreads(2)
    for name,*_ in renal():process(name)
    for f in sorted(CACHE.glob('[DV]??/meta.json')):process(f.parent.name)
