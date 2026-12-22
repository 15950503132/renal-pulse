"""V10 exploratory common-motion rejection on tracked wavelet residuals."""
import numpy as np
import cv2 as cv
from v6_phase import enhance, paths_for
from v9_phase import trace

def mm(a,b):
    return np.einsum('ij,jk->ik',a,b,optimize=False)

def spectrum(info,whiten=True):
    paths,p,v,ok=enhance(info)
    n,m,_=v.shape
    t=(np.arange(n)-n//2)/info['fps']
    rates=np.arange(30,211,2)
    phase=2*np.pi*rates[:,None]*t/60
    x=np.stack([np.cos(phase),np.sin(phase)],axis=1).reshape(-1,n)
    x-=x.mean(1,keepdims=True)
    y=v.reshape(n,-1).astype(float)
    # Fit shared temporal covariance with a bound on the influence of each track.
    if whiten:
        energy=(v**2).mean(axis=(0,2))
        scaled=y/np.sqrt(np.repeat(energy+np.median(energy)*.25+1e-8,2))
        cov=mm(scaled,scaled.T)/(2*m)
        success,d,u=cv.eigen(cov)
        if not success:raise ValueError('eigen')
        w=mm(u.T,u/np.sqrt(1+d.clip(0)/3))
        x=mm(x,w)
        y=mm(w,y)
    # Orthogonalize the transformed cosine and sine at each trial rate.
    c=x[::2]; s=x[1::2]
    a=np.linalg.norm(c,axis=1)
    c/=a[:,None]
    b=(s*c).sum(1)
    s-=b[:,None]*c
    e=np.linalg.norm(s,axis=1)
    s/=e[:,None]
    z=mm(x,y).reshape(len(rates),2,m,2)
    power=(y**2).reshape(n,m,2).sum((0,2))
    fit=(z**2).sum((1,3))/(power+1e-9)
    sine=z[:,1]/e[:,None,None]
    coeff=(z[:,0]-sine*b[:,None,None])/a[:,None,None]-1j*sine
    return dict(paths=paths,ref=p,v=v,ok=ok,t=t,freqs=rates,fit=fit,coeff=coeff)

def clear_path(xy,info):
    h,w=info['shape']
    x,y=np.floor(xy/8).astype(int).T
    start=(len(info['masks'])-len(xy))//2
    return (start>=0 and ((x>=0)&(x<w)&(y>=0)&(y<h)).all()
            and info['fov'][y,x].all()
            and not info['masks'][start+np.arange(len(xy)),y,x].any())

def detect(f,info,reference=None):
    """Select peaks without reference first. A reference can only veto a measured rate."""
    if reference is not None and not 45<=reference<=150:
        raise ValueError('reference outside search band')
    p=f['ref']
    k=f['fit'].argmax(0)
    rates=f['freqs'][k]
    ids=np.arange(len(k))
    fit=f['fit'][k,ids]
    vec=f['coeff'][k,ids]
    amp=np.linalg.norm(vec,axis=1)
    unit=vec/np.maximum(amp[:,None],1e-8)
    duration=len(f['t'])/info['fps']
    # Shorter windows have fewer temporal degrees of freedom.
    cutoff=.45+.06*max(0,6-duration)
    eligible=(f['ok']&(rates>=45)&(rates<=150)&(rates*duration>=240)
              &(amp>.018)&(amp<3.5)&(fit>cutoff-.16))
    if reference is not None:eligible&=abs(rates-reference)<=6
    spots=[]
    for i in np.argsort(-fit):
        if fit[i]<cutoff:break
        if not eligible[i]:continue
        if any(np.hypot(s['x']-p[i,0],s['y']-p[i,1])<56 for s in spots):continue
        same=abs(rates-rates[i])<=4
        if (same&(fit>.30)).mean()>.20:continue
        dist=np.linalg.norm(p-p[i],axis=1)
        alignment=(unit*unit[i].conj()).real.sum(1)
        good=eligible&same
        core=good&(dist<=23)&(alignment>.78)
        if core.sum()<4 or np.median(fit[core])<cutoff-.10:continue
        # Opposing flanks of an expanding ribbon can be equally strong.
        # Include only nearby, phase-aligned or antiphase tracks.
        center=p[i]
        for radius in (40,56,56):
            near=np.linalg.norm(p-center,axis=1)<=radius
            group=good&near&(dist<=76)&(abs(alignment)>.76)
            if group.sum()<4:break
            weights=(fit[group]-cutoff+.2)**2
            xy=np.average(f['paths'][:,group],axis=1,weights=weights)
            center=xy[len(xy)//2]
        if group.sum()<4 or np.linalg.norm(center-p[i])>40:continue
        if not clear_path(xy,info):continue
        if any(np.hypot(s['x']-center[0],s['y']-center[1])<50 for s in spots):continue
        rate=int(np.median(rates[core]))
        if rate*duration<240:continue
        line=trace(f,info,p[i],rate,vec[i]*np.exp(-1j*np.pi*rate/(60*info['fps'])))
        spots.append(dict(x=float(center[0]),y=float(center[1]),bpm=rate,
                    score=float(fit[i]),support=int(core.sum()),line=line,
                    xy=xy.round(3).tolist()))
        if len(spots)==3:break
    return spots

def window(data,reference=None):
    info,status=paths_for(**data)
    if info is None or info['valid'].sum()<60:
        return dict(status=status if info is None else 'coverage',spots=[])
    spots=detect(spectrum(info),info,reference)
    return dict(status='candidate' if spots else 'quiet',spots=spots,seconds=info['seconds'])
