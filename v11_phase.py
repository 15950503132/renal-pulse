"""V11 experimental phase pooling. No anatomical priors, video IDs or labels."""
import numpy as np
import cv2 as cv
from v10_phase import spectrum,detect as baseline,clear_path
from v9_phase import trace,cycles
from v6_phase import paths_for

def tensor_pool(f,shape):
    """RMS of pairwise inner products of normalized 4-D quadratures.
    A sign reversal (opposing vessel flanks) preserves the outer product.
    No individual spectral-peak threshold is applied before spatial pooling.
    """
    x,y=(f['ref']//8).astype(int).T
    valid=f['ok']
    def pool(a):
        field=np.zeros((*shape,a.shape[1]),np.float32)
        field[y[valid],x[valid]]=a[valid]
        return cv.GaussianBlur(field,(9,9),1.45,borderType=cv.BORDER_CONSTANT)[y,x]
    grid=np.zeros(shape,np.float32)
    grid[y[valid],x[valid]]=1
    mass=cv.GaussianBlur(grid,(9,9),1.45,borderType=cv.BORDER_CONSTANT)[y,x]
    z=f['coeff']
    u=np.concatenate([z.real,z.imag],axis=2)
    u*=np.sqrt(f['fit']/((u*u).sum(2)+1e-12))[:,:,None]
    # Frobenius norm of the pooled symmetric tensor; count off-diagonals twice.
    power=np.zeros_like(f['fit'])
    for i in range(4):
        for j in range(i+1):
            a=pool((u[:,:,i]*u[:,:,j]).T).T
            power+=(1 if i==j else 2)*a*a
    return np.sqrt(power)/mass.clip(.65),mass

def region(f,info,reference=None,relaxed=False):
    if reference is not None and not 45<=reference<=150:raise ValueError('invalid rate')
    p=f['ref']
    pooled,mass=tensor_pool(f,info['shape'])
    duration=len(f['t'])/info['fps']
    k=pooled.argmax(0)
    freq=f['freqs'][k]
    strength=pooled.max(0)
    peak=f['freqs'][f['fit'].argmax(0)]
    cutoff=(.16 if relaxed else .22)+max(0,6-duration)*.01
    ok=(f['ok']&(mass>.59)&(freq>=45)&(freq<=150)&(strength>=cutoff)&(freq*duration>=240))
    if reference is not None:ok&=abs(freq-reference)<=6
    candidates=[]
    visited=[]
    for i in np.argsort(-strength):
        if not ok[i]:continue
        r=int(freq[i])
        if any(np.linalg.norm(a-p[i])<24 and abs(b-r)<=6 for a,b in visited):continue
        visited.append((p[i],r))
        if len(visited)>24:break
        z=f['coeff'][k[i]]
        fit=f['fit'][k[i]]
        norm=np.linalg.norm(z,axis=1)
        if ((abs(peak-r)<=6)&(fit>.24)).mean()>.20:continue
        d=np.linalg.norm(p-p[i],axis=1)
        # A dispersed background peak can look locally coherent at many sites.
        # Require spatial contrast against distant tissue, even for a strong peak.
        remote=f['ok']&(d>60)
        if remote.sum()<40:continue
        if (fit[remote]>.20).mean()>.06:continue
        if pooled[k[i],remote].max()>.75*strength[i]:continue
        support=f['ok']&(fit>.14)&(norm>.016)&(norm<3.5)&(abs(peak-r)<=8)
        local=support&(d<=24)
        if local.sum()<7:continue
        seed=(fit*local*np.exp(-(d/20)**2)).argmax()
        unit=z/(norm[:,None]+1e-9)
        dot=(unit*unit[seed].conj()).real.sum(1)
        core=local&(abs(dot)>.77)
        if core.sum()<7 or np.median(fit[core])<cutoff*.84:continue
        same=support&(abs(dot)>.77)&(d<=56)
        center=p[i]
        for radius in (36,44):
            group=same&(np.linalg.norm(p-center,axis=1)<=radius)
            if group.sum()<7:break
            weight=fit[group]**2 * dot[group]**2
            xy=np.average(f['paths'][:,group],axis=1,weights=weight)
            center=xy[len(xy)//2]
        if group.sum()<7 or np.linalg.norm(center-p[i])>30 or not clear_path(xy,info):continue
        # Only aggregate phase-consistent motion, flipping genuinely opposed vectors.
        v=np.average(f['v'][:,group]*np.sign(dot[group])[None,:,None],axis=1,weights=weight)
        demod=cycles(v[:,None],f['t'],r)
        if demod is None:continue
        mean,coherence,fraction,n=demod
        if coherence[0]<(.32 if relaxed else .42) or fraction[0]<.74:continue
        if any(np.linalg.norm(center-[q['x'],q['y']])<50 for q in candidates):continue
        candidates.append(dict(x=float(center[0]),y=float(center[1]),xy=xy.round(3).tolist(),
                 bpm=r,score=float(strength[i]),coherence=float(coherence[0]),cycles=n,
                 support=int(core.sum()),opposed=int((dot[group]<0).sum()),method='region',
                 line=trace(f,info,p[seed],r,mean[0])))
        if len(candidates)==3:break
    return candidates

def detect(f,info,reference=None):
    found=baseline(f,info,reference)
    if found:return [dict(s,method='v10') for s in found]
    return region(f,info,reference)

def window(data,reference=None):
    info,status=paths_for(**data)
    if info is None or info['valid'].sum()<60:
        return dict(status=status if info is None else 'coverage',spots=[])
    spots=detect(spectrum(info),info,reference)
    return dict(status='candidate' if spots else 'quiet',seconds=info['seconds'],spots=spots)
