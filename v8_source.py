"""Blind estimation of a compact periodic surface displacement. No anatomical labels or rate input."""
import numpy as np
import cv2 as cv
from v6_phase import paths_for,features

def seeds(f,seconds):
    """Require neighbouring phase vectors with matching sign and spectrum."""
    v=f['v']
    idx=f['amp'].argmax(0)
    ids=np.arange(len(idx))
    hz=f['freqs'][idx]
    a=f['amp'][idx,ids]
    fit=f['fit'][idx,ids]
    iq=v*np.exp(-2j*np.pi*f['t'][:,None]*hz/60)[:,:,None]
    parts=np.stack([b.mean(0) for b in np.array_split(iq,3)])
    z=parts.mean(0)
    stability=(2*(parts*z.conj()).real.sum(2)/((abs(parts)**2+abs(z)**2).sum(2)+1e-7)).min(0)
    ok=f['ok']&(hz>=45)&(hz<=150)&(hz*seconds>=240)&(a>.043)&(a<3.5)&(fit>.40)&(stability>.51)
    strength=fit*stability*np.sqrt(a)
    picked=[]
    for i in np.argsort(-strength):
        if not ok[i]:continue
        if np.mean((abs(hz-hz[i])<=6)&(fit>.38))>.24:continue
        j=np.where(ok&(np.linalg.norm(f['ref']-f['ref'][i],axis=1)<=25)&(abs(hz-hz[i])<=4))[0]
        sim=(z[j]*z[i].conj()).real.sum(1)/(np.linalg.norm(z[j],axis=1)*np.linalg.norm(z[i])+1e-9)
        j=j[sim>.76]
        if len(j)<4:continue
        q=np.average(f['ref'][j],axis=0,weights=strength[j]**2)
        rate=int(np.median(hz[j]))
        if any(np.linalg.norm(q-o[0])<44 for o in picked):continue
        picked.append((q,rate,len(j),float(np.median(fit[j]))))
        if len(picked)==10:break
    return picked

def remove_affine(basis,x):
    # Project against an orthonormal basis for translation and spatial slopes.
    result=x.copy()
    vectors=[]
    for b in basis.T:
        for u in vectors:b=b-u*np.sum(b*u)
        norm=np.sqrt((b*b).sum())
        if norm<1e-9:continue
        b=b/norm
        vectors.append(b)
        result-=b[:,None]*np.einsum('i,ij->j',b,result)
    return result

def solve(f,info,seed,rate):
    """At each trial center and width, fit an affine nuisance field plus one complex Gaussian vector."""
    scale=np.array(info['shape'][::-1])*8/np.array([640.,360.])
    pts=f['ref']/scale
    q=seed/scale
    ids=np.where((np.linalg.norm(pts-q,axis=1)<78)&f['ok'])[0]
    if len(ids)<64:return None
    p=pts[ids]
    mid=p-q
    basis=np.column_stack((np.ones(len(ids)),mid/65))
    path=f['paths'][:,ids]/scale
    t=f['t']
    n=len(t)
    w=np.hanning(n-1)
    v=np.diff(path,axis=0)
    v-=v.mean(0)
    osc=np.exp(-2j*np.pi*t[:-1]*rate/60)
    iq=2*np.einsum('t,tij->ij',w*osc,v)/w.sum()
    field=remove_affine(basis,np.column_stack([iq.real,iq.imag]))
    energy=(field**2).sum()
    if energy<1e-8:return None
    grid=p[np.linalg.norm(mid,axis=1)<=30]
    if not len(grid):return None
    dist2=((p[:,None]-grid)**2).sum(2)
    widths=np.array([13.,20.,30.])
    template=np.exp(-dist2[:,:,None]/(2*widths**2)).reshape(len(p),-1)
    h=remove_affine(basis,template)
    norm=(h*h).sum(0)
    coef=np.einsum('nt,nj->tj',h,field)
    r2=(coef*coef).sum(1)/np.maximum(energy*norm,1e-12)
    r2[norm<2]=0
    scores=r2.reshape(len(grid),-1).max(1)
    if scores.max()<.26:return None
    best=int(r2.argmax())
    ix,iw=divmod(best,len(widths))
    sigma=widths[iw]
    distance=np.linalg.norm(p-grid[ix],axis=1)
    ring=p[(distance>=sigma)&(distance<2.4*sigma)]-grid[ix]
    bins=np.floor((np.arctan2(ring[:,1],ring[:,0])+np.pi)*4/np.pi).astype(int)%8
    if len(set(bins))<6:return None
    # Sub-grid estimate from adjacent peaks. Spread is a sensitivity diagnostic.
    weight=scores**7*(np.linalg.norm(grid-grid[ix],axis=1)<14)
    center=np.average(grid,0,weights=weight)
    spread=float(np.sqrt(np.average(((grid-center)**2).sum(1),weights=scores**5)))
    if spread>20:return None
    # Time test on the amplitude estimate, independent of vessel segmentation.
    u=np.einsum('tij,i->tj',v,h[:,best]/norm[best])
    win=np.hanning(len(u))
    fr=np.arange(30,211,2)
    spectrum=np.exp(-2j*np.pi*fr[:,None]*t[None,:-1]/60)
    amps=np.linalg.norm(2*np.einsum('ij,jk->ik',spectrum*win,u)/win.sum(),axis=1)
    k=amps.argmax()
    if abs(fr[k]-rate)>6:return None
    phase=spectrum[k]
    parts=np.stack([a.mean(0) for a in np.array_split(u*phase[:,None],3)])
    avg=parts.mean(0)
    coherence=float((2*(parts*avg.conj()).real.sum(1)/((abs(parts)**2+abs(avg)**2).sum(1)+1e-10)).min())
    if coherence<.45:return None
    amp=float(amps[k]/(2*np.sin(np.pi*fr[k]/(60*info['fps']))))
    if amp<.10:return None
    # Track fitted center using local displacements, with an explicit center-frame constraint.
    offsets=path-p
    weights=np.exp(-((p-center)**2).sum(1)/(2*10**2))
    xy=(center+np.average(offsets,axis=1,weights=weights))*scale
    x,y=(xy//8).astype(int).T
    start=(len(info['masks'])-len(x))//2
    if not ((x>=0)&(x<info['shape'][1])&(y>=0)&(y<info['shape'][0])).all():return None
    if not info['fov'][y,x].all() or info['masks'][start+np.arange(n),y,x].any():return None
    return dict(x=float(xy[n//2,0]),y=float(xy[n//2,1]),bpm=int(fr[k]),r2=float(scores.max()),
                stability=coherence,amp=amp,width=float(sigma),spread=spread,xy=xy.round(3).tolist())

def analyze(data):
    info,status=paths_for(**data)
    if info is None:return dict(status=status,spots=[],seeds=0)
    if info['valid'].sum()<60:return dict(status='coverage',spots=[],seeds=0)
    f=features(info)
    initial=seeds(f,info['seconds'])
    results=[]
    for q,rate,count,fit in initial:
        s=solve(f,info,q,rate)
        if s is None:continue
        s.update(support=count,fit=fit,seed=q.tolist(),score=float(s['r2']*s['stability']*fit*min(1.,count/8)**.5))
        results.append(s)
    return dict(status='candidate' if results else 'quiet',seeds=len(initial),spots=results)

def rank(spots,prior=None,grid=(640,360)):
    """The vessel prior can adjust ordering only. Never use it to create or move a center."""
    output=[]
    for s in spots:
        xy=np.array([s['x'],s['y']])/grid
        weight=0.
        if prior is not None:
            h,w=prior.shape
            ix,iy=np.rint(xy*[w,h]-.5).astype(int)
            patch=prior[max(0,iy-h//24):iy+h//24+1,max(0,ix-w//40):ix+w//40+1]
            if patch.size:weight=float(np.percentile(patch,90)/255.)
        output.append(dict(s,vip=weight,rank_score=s['score']*(1+.25*weight)))
    picked=[]
    for s in sorted(output,key=lambda x:-x['rank_score']):
        if any(np.linalg.norm((np.array([s['x'],s['y']])-[p['x'],p['y']])/grid*[640,360])<50 for p in picked):continue
        picked.append(s)
        if len(picked)==3:break
    return picked
