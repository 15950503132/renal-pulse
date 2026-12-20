"""Local affine motion field from independently tracked tissue points."""
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from detector import FPS, WINDOW, features, score_paths, similarity, Result


def track_pair(a,b,p):
    opts=dict(winSize=(21,21),maxLevel=3,criteria=(3,20,.01))
    q,ok,err=cv.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    back,ok2,_=cv.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    h,w=a.shape
    x,y=np.rint(q).astype(int).T
    fb=np.linalg.norm(back-p,axis=1)
    gray=b[y.clip(0,h-1),x.clip(0,w-1)]
    good=((ok.ravel()>0)&(ok2.ravel()>0)&(fb<.85)&(err.ravel()<18)
          &(gray>20)&(gray<240)&(x>12)&(x<w-12)&(y>12)&(y<h-12))
    return q,good


def trajectories(grays):
    """Grow both directions symmetrically. Never interpolate across lost frames."""
    mid=WINDOW//2
    h,w=grays[0].shape
    pts=features(grays[mid])
    if pts is None or len(pts)<60:
        return None,'texture'
    valid=((pts[:,0]>.1*w)&(pts[:,0]<.9*w)&(pts[:,1]>.08*h)&(pts[:,1]<.84*h))
    minimum=max(60,int(np.ceil(.12*len(pts))))
    paths=np.zeros((WINDOW,len(pts),2),np.float32)
    paths[mid]=pts
    short=None
    for radius in range(1,mid+1):
        for j,sign in ((mid-radius,-1),(mid+radius-1,1)):
            if j==mid:
                continue
            i=j-sign
            if valid.sum()<minimum:
                return short,'coverage'
            q,ok=track_pair(grays[i],grays[j],paths[i,valid])
            if ok.mean()<.30:
                return short,'unstable'
            paths[j,valid]=q
            valid[valid]=ok
        if valid.sum()<minimum:
            return short,'coverage'
        if radius==40:
            short=paths[20:100,valid].copy()
    return paths[:,valid], 'ok'


def fit_field(dx,dy,values,weights):
    """Intercept of a weighted local 2D affine fit with a ridge on the slopes."""
    total=weights.sum(axis=2,keepdims=True)
    weights=weights/np.maximum(total,1e-7)
    mx=(weights*dx).sum(axis=2)
    my=(weights*dy).sum(axis=2)
    x=dx-mx[...,None]
    y=dy-my[...,None]
    xx=(weights*x*x).sum(axis=2)+.045
    yy=(weights*y*y).sum(axis=2)+.045
    xy=(weights*x*y).sum(axis=2)
    det=xx*yy-xy*xy
    a=(mx*yy-my*xy)/det
    b=(my*xx-mx*xy)/det
    interp=weights*(1-a[...,None]*x-b[...,None]*y)
    return (interp[...,None]*values).sum(axis=2)


def compensate(paths,prob):
    # Global motion followed by a continuous, spatially varying affine field.
    mid=len(paths)//2
    n=len(paths[0])
    ref=paths[mid]
    motion=np.empty_like(paths[1:])
    for k in range(len(motion)):
        matrix,inliers=similarity(paths[k],paths[k+1])
        if matrix is None or inliers.mean()<.35 or not .92<np.linalg.norm(matrix[0,:2])<1.08:
            return None
        motion[k]=paths[k+1]-cv.transform(paths[k,:,None,:],matrix)[:,0]
    if np.any(np.ptp(ref,axis=0)<[128,72]):
        return None
    # The target is held out from its own motion model. Context must remain
    # near the same tissue patch through time, with at least six neighbours.
    _,nb=cKDTree(ref).query(ref,k=min(n,48))
    nb=nb[:,1:]
    local=np.empty_like(motion)
    fused=np.empty_like(motion)
    valid=np.ones(n,bool)
    x,y=np.rint(paths/2).astype(int).T
    vip=prob[np.arange(len(paths))[:,None],y.T.clip(0,prob.shape[1]-1),
             x.T.clip(0,prob.shape[2]-1)].astype(np.float32)/255
    for s in range(0,len(motion),12):
        span=slice(s,min(s+12,len(motion)))
        pos=paths[span]
        rel=(pos[:,nb]-pos[:,:,None])/60.
        dx,dy=rel[...,0],rel[...,1]
        r2=dx*dx+dy*dy
        context=(r2>=(25/60)**2)&(r2<=(115/60)**2)
        valid &= (context.sum(axis=2)>=6).all(axis=0)
        values=motion[span][:,nb]
        # Robust spatial weights suppress independently moving points.
        err2=(values**2).sum(axis=3)
        weights=context*np.exp(-.5*r2)/(1+err2/2.25)
        local[span]=motion[span]-fit_field(dx,dy,values,weights)
        guided=weights*(1-.8*vip[span][:,nb])
        fused[span]=motion[span]-fit_field(dx,dy,values,guided)
    if valid.sum()<40:
        return None
    return paths[:,valid],motion[:,valid],local[:,valid],fused[:,valid],vip[:,valid]


def analyze_window(grays,prob,hr=None,roi=(0,0,1,1)):
    if len(grays)!=WINDOW or len(prob)!=WINDOW:
        raise ValueError('Expected aligned 6-second window')
    h,w=grays[0].shape
    still=0
    for a,b in zip(grays,grays[1:]):
        delta=cv.absdiff(a[h//6:5*h//6:3,w//6:5*w//6:3],b[h//6:5*h//6:3,w//6:5*w//6:3])
        still=still+1 if delta.mean()<.12 else 0
        if still>=FPS:
            return Result('frozen'),dict(seconds=0)
    paths,why=trajectories(grays)
    if paths is None:
        return Result(why),dict(seconds=0)
    offset=(WINDOW-len(paths))//2
    data=compensate(paths,prob[offset:offset+len(paths)])
    if data is None:
        return Result('coverage'),dict(seconds=0)
    paths,rigid,local,fused,vip=data
    x,y,rw,rh=roi
    ref=paths[len(paths)//2]
    inside=np.all((ref>=[x*w,y*h])&(ref<[(x+rw)*w,(y+rh)*h]),axis=1)
    if inside.sum()<12:
        return Result('coverage',int(inside.sum())),dict(seconds=0)
    details=dict(seconds=len(paths)//FPS,tracks=int(inside.sum()),variants={})
    for label,delta in zip(('rigid','local','fusion'),(rigid,local,fused)):
        d=np.zeros_like(paths)
        d[1:]=np.cumsum(delta,axis=0)
        r=score_paths(paths,d,ref,inside,hr)
        details['variants'][label]=dict(status=r.status,spots=len(r.spots),
            median_step_px=float(np.median(np.linalg.norm(delta[:,inside],axis=2))))
    # Overlap is a conflict flag, not evidence for an artery. No veto either.
    flags=[]
    for spot in r.spots:
        near=np.linalg.norm(paths-spot.xy[:,None],axis=2)<spot.radius
        flags.append(round(float((vip[near]>=.5).mean()),4) if near.any() else None)
    details['vip_track_fraction']=flags
    return r,details
