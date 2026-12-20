"""Experimental V6, contrast-enhanced wavelet motion on tracked tissue."""
import numpy as np
import cv2 as cv
from detector import Result,Spot
from hybrid import follow,refine


def field_of_view(thumbs,shape):
    # Pixels continuously near black and connected to an edge are not tissue.
    # Fill small overlay gaps before forming the largest foreground component.
    u=np.median(thumbs[::max(1,len(thumbs)//18)],axis=0)
    opaque=cv.morphologyEx((u>17).astype('uint8'),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    cs,_=cv.findContours(opaque,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    valid=np.zeros_like(opaque)
    if cs:cv.drawContours(valid,[max(cs,key=cv.contourArea)],0,1,-1)
    dist=cv.distanceTransform(np.pad(valid,1),cv.DIST_L2,5)[1:-1,1:-1]
    # Keep an eight-pixel margin at width 320.
    return cv.resize((dist>=8).astype('f'),shape[::-1],interpolation=cv.INTER_AREA)>.95


def paths_for(raw,scores,changes,fps,thumbs,**unused):
    fps=float(fps)
    n=len(scores)
    still=0
    for v in changes:
        still=still+1 if v<.12 else 0
        if still>=round(fps):return None,'frozen'
    fields,masks=refine(raw,scores)
    shape=fields.shape[1:3]
    pair,reason=follow(fields,tuple(v*8 for v in shape),n,round(2*fps))
    if pair is None:return None,reason
    paths,d=pair
    fov=field_of_view(thumbs,shape)
    ix,iy=np.floor(paths/8).astype(int).transpose(2,0,1)
    valid=fov[iy,ix].all(0)
    sites=paths[len(paths)//2]
    return dict(path=paths,d=d,valid=valid,sites=sites,fps=float(fps),shape=shape,
                masks=masks,fov=fov,seconds=6 if len(paths)==n else 4),'ok'


def spatial(signal,sites,shape,sigma):
    # Normalised blur over the initial seed lattice; missing tracks have zero weight.
    # OpenCV accepts up to 512 channels. Each time point uses two channels.
    if len(signal)>256:
        pieces=[spatial(block,sites,shape,sigma) for block in np.array_split(signal,2)]
        return np.concatenate([v for v,_ in pieces]),pieces[0][1]
    i,j=(sites//8).astype(int).T
    mask=np.zeros(shape,'f')
    mask[j,i]=1
    def blur(x):return cv.GaussianBlur(x,(0,0),sigma,borderType=cv.BORDER_CONSTANT)
    mass=blur(mask)
    a=np.zeros((*shape,signal.shape[0]*2),'f')
    a[j,i]=signal.transpose(1,0,2).reshape(len(i),-1)
    b=blur(a)[j,i]/np.maximum(mass[j,i,None],.001)
    return b.reshape(len(i),len(signal),2).transpose(1,0,2),mass[j,i]


def enhance(info):
    fps=info['fps']
    keep=info['valid']
    paths,d=info['path'][:,keep],info['d'][:,keep]
    ref=info['sites'][keep]
    # Spatio-temporal difference of Gaussians. Narrow kernel suppresses
    # tracker jitter, wide kernel estimates neighbouring tissue movement.
    narrow,near=spatial(d,ref,info['shape'],.95)
    wide,broad=spatial(d,ref,info['shape'],3.8)
    z=(narrow-wide).astype('f')
    def time_blur(s):
        half=round(3*s*fps)
        return cv.GaussianBlur(z,(1,2*half+1),0,sigmaY=fps*s,borderType=cv.BORDER_REFLECT)
    signal=time_blur(.055)-time_blur(.25)
    signal-=signal.mean(0)
    return paths,ref,signal,(near>.46)&(broad>.24)


def features(info):
    paths,ref,v,ok=enhance(info)
    fps=info['fps']
    n=len(v)
    freqs=np.arange(30,211,2)
    t=(np.arange(n)-n//2)/fps
    window=np.hanning(n)
    osc=np.exp(-2j*np.pi*freqs[:,None]*t/60)
    phase=(osc*window*2/window.sum()).astype('complex64')
    coeff=np.einsum('kt,tnj->knj',phase,v,optimize=False)
    amplitude=np.sqrt((np.abs(coeff)**2).sum(2))
    power=(v**2).sum(2)
    rms2=(power*window[:,None]).sum(0)/window.sum()
    fit=amplitude**2/(2*rms2+1e-9)
    return dict(paths=paths,ref=ref,v=v,ok=ok,freqs=freqs,t=t,amp=amplitude,fit=fit,coeff=coeff)


def candidates(f,info,hr=None,roi=(0,0,1,1),bounds=None):
    """Blind spectral peak, or lock-in quadrature with external reference.
    A reported rate is always the measured peak, never the supplied rate.
    """
    ref,signal=f['ref'],f['v']
    amp,freqs,fit=f['amp'],f['freqs'],f['fit']
    paths=f['paths']
    idx=amp.argmax(axis=0)
    site=np.arange(len(ref))
    peak=freqs[idx]
    a=amp[idx,site]
    ratio=fit[idx,site]
    t=f['t']
    if hr is not None:
        phase=np.exp(-2j*np.pi*t[:,None]*hr/60)
        sig=2*(signal*phase[:,:,None]).mean(0)
        locked=np.linalg.norm(sig,axis=1)/(a+1e-6)
        rate=np.full(len(site),float(hr))
    else:
        locked=np.ones(len(site))
        rate=peak
    # Reject one-off movements using complex phase and amplitude consistency
    # in three independent time blocks.
    demod=signal*np.exp(-2j*np.pi*t[:,None]*rate/60)[:,:,None]
    blocks=np.stack([p.mean(0) for p in np.array_split(demod,3)])
    z=blocks.mean(0)
    stable=(2*(blocks*z.conj()).real.sum(2)/((abs(blocks)**2+abs(z)**2).sum(2)+1e-7)).min(0)
    ok=f['ok']&(peak>=45)&(peak<=150)&(peak*info['seconds']>=240)&(a<3)
    if hr is None:
        ok&=(ratio>.61)&(stable>.68)&(a>.066)
    else:
        ok&=(abs(peak-hr)<=6)&(locked>.66)&(ratio>.42)&(stable>.56)&(a>.05)
    h,w=np.array(info['shape'])*8
    x,y,rw,rh=roi
    ok&=((ref>=[x*w,y*h])&(ref<[(x+rw)*w,(y+rh)*h])).all(1)
    if bounds is not None:
        l,u,r,b=bounds
        ok&=((paths>=[l+4,u+4])&(paths<[r-4,b-4])).all((0,2))
    strength=ratio*stable*np.sqrt(a)
    picked=[]
    for i in np.argsort(-strength):
        if not ok[i]:continue
        # A common-rate motion across a large fraction of the view is ambiguous.
        if np.mean((abs(peak-peak[i])<=6)&(ratio>.38))>.2:continue
        group=np.where(ok&(np.linalg.norm(ref-ref[i],axis=1)<=25)&(abs(peak-peak[i])<=4))[0]
        c=z[group]
        cosine=((c*z[i].conj()).real.sum(1)/(np.linalg.norm(c,axis=1)*np.linalg.norm(z[i])+1e-8))
        group=group[cosine>.80]
        if len(group)<(4 if hr is None else 3):continue
        weights=strength[group]**2
        xy=np.average(paths[:,group],axis=1,weights=weights)
        center=xy[len(paths)//2]
        if any(np.linalg.norm(s.xy[len(paths)//2]-center)<66 for s in picked):continue
        k=(len(info['masks'])-len(paths))//2
        px,py=(xy//8).astype(int).T
        if info['masks'][k+np.arange(len(paths)),py,px].any():continue
        mean=np.average(signal[:,group],axis=1,weights=weights)
        sx,sy=mean.T
        angle=.5*np.arctan2(2*(sx*sy).sum(),(sx**2-sy**2).sum())
        trace=mean@np.array([np.cos(angle),np.sin(angle)])
        trace=np.interp((np.arange(info['seconds']*20)-info['seconds']*10)/20,t,trace)
        radius=int(np.clip(np.linalg.norm(ref[group]-center,axis=1).max()+6,18,38))
        picked.append(Spot(xy,radius,float(np.median(peak[group])),float(np.median(a[group])),
                           float(np.median(ratio[group])),len(group),trace))
        if len(picked)>=3:break
    return Result('candidate' if picked else 'quiet',len(ref),picked)


def analyze_cache(data,hr=None,roi=(0,0,1,1),bounds=None):
    info,status=paths_for(**data)
    if not info:return Result(status),0,{}
    if info['valid'].sum()<60:return Result('coverage'),0,{}
    f=features(info)
    r=candidates(f,info,hr,roi,bounds)
    return r,info['seconds'],dict(fov_excluded=round(1-float(info['fov'].mean()),4),
                                   excluded_tracks=int((~info['valid']).sum()),reference=hr)

