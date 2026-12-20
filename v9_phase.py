"""Coherent averaging of tracked residual motion and center-frame tracing of supported ridges.
The trajectory field is constructed by the original complex-wavelet pipeline.
No anatomical position, source amplitude or segmentation labels enter this module.
"""
import numpy as np
import cv2 as cv
from v6_phase import paths_for,features

def cycles(signal,t,rate):
    # Use an integer number of complete cycles, centered in the recording.
    fps=1/(t[1]-t[0])
    n=int(np.floor(len(t)*rate/(60*fps)+1e-6))
    if n<4:return None
    phase=(t+.5/fps)*rate/60
    bins=np.floor(phase+n/2+1e-8).astype(int)
    w=np.exp(-2j*np.pi*phase)
    block=np.stack([2*np.einsum('t,tij->ij',w[bins==k],signal[bins==k])/max(1,(bins==k).sum()) for k in range(n)])
    # A single large mechanical jerk should not dominate the complex mean.
    mag=np.linalg.norm(block,axis=2)
    cap=1.8*np.median(mag,axis=0)+1e-8
    block*=np.minimum(1,cap/(mag+1e-9))[:,:,None]
    z=block.mean(0)
    energy=(abs(block)**2).sum(2).mean(0)
    coherence=(abs(z)**2).sum(1)/(energy+1e-10)
    dot=(block*z.conj()).real.sum(2)
    fraction=(dot>0).mean(0)
    return z,coherence,fraction,n

def trace(f,info,center,rate,seed_vector):
    """Follow a phase-consistent ridge perpendicular to the local displacement.
    An adjacent antiphase lobe permits a two-sided hypothesis.
    """
    p=f['ref']
    z,coherence,_,_=cycles(f['v'],f['t'],rate)
    # Principal direction of the harmonic displacement, modulo 180 degrees.
    a,b=seed_vector
    angle=.5*np.arctan2(2*(a*b.conjugate()).real,abs(a)**2-abs(b)**2)
    perp=np.array([np.cos(angle),np.sin(angle)])
    along=np.array([-perp[1],perp[0]])
    reference=(seed_vector*perp).sum()
    if abs(reference)<1e-7:return None
    signal=(z*perp).sum(1)*reference.conjugate()/abs(reference)
    ok=f['ok']&(coherence>.30)
    if ok.sum()<12:return None
    lattice=np.zeros((*info['shape'],3),'f')
    x,y=(p[ok]//8).astype(int).T
    lattice[y,x]=np.column_stack((signal[ok].real,signal[ok].imag,coherence[ok]))
    def sample(points):
        ij=((points-3.5)/8).astype('f')
        r=cv.remap(lattice,ij[:,:,0],ij[:,:,1],cv.INTER_LINEAR)
        return r[:,:,0]+1j*r[:,:,1],r[:,:,2]
    def valid(points):
        x,y=(points//8).astype(int).T
        h,w=info['shape']
        good=(x>=0)&(x<w)&(y>=0)&(y<h)
        x=x.clip(0,w-1);y=y.clip(0,h-1)
        return good&info['fov'][y,x]&~info['masks'][len(info['masks'])//2,y,x]
    steps=np.arange(-7,8)*8
    offsets=np.arange(-16,17,2)
    def scan(mid):
        pts=mid+steps[:,None,None]*along+offsets[None,:,None]*perp
        return pts
    # Require the opposite lobe to persist across several longitudinal stations.
    hypotheses=[]
    for offset in (-32,-24,-16,16,24,32):
        pp=center+steps[:,None,None]*along+np.array([0,offset])[None,:,None]*perp
        sig,conf=sample(pp)
        strength=np.minimum(sig[:,0].real,-sig[:,1].real)
        good=(strength>.34*abs(reference))&(conf.min(1)>.38)
        if good[7] and good[5:10].sum()>=3:
            hypotheses.append((float(np.mean(strength[5:10])),offset))
    shift=max(hypotheses)[1]/2 if hypotheses else 0.
    coords=scan(center+shift*perp)
    if shift:
        l,lc=sample(coords-shift*perp);r,rc=sample(coords+shift*perp)
        resp=(l-r)*.5
        conf=np.minimum(lc,rc)
        conf[(l.real<=0)|(r.real>=0)]=0
    else:
        resp,conf=sample(coords)
    quality=resp.real/abs(reference)*np.sqrt(conf)
    supported=(quality>.19)&(conf>.31)&(abs(np.angle(resp))<.95)
    supported&=valid(coords.reshape(-1,2)).reshape(conf.shape)
    # Optimize a continuous polyline in both directions. No bridging over gaps.
    def side(indices,anchor):
        paths={anchor:(0.,[])}
        for i in indices:
            nxt={}
            for j in np.where(supported[i])[0]:
                opts=[(score-.012*(offsets[j]-offsets[k])**2,path) for k,(score,path) in paths.items() if abs(offsets[j]-offsets[k])<=6]
                if not opts:continue
                score,path=max(opts,key=lambda r:r[0])
                nxt[j]=(score+min(quality[i,j],1.3),path+[(i,j)])
            if not nxt:break
            paths=nxt
        return max(paths.values(),key=lambda r:r[0])[1]
    anchors=np.where(supported[7]&(abs(offsets)<=8))[0]
    if not len(anchors):return None
    anchor=max(anchors,key=lambda j:quality[7,j]-.004*offsets[j]**2)
    left=side(range(6,-1,-1),anchor);right=side(range(8,15),anchor)
    if len(left)+len(right)<4 or min(len(left),len(right))<1:return None
    line=left[::-1]+[(7,anchor)]+right
    points=np.array([coords[i,j] for i,j in line])
    # Guard against a line segment crossing a tool between sampled points.
    dense=np.concatenate([np.linspace(a,b,10) for a,b in zip(points,points[1:])])
    if not valid(dense).all():return None
    axis=np.degrees(np.arctan2(*(points[-1]-points[0])[::-1]))%180
    return dict(kind='opposed' if shift else 'ridge',axis=float(axis),points=points.round(3).tolist(),
                center_index=len(left),phase_deg=[round(float(np.degrees(np.angle(resp[i,j]))),2) for i,j in line],
                amplitude=[round(float(abs(resp[i,j])),5) for i,j in line])

def detect(f,info,reference=None,fold=True):
    hz=f['freqs'];amp=f['amp'];idx=amp.argmax(0)
    ids=np.arange(len(idx))
    rate=hz[idx];fit=f['fit'][idx,ids];a=amp[idx,ids]
    eligible=f['ok']&(rate>=45)&(rate<=150)&(fit>.29)&(a>.024)&(a<3.5)
    if reference is not None:
        if not 45<=reference<=150:raise ValueError('rate out of search range')
        eligible&=abs(rate-reference)<=6
    p=f['ref']
    z=np.zeros((len(ids),2),complex);coh=np.zeros(len(ids));fraction=np.zeros_like(coh)
    for r in np.unique(rate[eligible]):
        k=np.where(eligible&(rate==r))[0]
        block=cycles(f['v'][:,k],f['t'],r)
        if block is not None:z[k],coh[k],fraction[k],_=block
    if fold:
        eligible&=(coh>.53)&(fraction>=.78)
    else:
        eligible&=rate*len(f['t'])>=240*info['fps']
        z=f['coeff'][idx,ids]
        coh=np.ones_like(coh)
    strength=fit*coh*np.sqrt(a)
    out=[]
    for i in np.argsort(-strength):
        if not eligible[i]:continue
        if np.mean((abs(rate-rate[i])<=6)&(fit>.32))>.25:continue
        if any(np.linalg.norm(p[i]-q[0])<42 for q in out):continue
        j=np.where(eligible&(np.linalg.norm(p-p[i],axis=1)<=23)&(abs(rate-rate[i])<=4))[0]
        if len(j)<4:continue
        cos=(z[j]*z[i].conj()).real.sum(1)/(np.linalg.norm(z[j],axis=1)*np.linalg.norm(z[i])+1e-10)
        j=j[cos>.78]
        if len(j)<4:continue
        r=int(np.median(rate[j]))
        # Recompute a shared phase at the selected frequency before spatial averaging.
        shared=cycles(f['v'][:,j],f['t'],r)
        if shared is None:continue
        w=strength[j]**2
        center=np.average(p[j],axis=0,weights=w)
        xy=np.average(f['paths'][:,j],axis=1,weights=w)
        x,y=(xy//8).astype(int).T
        offset=(len(info['masks'])-len(x))//2
        if info['masks'][offset+np.arange(len(x)),y,x].any() or not info['fov'][y,x].all():continue
        vec=np.average(shared[0],axis=0,weights=w)
        sc=float(np.median(strength[j])*min(1,len(j)/10)**.5)
        out.append((center,dict(x=float(center[0]),y=float(center[1]),bpm=r,score=sc,support=len(j),cycles=shared[3],
                  coherence=float(np.median(shared[1])),xy=xy.round(3).tolist()),vec))
        if len(out)>=10:break
    spots=[]
    for center,s,vec in sorted(out,key=lambda e:-e[1]['score']):
        if any(np.linalg.norm(center-[v['x'],v['y']])<50 for v in spots):continue
        s['line']=trace(f,info,center,s['bpm'],vec) if fold else None
        spots.append(s)
        if len(spots)==3:break
    return spots

def window(data,reference=None,ablation=False):
    info,status=paths_for(**data)
    if not info or info['valid'].sum()<60:
        return dict(status=status if not info else 'coverage',blind=[],guided=[],unfolded=[])
    f=features(info)
    blind=detect(f,info)
    return dict(status='candidate' if blind else 'quiet',seconds=len(f['t'])/info['fps'],blind=blind,
                guided=detect(f,info,reference) if reference is not None else [],
                unfolded=detect(f,info,fold=False) if ablation else [])
