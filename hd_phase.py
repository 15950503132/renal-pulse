"""V5. Separable complex wavelets on native pixels and native frame pairs."""
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from hybrid import Hybrid,follow,refine
from detector import score_paths,Result,FPS
from wave_phase import ANGLES


def kernels(wave,device):
    """Complex 2-D Morlet kernel = complex outer product minus Gaussian DC."""
    sigma=.52*wave
    radius=int(np.ceil(3*sigma))
    x=np.arange(-radius,radius+1)
    g=np.exp(-.5*(x/sigma)**2)
    g/=g.sum()
    first,second,dc=[],[],[]
    for a in ANGLES:
        u=g*np.exp(2j*np.pi*x*np.cos(a)/wave)
        v=g*np.exp(2j*np.pi*x*np.sin(a)/wave)
        first.extend([u.real,u.imag])
        second.extend([[v.real,-v.imag],[v.imag,v.real]])
        dc.extend([(u.sum()*v.sum()).real,0])
    tensor=lambda a:torch.as_tensor(np.array(a),dtype=torch.float32,device=device)
    return tensor(first+[g])[:,None,None,:],tensor(second)[:,:,:,None],tensor(g)[None,None,:,None],tensor(dc)[None,:,None,None]


class NativePhase:
    def __init__(self,size,device=None):
        self.w,self.h=size
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
        self.stride=max(2,round(self.w/640))
        self.waves=tuple(i*self.stride for i in (4,8,12,24))
        self.kernels=[kernels(w,self.device) for w in self.waves]
        self.shape=(round(80*self.h/self.w),80)
        self.scale=np.float32([self.w/640,self.h/(self.shape[0]*8)])
        self.batch=2 if self.w*self.h<=2304000 else 1

    def convolve(self,x,filters):
        # Striding happens AFTER convolution along each axis. No resized
        # or pooled input is used for the phase measurement.
        fx,fy,gy,dc=filters
        pad=fx.size(-1)//2
        s=self.stride
        offset=(s-1)//2
        m=F.conv2d(F.pad(x,(pad-offset,pad,0,0),mode='reflect'),fx,stride=(1,s))
        m=F.pad(m,(0,0,pad-offset,pad),mode='reflect')
        c=F.conv2d(m[:,:8],fy,stride=(s,1),groups=4)
        return c-F.conv2d(m[:,8:],gy,stride=(s,1))*dc

    @torch.inference_mode()
    def pairs(self,frames,shape=None):
        # Input pairs are independent (each second image may be registered).
        x=torch.as_tensor(frames,device=self.device).float()[:,None]
        def pool(z):
            return F.avg_pool2d(F.adaptive_avg_pool2d(z,shape or self.shape),3,1,1,count_include_pad=False)
        def cross(a,b):
            ar,ai=a[:,0::2],a[:,1::2]
            br,bi=b[:,0::2],b[:,1::2]
            return pool(ar*br+ai*bi),pool(ai*br-ar*bi)
        terms=[]
        for filt in self.kernels:
            c=self.convolve(x,filt)
            power=pool(c[:,::2].square()+c[:,1::2].square())
            re,im=cross(c[1::2],c[::2])
            mag=(re.square()+im.square()+1e-8).sqrt()
            coh=mag/((power[1::2]*power[::2]).sqrt()+1e-5)
            grad=[]
            for axis in (-1,-2):
                u,v=cross(c,torch.roll(c,1,axis))
                grad.append(-torch.atan2(v[1::2]+v[::2],u[1::2]+u[::2])/self.stride)
            terms.append((*grad,torch.atan2(im,re),mag/(1+mag/36)*coh.clamp(0,1).square()))
        gx,gy,dt,weight=[torch.cat(t,dim=1) for t in zip(*terms)]
        def total(z):return (weight*z).sum(1)
        a,b,c=total(gx*gx),total(gx*gy),total(gy*gy)
        ex,ey=total(gx*dt),total(gy*dt)
        det=a*c-b*b
        dx=(c*ex-b*ey)/det.clamp_min(1e-7)
        dy=(a*ey-b*ex)/det.clamp_min(1e-7)
        err=(total((dt-dx[:,None]*gx-dy[:,None]*gy).square())/(weight.sum(1)+1e-6)).sqrt()
        lum=pool(x)[:,0]
        # Use the V4 energy and displacement thresholds in the same
        # 640-wide coordinate system as the trajectory solver.
        good=((det/(a+c+1e-6)>.035/self.scale[0]**2)&(err<.42)
              &(dx.square()+dy.square()<(5*self.scale[0])**2)
              &(lum[::2]>22)&(lum[::2]<235)&(lum[1::2]>22)&(lum[1::2]<235))
        good[:,0]=False
        good[:,:,0]=False
        return torch.stack((dx,dy,good.float()),dim=-1).cpu().numpy()


class HD:
    def __init__(self,size,roi=(0,0,1,1)):
        self.native=NativePhase(size)
        self.engine=Hybrid()
        self.shape=self.native.shape
        self.canonical=tuple(v*8 for v in self.shape)
        self.size=size
        self.scale=self.native.scale
        self.maps=None
        self.pairs_seen=self.compensated=0
        # The coarse DIS field is computed over the entire view even if
        # only a small tissue rectangle needs native wavelet measurements.
        gh,gw=self.shape
        w,h=size
        x,y,rw,rh=roi
        # Four cells for motion and neighbourhood, plus five for convolution.
        l=max(0,int(np.floor(x*gw))-9)
        t=max(0,int(np.floor(y*gh))-9)
        r=min(gw,int(np.ceil((x+rw)*gw))+9)
        b=min(gh,int(np.ceil((y+rh)*gh))+9)
        self.rect=(round(l*w/gw),round(t*h/gh),round(r*w/gw),round(b*h/gh))
        self.crop_shape=(b-t,r-l)
        self.local=self.shape!=self.crop_shape
        self.outer=(slice(t+5*(t>0),b-5*(b<gh)),slice(l+5*(l>0),r-5*(r<gw)))
        self.inner=(slice(5*(t>0),b-t-5*(b<gh)),slice(5*(l>0),r-l-5*(r<gw)))
        self.bounds=(self.outer[1].start*8,self.outer[0].start*8,self.outer[1].stop*8,self.outer[0].stop*8)

    def register(self,img,warp):
        # Project the 80-column deformation field into native crop pixels.
        # Coordinates always refer to the original full image, not crop-local.
        l,t,r,b=self.rect
        if not np.any(warp):return img[t:b,l:r]
        self.compensated+=1
        if self.maps is None:
            self.maps=np.indices((b-t,r-l),dtype='f')[::-1].transpose(1,2,0).copy()
            self.maps+=np.float32([l,t])
        if self.local:
            if not hasattr(self,'grid'):
                self.grid=(self.maps+.5)/(8*self.scale)-.5
            delta=cv.remap(warp*self.scale,self.grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        else:
            delta=cv.resize(warp*self.scale,self.size)
        return cv.remap(img,self.maps+delta,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)

    def fields(self,gray):
        paired,meta,context=[],[],[]
        l,t,r,b=self.rect
        small=None
        for i,img in enumerate(gray):
            cur=cv.resize(img,self.canonical[::-1],interpolation=cv.INTER_AREA)
            if small is not None:
                registered,warp,ok=self.engine.coarse(small,cur)
                self.pairs_seen+=1
                if self.local:context.extend([small,registered])
                paired.extend([gray[i-1][t:b,l:r],self.register(img,warp)])
                meta.append((warp,ok))
            small=cur
            if meta and (len(meta)==self.native.batch or i==len(gray)-1):
                fine=self.native.pairs(np.stack(paired),self.crop_shape)
                if self.local:background=self.engine.bank.pairs(np.stack(context))[::2]
                for j,(patch,(warp,ok)) in enumerate(zip(fine,meta)):
                    patch[:,:,:2]/=self.scale
                    if self.local:
                        field=background[j].copy()
                        field[self.outer]=patch[self.inner]
                    else:field=patch
                    field[:,:,:2]+=warp
                    field[:,:,2]*=ok
                    yield field
                paired.clear()
                meta.clear()
                context.clear()


def assess(raw,scores,changes,fps,hr=None,roi=(0,0,1,1),bounds=None):
    # Inter-frame steps are measured at source rate. Only trajectory signals
    # are antialias-filtered and put onto V4's fixed 20 Hz spectral time base.
    fields,masks=refine(raw,scores)
    h,w=np.array(masks.shape[1:])*8
    info=dict(mask_fraction=float(masks.mean()))
    still=0
    for delta in changes:
        still=still+1 if delta<.12 else 0
        if still>=round(fps):
            return Result('frozen'),0,info
    pair,reason=follow(fields,(h,w),len(scores),round(2*fps))
    if pair is None:return Result(reason),0,info
    paths,d=pair
    seconds=6 if len(paths)==len(scores) else 4
    ref=paths[len(paths)//2]
    x,y,rw,rh=roi
    inside=np.all((ref>=[x*w,y*h])&(ref<[(x+rw)*w,(y+rh)*h]),axis=1)
    if bounds is not None:
        l,t,r,b=bounds
        # Only fully native paths can contribute to a local candidate.
        # Coarse-only tracks remain available for the shared-frequency veto.
        inside&=np.all((paths>=[l+4,t+4])&(paths<[r-4,b-4]),axis=(0,2))
    if inside.sum()<12:return Result('coverage',int(inside.sum())),0,info
    n=seconds*FPS
    # Use the actual rational input rate. Resample around the centre so a
    # non-integer frame rate never accumulates a timing error across windows.
    offset=(np.arange(n)-n//2)*fps/FPS
    idx=np.clip(len(paths)//2+offset,0,len(paths)-1)
    i=np.floor(idx).astype(int)
    frac=(idx-i).astype('f')[:,None,None]
    coords=paths[i]*(1-frac)+paths[np.minimum(i+1,len(paths)-1)]*frac
    # The spectrum covers 0.4-5 Hz. Apply a low pass before interpolation.
    if fps>FPS:
        # Symmetric FIR, 8 Hz cutoff, centred at the native sample.
        half=round(fps*.65)
        kernel=np.sinc(16/fps*np.arange(-half,half+1))*np.hamming(2*half+1)
        d=cv.filter2D(d,-1,(kernel/kernel.sum())[:,None],borderType=cv.BORDER_REFLECT)
    signal=d[i]*(1-frac)+d[np.minimum(i+1,len(d)-1)]*frac
    r=score_paths(coords,signal,ref,inside,hr,info,shared_guard=True)
    if r.spots:
        keep=[]
        for s in r.spots:
            times=(np.arange(n)-n//2)/FPS
            src=(np.arange(len(paths))-len(paths)//2)/fps
            xy=np.column_stack([np.interp(src,times,v) for v in s.xy.T])
            index=np.where((src>=-1)&(src<1))[0]
            shift=(len(scores)-len(paths))//2
            if any(masks[k+shift,int(xy[k,1]//8),int(xy[k,0]//8)] for k in index):continue
            s.xy=xy
            keep.append(s)
        info['tool_rejections']=len(r.spots)-len(keep)
        r.spots=keep
        if not keep:r.status='instrument'
    return r,seconds,info
