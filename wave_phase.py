"""Complex Morlet local-phase motion. No optical-flow correspondences or anatomy priors."""
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from detector import FPS, WINDOW, Result, score_paths

GRID=8  # full-size pixels
SCALES=(6,12)  # wavelengths at half resolution
ANGLES=np.arange(4)*np.pi/4


def bank(wavelength):
    """Zero-mean, L1 envelope-normalised quadrature filters for correlation."""
    sigma=.52*wavelength
    radius=int(np.ceil(3*sigma))
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    g=np.exp(-(x*x+y*y)/(2*sigma*sigma))
    g/=g.sum()
    kernels=[]
    for angle in ANGLES:
        a=(np.cos(angle)*x+np.sin(angle)*y)*2*np.pi/wavelength
        z=np.exp(1j*a)
        c=g*(z-(z*g).sum())
        kernels.extend([c.real,c.imag])
    return np.array(kernels,np.float32)[:,None]


class PhaseBank:
    def __init__(self,device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.filters=[torch.from_numpy(bank(s)).to(self.device) for s in SCALES]
        if self.device=='cpu':
            torch.set_num_threads(min(torch.get_num_threads(),4))

    @torch.inference_mode()
    def pairs(self,frames):
        # Real/imaginary components of C1*conj(C0) pooled before atan2.
        # Correlation with exp(+ikx) gives +phase for a rightward translation.
        im=torch.from_numpy(frames).to(self.device).float()[:,None]
        im=F.avg_pool2d(im,2)
        def pool(z):
            return F.avg_pool2d(z,8,stride=4,padding=2,count_include_pad=False)
        def cross(a,b):
            ar,ai=a[:,0::2],a[:,1::2]
            br,bi=b[:,0::2],b[:,1::2]
            return pool(ar*br+ai*bi),pool(ai*br-ar*bi)
        output=[]
        for filt in self.filters:
            pad=filt.shape[-1]//2
            c=F.conv2d(F.pad(im,(pad,)*4,mode='reflect'),filt)
            power=pool(c[:,::2].square()+c[:,1::2].square())
            re,imag=cross(c[1:],c[:-1])
            mag=(re.square()+imag.square()+1e-8).sqrt()
            coherence=mag/((power[1:]*power[:-1]).sqrt()+1e-5)
            dt=torch.atan2(imag,re)
            # Spatial phase gradients from the actual texture, in rad/full pixel.
            grad=[]
            for axis in (-1,-2):
                u,v=cross(c,torch.roll(c,1,axis))
                grad.append(-.5*torch.atan2(v[1:]+v[:-1],u[1:]+u[:-1]))
            weight=(mag/(1+mag/36))*coherence.clamp(0,1).square()
            output.append((*grad,dt,weight))
        gx,gy,dt,wt=[torch.cat(q,dim=1) for q in zip(*output)]
        def total(x):
            return (wt*x).sum(dim=1)
        a,b,c=total(gx*gx),total(gx*gy),total(gy*gy)
        ex,ey=total(gx*dt),total(gy*dt)
        det=a*c-b*b
        denom=det.clamp_min(1e-6)
        dx=(c*ex-b*ey)/denom
        dy=(a*ey-b*ex)/denom
        error=total((dt-dx[:,None]*gx-dy[:,None]*gy).square())
        err=(error/(wt.sum(dim=1)+1e-6)).sqrt()
        energy=det/(a+c+1e-6)
        lum=pool(im)[:,0]
        good=((energy>.035)&(err<.42)&(dx.square()+dy.square()<25)
              &(lum[1:]>22)&(lum[1:]<235)&(lum[:-1]>22)&(lum[:-1]<235))
        return torch.stack([dx,dy,good.float()],dim=-1).cpu().numpy()

    def extract(self,grays):
        fields=[]
        for i in range(0,len(grays)-1,20):
            fields.append(self.pairs(np.stack(grays[i:i+21])))
        return np.concatenate(fields)


def background(field):
    # Robust, normalised spatial filtering on the velocity field removes broad
    # tissue motion. Subtract the inner Gaussian to reduce self-cancellation.
    v=field[:,:,:2]
    good=field[:,:,2]
    def average(weights,sigma):
        values=np.concatenate([v*weights[:,:,None],weights[:,:,None]],axis=2)
        broad=cv.GaussianBlur(values,(0,0),sigma)
        core=cv.GaussianBlur(values,(0,0),sigma/3)
        ring=broad-core/9
        return ring[:,:,:2]/np.maximum(ring[:,:,2:],1e-5),ring[:,:,2]
    initial,_=average(good,6)
    diff=((v-initial)**2).sum(axis=2)
    weights=good/(1+diff/1.44)
    # Adjust smoothing radius from background heterogeneity, not target scores.
    wide,mass=average(weights,6)
    tight,local_mass=average(weights,4)
    trend=initial-initial.mean(axis=(0,1))
    spread=np.sqrt((trend**2).sum(axis=2).mean())
    mix=np.clip((spread-.05)/.13,0.,1.)
    bg=wide+mix*(tight-wide)
    mass+=mix*(local_mass-mass)
    keep=(mass>.18)&(good>0)
    return np.dstack((v*good[:,:,None],(v-bg)*good[:,:,None],good,keep.astype('f')))


def advect(fields,shape):
    """Centre-seeded trajectories in the dense phase velocity field."""
    h,w=shape
    gh,gw=fields.shape[1:3]
    yy,xx=np.mgrid[1:gh:1,1:gw:1]
    ref=np.stack((xx.ravel(),yy.ravel()),axis=1).astype(np.float32)
    ref=ref*GRID+(GRID-1)/2
    ref=ref[(ref[:,0]>.10*w)&(ref[:,0]<.90*w)&(ref[:,1]>.08*h)&(ref[:,1]<.84*h)]
    mid=WINDOW//2
    xy=np.zeros((WINDOW,len(ref),2),np.float32)
    d=np.zeros_like(xy)
    xy[mid]=ref
    live=np.ones(len(ref),bool)
    gaps=np.zeros(len(ref),int)
    short=None
    for radius in range(1,mid+1):
        for j,sign in ((mid-radius,-1),(mid+radius-1,1)):
            if j==mid:
                continue
            i=j-sign
            field=fields[min(i,j)]
            if field[:,:,5].mean()<.12:
                return short,'unstable'
            grid=((xy[i]-(GRID-1)/2)/GRID).reshape(-1,1,2)
            # A midpoint correction reduces drift in deforming patches.
            est=cv.remap(field[:,:,:2],grid,None,cv.INTER_LINEAR)[:,0]
            grid+=est[:,None]*sign/(2*GRID)
            sample=cv.remap(field,grid,None,cv.INTER_LINEAR)[:,0]
            support=sample[:,4:5]
            live &= support[:,0]>.24
            gaps+=sample[:,5]<.65
            live &= gaps<=3
            xy[j]=xy[i]+sign*sample[:,:2]/support.clip(.24)
            d[j]=d[i]+sign*sample[:,2:4]/support.clip(.24)
            live &= ((xy[j,:,0]>20)&(xy[j,:,0]<w-20)&(xy[j,:,1]>20)&(xy[j,:,1]<h-20))
            if live.sum()<max(60,.10*len(ref)):
                return short,'coverage'
        if radius==40:
            short=xy[20:100,live].copy(),d[20:100,live].copy()
    return (xy[:,live],d[:,live]),'ok'


def prepare_fields(bank,grays):
    raw=bank.extract(grays)
    return np.stack([background(f) for f in raw])


def analyze_phase(frames,fields,hr=None,roi=(0,0,1,1),diagnostics=None):
    if len(frames)!=WINDOW or len(fields)!=WINDOW-1:
        raise ValueError('Expected 120 frames and 119 phase increments')
    h,w=frames[0].shape
    still=0
    for a,b in zip(frames,frames[1:]):
        diff=cv.absdiff(a[h//6:5*h//6:3,w//6:5*w//6:3],b[h//6:5*h//6:3,w//6:5*w//6:3])
        still=still+1 if diff.mean()<.12 else 0
        if still>=FPS:
            return Result('frozen'),0
    pair,why=advect(fields,(h,w))
    if pair is None:
        return Result(why),0
    paths,d=pair
    ref=paths[len(paths)//2]
    x,y,rw,rh=roi
    inside=np.all((ref>=[x*w,y*h])&(ref<[(x+rw)*w,(y+rh)*h]),axis=1)
    if inside.sum()<12:
        return Result('coverage',int(inside.sum())),0
    return score_paths(paths,d,ref,inside,hr,diagnostics,shared_guard=True),len(paths)//FPS
