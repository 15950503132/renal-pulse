"""V4: coarse-to-fine motion + residual local phase + instrument exclusion."""
import cv2 as cv
import numpy as np
from wave_phase import PhaseBank,GRID,background
from detector import Result,score_paths,WINDOW,FPS
from instrument import Instruments

def sample(a,xy):
    return cv.remap(a,xy.astype(np.float32).reshape(-1,1,2),None,cv.INTER_LINEAR)[:,0]


class Hybrid:
    def __init__(self,tools=True):
        self.bank=PhaseBank()
        self.model=Instruments(self.bank.device) if tools else None
        self.dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.dis.setFinestScale(1)

    def masks(self,frames):
        if self.model is None:
            return np.zeros((len(frames),144,256),np.uint8)
        return np.concatenate([self.model(frames[i:i+12]) for i in range(0,len(frames),12)])

    def coarse(self,a,b):
        h,w=a.shape
        small=(w//2,h//2)
        shape=(w//GRID,h//GRID)
        aa=cv.resize(a,small,interpolation=cv.INTER_AREA)
        bb=cv.resize(b,small,interpolation=cv.INTER_AREA)
        f=self.dis.calc(aa,bb,None)
        low=cv.resize(f,shape,interpolation=cv.INTER_AREA)*2
        low=cv.GaussianBlur(low,(5,5),1)
        # Preserve the V3 phase signal when no coarse warp is needed.
        active=((low**2).sum(axis=2)>2.25**2).mean()>.025
        if not active:
            return b,np.zeros_like(low),np.ones(low.shape[:2],bool)
        # Use inverse consistency to identify occlusions. The phase pass
        # operates on the registered pair, not the two raw video frames.
        back=self.dis.calc(bb,aa,None)
        y,x=np.indices((h,w),dtype=np.float32)
        grid=np.stack([x,y],axis=-1)+cv.resize(low,(w,h))
        aligned=cv.remap(b,grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        reverse=cv.remap(back,(grid[3::8,3::8][:shape[1],:shape[0]]-.5)*.5,None,cv.INTER_LINEAR)*2
        fb=((reverse+low)**2).sum(axis=2)
        diff=cv.resize(cv.absdiff(a,aligned),shape,interpolation=cv.INTER_AREA)
        good=(fb<16+.04*(low**2).sum(axis=2))&(diff<30)&((low*low).sum(axis=2)<48**2)
        return aligned,low,good

    def fields(self,gray):
        chunks=[]
        for i in range(0,len(gray)-1,10):
            pairs=[]
            meta=[]
            for a,b in zip(gray[i:i+10],gray[i+1:i+11]):
                aligned,warp,ok=self.coarse(a,b)
                pairs.extend((a,aligned))
                meta.append((warp,ok))
            fine=self.bank.pairs(np.stack(pairs))[::2].copy()
            for field,(warp,ok) in zip(fine,meta):
                field[:,:,:2]+=warp
                field[:,:,2]*=ok
            chunks.append(fine)
        return np.concatenate(chunks)


def mask_grid(scores,shape):
    grid=[]
    for i,m in enumerate(scores):
        # Conservative temporal consensus avoids excluding tissue for a
        # single flickering prediction. Preserve high-confidence fast tools.
        consensus=np.minimum(scores[max(0,i-1)],scores[min(len(scores)-1,i+1)])
        high=(m>=204)|((m>=128)&(consensus>=102))
        dilated=cv.dilate(high.astype('uint8'),np.ones((5,5),np.uint8))
        grid.append(cv.resize(dilated.astype('f'),shape,interpolation=cv.INTER_AREA)>.25)
    return np.stack(grid)


def refine(raw,tools):
    """Valid displacement, robust residual, confidence and instrument bits."""
    shape=raw[0].shape[:2]
    masks=mask_grid(tools,shape[::-1]) if tools is not None else np.zeros((len(raw)+1,*shape),bool)
    stack=[]
    for i,field in enumerate(raw):
        block=masks[i]|masks[i+1]
        valid=(field[:,:,2]>0)&~block
        if valid.mean()<.12:
            stack.append(np.zeros((*shape,7),np.float32))
            continue
        # Separate bulk motion first, so a large camera pan does not dominate
        # the robust local estimator. Never use instrument velocities as tissue.
        fg=field.copy()
        fg[:,:,2]=valid
        centre=np.median(field[valid,:2],axis=0)
        fg[:,:,:2]-=centre
        output=background(fg)
        output[:,:,:2]+=centre*output[:,:,4:5]
        # Isolated low-texture holes use neighbouring tissue to propagate
        # coordinates only. They contribute no measured pulse displacement.
        smooth=cv.GaussianBlur(output,(5,5),.95)
        replace=(~valid)&(~block)&(smooth[:,:,4]>.55)
        output[replace,:2]=smooth[replace,:2]/smooth[replace,4:5]
        output[replace,4]=1.
        stack.append(np.dstack((output,block.astype('f'))))
    return np.stack(stack),masks


def follow(fields,shape,length=WINDOW,short_half=40):
    """Bidirectional, centre-out integration of velocity defined at the source."""
    h,w=shape
    yy,xx=np.mgrid[0:fields.shape[1],0:fields.shape[2]]
    ref=np.stack([xx.ravel(),yy.ravel()],axis=1).astype('f')*GRID+(GRID-1)/2
    ref=ref[(ref[:,0]>.1*w)&(ref[:,0]<.9*w)&(ref[:,1]>.08*h)&(ref[:,1]<.84*h)]
    if length%2 or len(fields)!=length-1 or not 0<short_half<length//2:
        raise ValueError('Invalid tracking window')
    xy=np.empty((length,len(ref),2),np.float32)
    d=np.zeros_like(xy)
    mid=length//2
    xy[mid]=ref
    live=np.ones(len(ref),bool)
    gaps=np.zeros(len(ref),int)
    short=None
    minimum=max(60,int(.1*len(ref)))
    for radius in range(1,mid+1):
        for j,sign in ((mid-radius,-1),(mid+radius-1,1)):
            if j==mid:continue
            i=j-sign
            fld=fields[min(i,j)]
            if fld[:,:,5].mean()<.12:
                return short,'unstable'
            pos=xy[i]
            grid=(pos-(GRID-1)/2)/GRID
            # Invert a forward deformation field by fixed-point iteration.
            if sign<0:
                guess=grid
                for _ in range(2):
                    v=sample(fld,guess)
                    guess=grid-v[:,:2]/v[:,4:5].clip(.25)/GRID
                grid=guess
            v=sample(fld,grid)
            support=v[:,4:5]
            delta=v[:,:2]/support.clip(.25)
            live&=(support[:,0]>.24)&(v[:,6]<.5)
            if sign<0:
                live&=np.linalg.norm(grid*GRID+(GRID-1)/2+delta-pos,axis=1)<2.5
            gaps+=v[:,5]<.65
            live&=gaps<=3
            xy[j]=pos+sign*delta
            d[j]=d[i]+sign*v[:,2:4]/support.clip(.25)
            live&=((xy[j,:,0]>20)&(xy[j,:,0]<w-20)&(xy[j,:,1]>20)&(xy[j,:,1]<h-20))
            if live.sum()<minimum:
                return short,'coverage'
        if radius==short_half:
            span=slice(mid-short_half,mid+short_half)
            short=xy[span,live].copy(),d[span,live].copy()
    return (xy[:,live],d[:,live]),'ok'


def analyze(gray,fields,masks,hr=None,roi=(0,0,1,1)):
    if len(gray)!=WINDOW or len(fields)!=WINDOW-1 or len(masks)!=WINDOW:
        raise ValueError('Requires six seconds of aligned inputs')
    h,w=gray[0].shape
    still=0
    detail={'masked_fraction':round(float(masks.mean()),5)}
    for a,b in zip(gray,gray[1:]):
        diff=cv.absdiff(a[h//6:5*h//6:3,w//6:5*w//6:3],b[h//6:5*h//6:3,w//6:5*w//6:3])
        still=still+1 if diff.mean()<.12 else 0
        if still>=FPS:
            return Result('frozen'),0,detail
    pair,reason=follow(fields,(h,w))
    if pair is None:return Result(reason),0,detail
    paths,d=pair
    ref=paths[len(paths)//2]
    x,y,rw,rh=roi
    inside=np.all((ref>=[x*w,y*h])&(ref<[(x+rw)*w,(y+rh)*h]),axis=1)
    if inside.sum()<12:return Result('coverage',int(inside.sum())),0,detail
    result=score_paths(paths,d,ref,inside,hr,detail,shared_guard=True)
    if result.spots:
        accepted=[]
        for spot in result.spots:
            points=spot.xy[len(paths)//2-20:len(paths)//2+20]
            contact=[mask[int(y//GRID),int(x//GRID)] for mask,(x,y) in zip(masks[40:80],points)]
            if any(contact):continue
            accepted.append(spot)
        detail['tool_rejections']=len(result.spots)-len(accepted)
        result.spots=accepted
        if not accepted:result.status='instrument'
    return result,len(paths)//FPS,detail
