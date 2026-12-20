"""New 1080p stress test. Freeze parameters before computing new motion fields."""
from v8_inputs import OUT,INPUT,HERE,CACHE,cv,np,save,load,VIP,hashlib,frames
from v6_cache import get_case
from semi_run import track,HD,ATLAS,mask_grid,SIZE,probe
from v8_source import analyze,rank
from v8_consensus import pair
from v61 import analyze as baseline
import time

sources={'D':('V01',[540,420]),'E':('V07',[1100,738])}
cases=[('zero',0,0),('shift',84,1.25),('shift',114,3.0),('radial',84,1.25),('radial',114,3.0)]
def warp(im,pt,mask,phase,kind,amp):
    if not amp:return im
    x,y=np.rint(pt).astype(int)
    r=228
    if not (r<x<1920-r and r<y<1080-r):raise ValueError(('track outside',x,y))
    yy,xx=np.mgrid[y-r:y+r,x-r:x+r].astype('f')
    u,v=(xx-pt[0])*.8+(yy-pt[1])*.6,-(xx-pt[0])*.6+(yy-pt[1])*.8
    # A compact anisotropic field, with translation or opposite motion across the axis.
    env=np.exp(-.5*((u/40)**2+(v/74)**2))
    if kind=='radial':env*=u/40*np.exp(.5)
    if mask.any():
        d=cv.distanceTransform((~mask).astype('uint8'),cv.DIST_L2,5)
        env*=np.clip((cv.remap(d,(xx+.5)/7.5-.5,(yy+.5)/7.5-.5,cv.INTER_LINEAR)-1)/2,0,1)
    step=amp*np.sin(phase)*env
    a=im.copy()
    a[y-r:y+r,x-r:x+r]=cv.remap(im,xx-.8*step,yy-.6*step,cv.INTER_LINEAR)
    return a

def prepare(key):
    tag,pt=sources[key]
    label=load(CACHE/tag/'label.json')
    p=next((ATLAS/'raw_data').rglob(label['src']))
    size,rate,start,_=probe(p,label['start_index']/label['rate'],6.2)
    assert size==SIZE
    n=2*round(float(rate)*3)
    ims=list(frames(p,SIZE,start,n))
    path,quality=track(ims,pt)
    print(key,quality,path.min(0),path.max(0),flush=True)
    return ims,path,quality,rate,start

def main():
    cv.setNumThreads(3)
    spec=dict(sources=sources,cases=cases,hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
        for f in ['v8_source.py','v8_challenge.py','v8_consensus.py','v61.py']})
    import json
    spec=json.loads(json.dumps(spec))
    lock=OUT/'challenge_protocol.json'
    if lock.exists():assert load(lock)==spec
    else:save(lock,spec)
    engine=HD(SIZE)
    vip=VIP()
    for key in sources:
        ims,path,quality,rate,start=prepare(key)
        n=len(ims)
        scores=np.concatenate([engine.engine.masks(ims[i:i+8]) for i in range(0,n,8)])
        mask=mask_grid(scores,(256,144))
        y,x=(path[:,::-1]/7.5).astype(int).T
        assert not mask[np.arange(n),y,x].any()
        for j,(kind,freq,amp) in enumerate(cases):
            name=key+str(j)
            target=OUT/(name+'.json')
            if target.exists():continue
            t=time.time()
            def sample(i):
                return warp(ims[i],path[i],mask[i],(i-n//2)*2*np.pi*freq/(60*float(rate)),kind,amp)
            center=sample(n//2)
            cv.imwrite(str(INPUT/(name+'.png')),center)
            prior=vip([center])[0]
            np.save(INPUT/(name+'.npy'),prior)
            a=get_case(engine,(sample(i) for i in range(n)),rate)
            np.savez(INPUT/(name+'.npz'),**a)
            base=baseline(a,np.array([3.,3.]))['spots']
            raw=analyze(a)
            m=rank(raw['spots'])
            v=rank(raw['spots'],prior)
            pred=pair(base,v,[3,3])
            save(target,dict(name=name,start=start,quality=quality,kind=kind,freq=freq,amp=amp,ref=path[n//2].tolist(),
                 status=raw['status'],base=base,motion=m,fused=v,paired=pred))
            print(name,'done',round(time.time()-t,1),flush=True)
        del ims
if __name__=='__main__':main()
