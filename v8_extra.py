"""Follow-up window F. Window E did not support reference tracks for the full duration."""
import v8_challenge as c
from v8_challenge import OUT,INPUT,HERE,load,save,hashlib,np,cv
import json

def main():
    cv.setNumThreads(3)
    c.sources['F']=('V02',[780,610])
    spec=load(OUT/'challenge_protocol.json')
    for name,digest in spec['hashes'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    spec['sources']={'F':['V02',[780,610]]}
    spec['hashes']['v8_extra.py']=hashlib.sha256((HERE/'v8_extra.py').read_bytes()).hexdigest()
    lock=OUT/'followup_protocol.json'
    if lock.exists():assert load(lock)==spec
    else:save(lock,spec)
    ims,path,quality,rate,start=c.prepare('F')
    n=len(ims)
    engine=c.HD(c.SIZE)
    vip=c.VIP()
    scores=np.concatenate([engine.engine.masks(ims[i:i+8]) for i in range(0,n,8)])
    mask=c.mask_grid(scores,(256,144))
    y,x=(path[:,::-1]/7.5).astype(int).T
    assert not mask[np.arange(n),y,x].any()
    for j,(kind,freq,amp) in enumerate(c.cases):
        name='F'+str(j)
        target=OUT/(name+'.json')
        if target.exists():continue
        def sample(i):
            return c.warp(ims[i],path[i],mask[i],(i-n//2)*2*np.pi*freq/(60*float(rate)),kind,amp)
        center=sample(n//2)
        cv.imwrite(str(INPUT/(name+'.png')),center)
        prior=vip([center])[0]
        np.save(INPUT/(name+'.npy'),prior)
        a=c.get_case(engine,(sample(i) for i in range(n)),rate)
        np.savez(INPUT/(name+'.npz'),**a)
        base=c.baseline(a,np.array([3.,3.]))['spots']
        raw=c.analyze(a)
        m=c.rank(raw['spots'])
        v=c.rank(raw['spots'],prior)
        pred=c.pair(base,v,[3,3])
        save(target,dict(name=name,start=start,quality=quality,kind=kind,freq=freq,amp=amp,ref=path[n//2].tolist(),
             status=raw['status'],base=base,motion=m,fused=v,paired=pred))
        print(name,'done',flush=True)
if __name__=='__main__':main()
