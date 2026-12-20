"""Matched HD tests on archived backgrounds. No model is given the curve or the rate."""
from v8_inputs import HERE,np,cv,load,save,hashlib
from v6_challenge import source_c,STUDY
from v6_cache import get_case
from semi_run import ROOT,read_source,HD,SIZE,Fraction
from v9_baseline import OUT
import time

WORK=HERE/'v9_cache'
SETTINGS={'A':(18,68,1),'B':(119,96,-1),'C':(155,116,1)}
TRIALS=[('shift',.50),('shift',.85),('shift',2.5),('expand',.85),('expand',2.5)]
def geometry(angle):
    rad=np.deg2rad(angle)
    return np.array([np.cos(rad),np.sin(rad)]),np.array([-np.sin(rad),np.cos(rad)])

def sequence(ims,path,mask,angle,rate,sign,mode,amp,fps):
    u,v=geometry(angle)
    y,x=np.mgrid[-295:295,-295:295].astype('f')
    for j,(frame,pt,tool) in enumerate(zip(ims,path,mask)):
        t=(j-len(ims)//2)/fps
        a,b=np.rint(pt).astype(int)
        assert 295<=a<=1920-295 and 295<=b<=1080-295
        if not t:yield frame;continue
        dx=x+(a-pt[0]);dy=y+(b-pt[1])
        s=dx*u[0]+dy*u[1]
        d=dx*v[0]+dy*v[1]-sign*.00145*s*s
        wave=np.sin(2*np.pi*rate/60*t)
        # Smoothly tapered moving ribbon with a curved stationary midline for expansion.
        env=np.exp(-.5*((d/28)**2+(s/118)**2))*np.clip((258-np.abs(s))/65,0,1)
        if mode=='expand':env*=np.exp(.5)*d/28
        if tool.any():
            dist=cv.distanceTransform((~tool).astype('uint8'),cv.DIST_L2,5)
            gate=cv.remap(dist,(x+a+.5)/7.5-.5,(y+b+.5)/7.5-.5,cv.INTER_LINEAR)
            env*=np.clip((gate-1)/2,0,1)
        move=amp*wave*env
        im=frame.copy()
        im[b-295:b+295,a-295:a+295]=cv.remap(frame,x+a-v[0]*move,y+b-v[1]*move,cv.INTER_LINEAR)
        yield im

def generate():
    cv.setNumThreads(3)
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    engine=HD(SIZE)
    for key,(angle,rate,sign) in SETTINGS.items():
        folder=(STUDY if key=='C' else ROOT)/key
        doc=load(folder/'source.json')
        path=np.array(doc['track'])
        tool=np.load(folder/'tool.npz')['mask']
        ims=source_c() if key=='C' else read_source(key)
        fps=float(Fraction(doc['rate']))
        u,v=geometry(angle)
        s=np.arange(-120,121)
        curve=path[len(ims)//2]+s[:,None]*u+sign*.00145*(s[:,None]**2)*v
        for j,(kind,amp) in enumerate(TRIALS):
            n='curve_'+key+str(j)
            meta=dict(name=n,key=key,rate=rate,amp=amp,kind=kind,angle=angle,curve=curve.tolist(),
                      sha=hashlib.sha256((HERE/'v9_curves.py').read_bytes()).hexdigest())
            p=WORK/(n+'.npz')
            if p.exists():
                assert load(p.with_suffix('.json'))==meta
                continue
            t=time.time()
            stream=sequence(ims,path,tool,angle,rate,sign,kind,amp,fps)
            a=get_case(engine,stream,fps)
            np.savez(WORK/'partial.npz',**a)
            save(p.with_suffix('.json'),meta)
            (WORK/'partial.npz').replace(p)
            print(n,round(time.time()-t,2),flush=True)
        del ims
if __name__=='__main__':generate()
