"""Post-hoc branch for two-sided motion. Compare odd and even models in a common neighborhood."""
from v8_inputs import OUT,OLD,INPUT,HERE,np,cv,load,save,CACHE
from v8_source import paths_for,remove_affine
from v7_motion import opposed

def radial(info,spot):
    p=info['sites'][info['valid']]
    q=np.array([spot['x'],spot['y']])
    near=np.linalg.norm(p-q,axis=1)<=65
    p=p[near].astype('d')
    if len(p)<70:return None
    path=info['path'][:,info['valid']][:,near].astype('d')
    freq=spot['bpm']
    velocity=np.diff(path,axis=0)
    velocity-=velocity.mean(0)
    t=np.arange(len(velocity))/info['fps']
    osc=np.exp(-2j*np.pi*t*freq/60)
    w=np.hanning(len(t))
    a=2*np.einsum('t,tij->ij',w*osc,velocity)/w.sum()
    basis=np.column_stack([np.ones(len(p)),(p-q)/60])
    field=remove_affine(basis,np.column_stack([a.real,a.imag]))
    power=(field*field).sum()
    if power<1e-8:return None
    grid=p[np.linalg.norm(p-q,axis=1)<=26]
    if not len(grid):return None
    delta=p[:,None,:]-grid
    result=[]
    best_even=0
    for angle in np.arange(8)*np.pi/8:
        unit=np.array([np.cos(angle),np.sin(angle)])
        u=np.einsum('gij,j->gi',delta,unit)
        v=np.einsum('gij,j->gi',delta,unit[::-1]*[-1,1])
        proj=np.einsum('ijk,k->ij',field.reshape(-1,2,2),unit)
        for width in (10.,16.,24.):
            env=np.exp(-.5*((u/width)**2+(v/(1.65*width))**2))
            even=remove_affine(basis,env)
            odd=remove_affine(basis,env*u/width)
            def score(h,x):
                beta=np.einsum('ij,ik->jk',h,x)
                norm=(h*h).sum(0)
                return (beta**2).sum(1)/(power*norm+1e-10)
            best_even=max(best_even,float(score(even,field).max()))
            r=score(odd,proj)
            j=r.argmax()
            result.append((float(r[j]),int(j),angle,width,odd[:,j],unit,r))
    r2,j,angle,width,h,unit,r=max(result,key=lambda x:x[0])
    if r2<.27 or r2<1.15*best_even:return None
    offset=np.einsum('ij,j->i',p-grid[j],unit)
    if min((offset>width).sum(),(offset<-width).sum())<12:return None
    y=np.einsum('tij,i,j->t',velocity,h,unit)/(h*h).sum()
    blocks=np.array([s.mean() for s in np.array_split(y*osc,3)])
    avg=blocks.mean()
    stable=min(2*(blocks*avg.conjugate()).real/(abs(blocks)**2+abs(avg)**2+1e-10))
    if stable<.45:return None
    xy=np.average(grid,axis=0,weights=r**7*(np.linalg.norm(grid-grid[j],axis=1)<14))
    weights=np.exp(-.5*((p-xy)**2).sum(1)/100)
    track=xy+np.average(path-p,axis=1,weights=weights)
    x,y=(track//8).astype(int).T
    start=(len(info['masks'])-len(x))//2
    if not info['fov'][y,x].all() or info['masks'][start+np.arange(len(x)),y,x].any():return None
    return dict(x=float(xy[0]),y=float(xy[1]),bpm=freq,angle=float(angle*180/np.pi),width=width,
                r2=r2,even=best_even,stable=float(stable),score=float(stable*r2))

def test(d,spots=None):
    info,_=paths_for(**d)
    if not info or info['valid'].sum()<60:return dict(opposed=[],radial=[])
    if spots is None:spots=opposed(info)[0]
    out=[radial(info,s) for s in spots]
    return dict(opposed=[{k:s[k] for k in ['x','y','bpm']} for s in spots],
                radial=sorted([s for s in out if s],key=lambda s:-s['score']))

def main():
    cv.setNumThreads(3)
    results={}
    for p in sorted(INPUT.glob('[DF]?.npz'))+sorted((HERE/'v6_cache').glob('[ABC]??.npz')):
        with np.load(p) as d:results[p.stem]=test(dict(d))
        if len(results)%10==0:print(len(results),flush=True)
    for p in sorted(OLD.glob('*/blind.json')):
        doc=load(p)
        if doc.get('analysis_fps'):continue
        name=doc['name']
        with np.load(CACHE/name/'data.npz') as z:
            arr=dict(z)
        for r in doc['windows']:
            i=r['center']
            data={k:a[i-60:i+60-int(k in ('raw','changes'))] for k,a in arr.items()}
            results[name+'_'+str(i)]=test(dict(data,fps=20),r['opposed']) if r['opposed'] else dict(opposed=[],radial=[])
    save(OUT/'radial.json',results)
if __name__=='__main__':main()
