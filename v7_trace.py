"""Cross-check selected time interval in native grayscale frames using direct LK tracks."""
from v7_collect import CACHE,OUT,load,save,cv,np,renal
from hd_video import frames
from hybrid import mask_grid

def crosscheck():
    tag='robot_fat_24_848'
    d=load(OUT/tag/'blind.json')
    p=next(q for name,q,*_ in renal() if name=='robot_fat')
    a=np.array([cv.cvtColor(f,6) for f in frames(p,(848,480),216,192)])
    scores=np.load(CACHE/tag/'data.npz')['scores'][-192:]
    exclude=mask_grid(scores,(106,60))
    y,x=np.mgrid[40:415:8,153:700:8]
    ref=np.stack([x.ravel(),y.ravel()],axis=1).astype('f')
    track=np.zeros((192,len(ref),2),'f')
    track[96]=ref
    good=np.ones(len(ref),bool)
    for s in [-1,1]:
        for i in range(96+s,192 if s==1 else -1,s):
            j=i-s
            def lk(v,w,x):
                return cv.calcOpticalFlowPyrLK(a[v],a[w],x,None,winSize=(21,21),maxLevel=2)
            t,ok,err=lk(j,i,track[j])
            back,okb,_=lk(i,j,t)
            good&=ok[:,0].astype(bool)&okb[:,0].astype(bool)&(np.linalg.norm(back-track[j],axis=1)<1.)&(err[:,0]<22)
            good&=((t>[130,12])&(t<[715,433])).all(1)
            track[i]=np.clip(t,[0,0],[847,479])
    ix,iy=(track//8).astype(int).transpose(2,0,1)
    good&=~exclude[np.arange(192)[:,None],iy,ix].any(0)
    assert good.sum()>100
    pos=ref[good]
    delta=track[:,good]-pos
    relative=delta-np.median(delta,axis=1,keepdims=True)
    # Anchor at 220s from the two preselected V6.1 tracks.
    targets=[w['spots'][0]['xy'][72+int((220-w['source_s'])*24)] for w in d['windows'][-2:]]
    anchor=np.mean(targets,axis=0)
    distance=np.linalg.norm(pos-anchor,axis=1)
    areas={'local':distance<=40,'remote':distance>=120}
    result=dict(anchor=anchor.tolist(),targets=targets,total=len(ref),tracked=int(good.sum()),stats=[])
    for start,end in [(0,96),(96,192),(0,192)]:
        n=end-start
        f=np.arange(45,151)
        t=np.arange(n)/24
        # Remove a linear trend and suppress very slow drift by differencing.
        vel=np.diff(relative[start:end],axis=0)
        vel-=vel.mean(0)
        w=np.hanning(n-1)
        coeff=np.einsum('ft,tp->fp',2*np.exp(-2j*np.pi*f[:,None]*t[None,:-1]/60)*w/w.sum(),vel.reshape(n-1,-1),optimize=False)
        # Convert velocity harmonic amplitude to displacement pixels.
        amp=np.linalg.norm(coeff.reshape(len(f),-1,2),axis=2)/(2*np.sin(np.pi*f/1440))[:,None]
        peak=f[amp.argmax(0)]
        for region,z in areas.items():
            assert z.sum()>0
            y=np.median(amp[:,z],axis=1)
            result['stats'].append(dict(start=216+start/24,end=216+end/24,region=region,count=int(z.sum()),
                median_spectrum_peak=int(f[y.argmax()]),near105=int((abs(peak[z]-105)<=6).sum()),
                amplitude105=float(y[60]),spectrum=y.round(5).tolist()))
        if n==192:
            np.savez(OUT/'lk.npz',pos=pos,peak=peak,amp105=amp[60],xy=track[:,good])
    save(OUT/'lk.json',result)
    print(result['tracked'],anchor)
    for row in result['stats']:print({k:v for k,v in row.items() if k!='spectrum'})

if __name__=='__main__':
    cv.setNumThreads(3)
    crosscheck()
