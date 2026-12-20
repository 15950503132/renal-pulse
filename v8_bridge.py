"""Audit whether delayed annotations support backward tracking. No auto-labeling."""
from v8_inputs import OUT,CACHE,cv,np,load,save

def audit(name):
    folder=CACHE/name
    gray=np.load(folder/'bridge.npz')['g']
    label=cv.imread(str(folder/'labels.png'),0)==3
    outer=cv.distanceTransform((~label).astype('uint8'),cv.DIST_L2,5)
    region=(outer>8)&(outer<60)
    groups=[]
    for mask in (label,region):
        pts=cv.goodFeaturesToTrack(gray[-1],160,.003,6,mask=mask.astype('uint8'),blockSize=7)
        groups.append(pts.reshape(-1,2) if pts is not None else np.zeros((0,2),'f'))
    p=np.vstack(groups)
    tags=np.arange(len(p))<len(groups[0])
    p0=p.copy()
    alive=np.ones(len(p),bool)
    history=[]
    # Individually check every transition, then check drift over the complete return.
    for s in (-1,1):
        for i in (range(len(gray)-1,0,-1) if s==-1 else range(len(gray)-1)):
            if not alive.any():break
            j=i+s
            def step(a,b,q):return cv.calcOpticalFlowPyrLK(gray[a],gray[b],q,None,winSize=(21,21),maxLevel=3)
            dst,ok,err=step(i,j,p)
            back,okb,_=step(j,i,dst)
            valid=(ok[:,0]>0)&(okb[:,0]>0)&(err[:,0]<20)&(np.linalg.norm(p-back,axis=1)<1)
            alive&=valid&((dst>[12,12])&(dst<[628,348])).all(1)
            p=dst.clip([0,0],[639,359]).astype('f')
            if s==-1:history.append([j,int((alive&tags).sum()),int((alive&~tags).sum())])
        if s==-1:
            before=p.copy()
            reached=alive.copy()
    survived=alive&(np.linalg.norm(p-p0,axis=1)<=3)
    row=dict(name=name,steps=len(gray)-1,initial=list(map(len,groups)),
             reached=[int((reached&k).sum()) for k in (tags,~tags)],
             cycle=[int((survived&k).sum()) for k in (tags,~tags)],history=history)
    pics=[]
    for f,q,mask in [('reference.png',p0,np.ones(len(tags),bool)),('60.jpg',before,survived)]:
        pic=cv.imread(str(folder/f))
        if f=='reference.png':pic[label]=(pic[label]*.55+np.array([80,245,100])*.45).astype('uint8')
        for pt,k,good in zip(q,tags,mask):
            if good:cv.circle(pic,tuple(np.rint(pt).astype(int)),3,(80,235,255) if k else (250,200,30),-1,cv.LINE_AA)
        pics.append(pic)
    cv.imwrite(str(OUT/(name+'.jpg')),np.hstack(pics))
    return row

if __name__=='__main__':
    cv.setNumThreads(3)
    rows=[audit(name) for name in ['D01','D03']]
    save(OUT/'bridges.json',rows)
    for r in rows:print(r['name'],r['initial'],r['reached'],r['cycle'])
