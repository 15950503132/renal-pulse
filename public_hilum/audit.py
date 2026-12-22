from analyze import *
from hybrid import mask_grid
cv.setNumThreads(3)
def audit(start,frame):
    d=json.loads((DIR/f'{start}.json').read_text())
    row=next(x for x in d['windows'] if x['frame']==frame)
    s=row['v10'][0]
    with np.load(DIR/f'{start}.npz') as z:a=dict(z)
    path=np.asarray(s['xy'])
    middle=len(path)//2
    u=frame-middle
    mask=mask_grid(a['scores'][u:u+len(path)],(256,144))
    dist=[]
    for m,pt in zip(mask,path):
        dist.append(float(cv.distanceTransform((~m).astype('uint8'),cv.DIST_L2,5)[int(pt[1]/2.5),int(pt[0]/2.5)]*7.5))
    out=[]
    for offset in range(-60,61,15):
        j=frame-90+offset
        if j<0 or j+180>len(a['scores']):continue
        seg={k:v[j:j+180-int(k in ('raw','changes'))] for k,v in a.items() if k!='fps'}
        info,status=paths_for(**seg,fps=float(RATE))
        if info is None or info['valid'].sum()<60 or not 0<=middle+offset<len(path):
            out.append(dict(offset=offset,quality=status));continue
        f=v10.spectrum(info)
        pos=path[middle+offset]
        spots=v10.detect(f,info)
        k=f['fit'].argmax(0)
        good=f['ok']&(np.linalg.norm(f['ref']-pos,axis=1)<=20)
        rate=f['freqs'][k]
        fit=f['fit'][k,np.arange(len(k))]
        near=good&(abs(rate-s['bpm'])<=6)
        matched=[r['bpm'] for r in spots if abs(r['bpm']-s['bpm'])<=6 and np.linalg.norm(np.asarray([r['x'],r['y']])-pos)<=20]
        out.append(dict(offset=offset,quality='ok',seconds=info['seconds'],same=matched,valid=int(good.sum()),
               in_band=int(near.sum()),max_fit=round(float(fit[near].max()),4) if near.any() else None))
        if offset==0:
            ids=np.argsort(np.linalg.norm(f['ref']-pos,axis=1))[:5]
            v=f['v'][:,ids].mean(1)
            x,y=v.T
            angle=.5*np.arctan2(2*(x*y).sum(),(x*x-y*y).sum())
            signal=(np.cos(angle)*x+np.sin(angle)*y)
            trace=signal.round(6).tolist()
    res=dict(start=start,frame=frame,measured=s['bpm'],time=row['time'],nearest_mask_px=min(dist),
             center_mask_px=dist[middle],offsets=out,low_change=int((a['changes'][u:u+len(path)-1]<.12).sum()))
    print(res)
    (DIR/f'audit_{start}_{frame}.json').write_text(json.dumps(dict(res,trace=trace),indent=1))
if __name__=='__main__':
    for start in [516,554,628]:
        for r in json.loads((DIR/f'{start}.json').read_text())['windows']:
            if r['v10']:audit(start,r['frame'])
