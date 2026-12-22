"""Link *different* center times and demodulate once per original frame, offline only."""
import numpy as np
from v9_phase import cycles
from v11_phase import spectrum,detect,region
from v6_phase import paths_for

def local_signal(f,spot):
    p=np.asarray([spot['x'],spot['y']])
    r=spot['bpm']
    idx=np.argmin(abs(f['freqs']-r))
    distance=np.linalg.norm(f['ref']-p,axis=1)
    w=f['fit'][idx]*np.exp(-.5*(distance/14)**2)*f['ok']*(distance<=26)
    seed=int(w.argmax())
    z=f['coeff'][idx]
    unit=z/(np.linalg.norm(z,axis=1)[:,None]+1e-9)
    agree=(unit*unit[seed].conj()).real.sum(1)
    ok=(w>.04)&(abs(agree)>.75)
    if ok.sum()<4:return None
    return np.average(f['v'][:,ok]*np.sign(agree[ok])[None,:,None],axis=1,weights=w[ok])

def nodes(info,center):
    f=spectrum(info)
    strict=detect(f,info)
    weak=region(f,info,relaxed=True)
    allspots=list(strict)
    for s in weak:
        if not any(np.hypot(s['x']-q['x'],s['y']-q['y'])<40 for q in allspots):
            allspots.append(dict(s,method='provisional'))
    return [dict(spot=s,center=center,start=center-len(s['xy'])//2,signal=local_signal(f,s)) for s in allspots]

def link(prev,cur,fps):
    dt=cur['center']-prev['center']
    if dt<=0 or dt>1.1*fps or abs(prev['spot']['bpm']-cur['spot']['bpm'])>6:return None
    if prev['signal'] is None or cur['signal'] is None:return None
    a=max(prev['start'],cur['start'])
    b=min(q['start']+len(q['signal']) for q in (prev,cur))
    if b-a<2*fps:return None
    def overlap(q):
        span=slice(a-q['start'],b-q['start'])
        return np.asarray(q['spot']['xy'])[span],q['signal'][span]
    p,x=overlap(prev);q,y=overlap(cur)
    dist=np.linalg.norm(p-q,axis=1)
    if np.median(dist)>20 or np.percentile(dist,90)>28:return None
    corr=float((x*y).sum()/(np.linalg.norm(x)*np.linalg.norm(y)+1e-12))
    if abs(corr)<.5:return None
    return (float(np.median(dist))+10*(1-abs(corr)),1 if corr>0 else -1)

def combine(chain,fps):
    """Pick the closest center at each original timestamp. No duplicated samples."""
    left=min(q['start'] for q in chain)
    right=max(q['start']+len(q['signal']) for q in chain)
    idx=np.arange(left,right)
    dist=np.full(len(idx),np.inf)
    v=np.zeros((len(idx),2))
    for q in chain:
        t=idx-q['start']
        d=np.abs(idx-q['center'])
        good=(t>=0)&(t<len(q['signal']))&(d<dist)
        v[good]=q['signal'][t[good]]*q['sign']
        dist[good]=d[good]
    if not np.isfinite(dist).all():raise ValueError('noncontiguous observations')
    return v

def confirm(chain,fps):
    if len(chain)<3 or not any(q['spot']['method']!='provisional' for q in chain):return None
    if chain[-1]['center']-chain[0]['center']<1.9*fps:return None
    rates=np.array([q['spot']['bpm'] for q in chain])
    if np.ptp(rates)>8:return None
    v=combine(chain,fps)
    if len(v)<max(len(q['signal']) for q in chain)+.95*fps:return None
    t=(np.arange(len(v))-len(v)//2)/fps
    # Reject a track dominated by an unrelated stronger oscillation or by a single burst.
    freq=np.arange(30,211)
    z=np.einsum('kt,td->kd',np.exp(-2j*np.pi*freq[:,None]*t/60),v,optimize=False)
    rate=int(freq[np.linalg.norm(z,axis=1).argmax()])
    if not 45<=rate<=150 or max(abs(rate-rates))>6:return None
    demod=cycles(v[:,None],t,rate)
    if demod is None:return None
    _,coherence,fraction,n=demod
    if n<5 or coherence[0]<.53 or fraction[0]<.78:return None
    return dict(rate=rate,coherence=float(coherence[0]),cycles=n,unique_frames=len(v),
                centers=[q['center'] for q in chain],strict=sum(q['spot']['method']!='provisional' for q in chain))

def aggregate(rows,fps):
    chains=[]
    last=[]
    for row in rows:
        current=row['nodes']
        edges=[]
        for i,a in enumerate(last):
            for j,b in enumerate(current):
                result=link(a,b,fps)
                if result is not None:edges.append((result[0],i,j,result[1]))
        used=set();assigned=set()
        for cost,i,j,sign in sorted(edges):
            if i in used or j in assigned:continue
            old=last[i]
            key=old['chain']
            if abs(current[j]['spot']['bpm']-chains[key][0]['spot']['bpm'])>6:continue
            current[j].update(chain=key,sign=sign*old['sign'])
            chains[key].append(current[j])
            used.add(i);assigned.add(j)
        for j,q in enumerate(current):
            if j not in assigned:
                q.update(chain=len(chains),sign=1)
                chains.append([q])
        last=current
    events=[]
    for chain in chains:
        if len(chain)<3:continue
        # Require the whole linked chain to pass; do not search subsets.
        event=confirm(chain,fps)
        if event is not None:
            events.append(event)
            for q in chain:q['event']=len(events)
    return events

def sequence(windows,fps):
    rows=[]
    for center,data in windows:
        info,status=paths_for(**data)
        usable=info is not None and info['valid'].sum()>=60
        rows.append(dict(frame=center,status='ok' if usable else status if info is None else 'coverage',
                         nodes=nodes(info,center) if usable else []))
    events=aggregate(rows,fps)
    for r in rows:
        r['spots']=[dict(q['spot'],event=q.get('event')) for q in r.pop('nodes')
                    if q['spot']['method']!='provisional' or q.get('event')]
    return dict(rows=rows,events=events)
