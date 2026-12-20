"""Evaluation on center-frame coordinates. All synthetic metrics are in original pixels."""
from v8_inputs import HERE,OLD,OUT,INPUT,np,cv,load,save
from v8_consensus import pair
from v8_refine import corrected
from v8_source import rank
from hybrid import mask_grid
from v8_run import datasets
import csv

def prior_gate():
    # Re-rank a copy of the detector's retained motion shortlist, never insert new spots.
    raw=load(OUT/'blind.json')['results']
    def allcases():
        yield from datasets()
        for p in sorted(INPUT.glob('[DF]?.npz')):
            with np.load(p) as z:yield p.stem,dict(z),[640,360]
    log={}
    for name,a,grid in allcases():
        res=raw[name] if name in raw else load(OUT/(name+'.json'))
        prior=np.load(INPUT/(name+'.npy'))
        y=len(a['scores'])//2
        mask=mask_grid(a['scores'][y-1:y+2],tuple(np.array(grid)//8))[1]
        tools=cv.resize(mask.astype('uint8'),prior.shape[::-1],interpolation=0)>0
        short=res['motion']
        orig=rank(short,prior,grid)
        filtered=rank(short,prior*(~tools),grid)
        def top(pts):return [pts[0][k] for k in ('x','y')] if pts else None
        log[name]=dict(before=int((prior>=128).sum()),removed=int(((prior>=128)&tools).sum()),
            flip=top(short)!=top(orig),gated_flip=top(short)!=top(filtered),
            order=[dict(x=s['x'],y=s['y'],vip=s['vip']) for s in filtered])
    save(OUT/'gate.json',log)
    print('gates',len(log),[k for k,v in log.items() if v['flip']],[k for k,v in log.items() if v['gated_flip']])

def get_cases():
    ref=load(HERE/'v6_results'/'all.json')
    radial=load(OUT/'radial.json')
    det=load(OUT/'blind.json')['results']
    for z in ref:
        if z['method']!='fusion_blind':continue
        name=z['case']
        base=load(HERE/'v6_results'/name/'fusion_blind.json')['spots']
        new=det[name]
        yield name,'shift' if z['amplitude'] else 'zero',z['frequency'] or 0,z['amplitude'],z['target'],dict(
            base=base,motion=new['motion'],fused=new['fused'],paired=pair(base,new['fused'],[3,3]),**radial[name])
    for p in sorted(OUT.glob('[DF]?.json')):
        z=load(p)
        yield p.stem,z['kind'],z['freq'],z['amp'],z['ref'] if z['amp'] else None,dict(
            **{k:z[k] for k in ('base','motion','fused','paired')},**radial[p.stem])

def summarize():
    rows=[]
    for name,kind,rate,amp,pt,methods in get_cases():
        methods['aligned']=corrected(methods['base'],methods['fused'],[3,3])
        for method,pts in methods.items():
            cand=[]
            for s in pts:
                xy=np.array([s['x'],s['y']])
                if method not in ('base','paired','aligned'):xy=(xy+.5)*3-.5
                error=round(float(np.linalg.norm(xy-pt)),3) if amp else None
                hit=bool(amp and error<=60 and abs(s['bpm']-rate)<=6)
                cand.append(dict(x=round(float(xy[0]),2),y=round(float(xy[1]),2),bpm=s['bpm'],distance=error,hit=hit))
            top=cand[0] if cand else {}
            rows.append(dict(name=name,method=method,shape=kind,rate=rate,amp=amp,
                target_x=pt[0] if pt else None,target_y=pt[1] if pt else None,
                count=len(cand),x=top.get('x'),y=top.get('y'),bpm=top.get('bpm'),distance=top.get('distance'),
                hit=top.get('hit',False),any_hit=any(s['hit'] for s in cand),refined=bool(pts and pts[0].get('paired'))))
    save(OUT/'scores.json',rows)
    with (OUT/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for group in ['ABC','DF']:
        for m in ('base','motion','fused','paired','aligned','opposed','radial'):
            subset=[s for s in rows if s['name'][0] in group and s['method']==m]
            positives=[s for s in subset if s['amp']]
            hits=[s for s in positives if s['hit']]
            err=[s['distance'] for s in hits]
            print(group,m,len(hits),sum(s['any_hit'] for s in positives),round(float(np.median(err)),2) if err else None,
                sum(s['count']>0 and not s['amp'] for s in subset),sum(s['refined'] for s in positives))
    for r in rows:
        if r['name'][0] in 'DF' and r['hit']:print(r['name'],r['method'],r['distance'])
if __name__=='__main__':
    summarize()
    prior_gate()
