"""Post-detection scoring. Distances and line errors are measured in source pixels."""
from v9_curves import WORK,OUT,HERE,load,save,np
import csv
METHODS=['baseline','unfolded','blind','guided','mismatch','combined']
def references():
    refs={}
    for r in load(HERE/'v8_results/scores.json'):
        if r['method']!='base':continue
        refs[r['name']]=dict(rate=r['rate'],amp=r['amp'],target=[r['target_x'],r['target_y']],kind=r['shape'])
    for f in (WORK if (WORK/'curve_A0.json').exists() else OUT).glob('curve_*.json'):
        a=load(f)
        refs[f.stem]=dict(a,target=a['curve'][len(a['curve'])//2])
    return refs

def native(pt):
    return (np.asarray(pt)+.5)*3-.5

def score(name,r,method,points):
    s=points[0] if points else None
    err=df=lineerr=angle=coverage=None
    ok=bool(s and r['amp'])
    if ok:
        xy=np.array([s['x'],s['y']])
        if method!='baseline':xy=native(xy)
        err=round(float(np.linalg.norm(xy-r['target'])),3)
        df=abs(s['bpm']-r['rate'])
        if 'curve' in r and s.get('line'):
            line=s['line']
            pts=native(line['points'])
            gold=np.asarray(r['curve'])
            diff=np.linalg.norm(pts[:,None]-gold,axis=2)
            lineerr=round(float(np.median(diff.min(1))),3)
            interp=np.concatenate([np.linspace(a,b,20) for a,b in zip(pts,pts[1:])])
            coverage=round(float((np.linalg.norm(interp[:,None]-gold,axis=2).min(0)<=30).mean()),4)
            angle=round(float(abs((line['axis']-r['angle']+90)%180-90)),2)
    hit=bool(ok and df<=6 and err<=60)
    return dict(name=name,method=method,kind=r['kind'],amp=r['amp'],rate=r['rate'],count=len(points),
             bpm=s['bpm'] if s else None,error=err,df=df,hit=hit,has_line=bool(s and s.get('line')),
             line_error=lineerr,axis_error_deg=angle,coverage=coverage,
             line_hit=bool(hit and angle is not None and angle<=20 and lineerr<=30 and coverage>=.5))

def combined(d):
    if d['baseline']:return d['baseline']
    return [s for s in d['blind'] if s['coherence']>=.72 and s['support']>=6 and s['line']][:1]

def summarize(rows,keys):
    ss=[]
    for m in METHODS:
        a=[r for r in rows if r['name'] in keys and r['method']==m]
        p=[r for r in a if r['amp']]
        hit=[r for r in p if r['hit']]
        false=sum(bool(r['count']) for r in a if not r['amp'])
        err=round(float(np.median([r['error'] for r in hit])),2) if hit else None
        ss.append(dict(method=m,n=len(p),hit=len(hit),error=err,extra=sum(bool(r['count']) and not r['hit'] for r in p),
                     lines=sum(r['has_line'] for r in p),line_hit=sum(r['line_hit'] for r in p),controls=false,zeros=len(a)-len(p)))
    return ss

def build():
    data=load(OUT/'blind.json')
    guided=load(OUT/'guided.json')
    refs=references()
    rows=[]
    for n,r in refs.items():
        d=dict(data[n],**guided[n])
        d['combined']=combined(d)
        for m in METHODS:rows.append(dict(score(n,r,'baseline' if m=='combined' and d['baseline'] else m,d[m]),method=m))
    result={}
    for label,cond in [('original',lambda n,r:len(n)==3),('new',lambda n,r:len(n)==2),('curves',lambda n,r:'curve' in r),
                       ('weak',lambda n,r:0<r['amp']<1),('all',lambda n,r:True)]:
        summary=summarize(rows,[n for n,r in refs.items() if cond(n,r)])
        result[label]=summary
        print(label,[(s['method'],s['hit'],s['n'],s['extra'],s['controls'],s['line_hit']) for s in summary])
    save(OUT/'summary.json',result)
    save(OUT/'scores.json',rows)
    with (OUT/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
if __name__=='__main__':build()
