"""Paired comparison, with old controls kept separate from new factorial trials."""
import sys,hashlib,json
import numpy as np
import cv2 as cv
from v11_cases import ROOT,OUT,CACHE,CLIPS,NEW,FACTORS,CASES,load,save
from v10_eval import write_table
from replay_motion import records,verify,GROUPS
from v9_eval import score,references
from v11_phase import spectrum,baseline,region
from v10_challenge import fingerprint

def paired(info):
    if info is None:return dict(v10=[],region=[],v11=[])
    f=spectrum(info)
    base=baseline(f,info)
    area=region(f,info)
    return dict(v10=base,region=area,v11=base or area)

def lock():
    setup=dict(new=NEW,factors=FACTORS,tol_1920=60,tol_rate=6,top=1,
         sha256={f:fingerprint(f) for f in ['v10_phase.py','v11_phase.py','v6_phase.py',
                  'v9_phase.py','v11_cases.py','v11_eval.py','v10_challenge.py',
                  'hybrid.py','instrument_model/best.pt','wave_phase.py']})
    path=OUT/'protocol.json'
    if path.exists():
        if load(path)!=json.loads(json.dumps(setup)):raise ValueError('protocol mismatch')
    else:save(path,setup)

def dev():
    total=verify()
    refs=references()
    rows=[]
    for g in GROUPS:
        for name,info in records(g):
            for key,spots in paired(info).items():
                row=score(name,refs[name],key,spots)
                rows.append(row)
    if len(rows)!=3*total:raise ValueError('missing input')
    return rows

def restore(p):
    with np.load(p,allow_pickle=False) as z:info=dict(z)
    info.update(shape=tuple(info['shape']),fps=float(info['fps']),seconds=int(info['seconds']))
    return info

def renal(new=False):
    rows=[]
    for name,center in NEW if new else CLIPS:
        doc=load(CACHE/f'{name}_{center}.json')
        if doc['status']!='ok':
            print('excluded',doc['key'],doc['status'])
            continue
        if not new:prev=load(ROOT/'v10_results'/(name+'.json'))
        cases=doc['cases']
        assert [(c['kind'],c['rate'],c['amp']) for c in cases]==(FACTORS if new else CASES)
        for i,c in enumerate(cases):
            info=restore(CACHE/c['name']) if c['status']=='ok' else None
            pred=paired(info)
            if not new:
                def coord(x):return [[q['x'],q['y'],q['bpm']] for q in x]
                np.testing.assert_allclose(coord(pred['v10']),coord(prev['cases'][i]['v10']),atol=.02)
            for m,spots in pred.items():
                s=spots[0] if spots else None
                point=[(s[k]+.5)*doc.get('scale',1)-.5 for k in ('x','y')] if s else [None,None]
                err=float(np.linalg.norm(np.subtract(point,doc['target']))*1920/doc['width']) if s and c['rate'] else None
                df=abs(s['bpm']-c['rate']) if err is not None else None
                rows.append(dict(name=doc['key'],method=m,kind=c['kind'],rate=c['rate'],amp=c['amp'],
                      status=c['status'],count=len(spots),bpm=s['bpm'] if s else None,
                      error=round(err,3) if err is not None else None,df=df,hit=bool(err is not None and err<=60 and df<=6),
                      x=point[0],y=point[1],target_x=doc['target'][0],target_y=doc['target'][1],
                      fit=s['score'] if s else None,coherence=s.get('coherence') if s else None))
    return rows

def report(rows):
    summary={}
    for m in ['v10','region','v11']:
        pos=[q for q in rows if q['method']==m and q['rate']]
        neg=[q for q in rows if q['method']==m and not q['rate']]
        hit=[q for q in pos if q['hit']]
        summary[m]=dict(n=len(pos),hit=len(hit),weak_n=sum(q['amp']<1 for q in pos),
              weak_hit=sum(q['amp']<1 for q in hit),wrong=sum(bool(q['count']) and not q['hit'] for q in pos),
              quiet=sum(not q['count'] for q in pos),neg=len(neg),controls=sum(bool(q['count']) for q in neg),
              median_error=round(float(np.median([q['error'] for q in hit])),2) if hit else None,
              line=sum(q['line_hit'] for q in pos) if pos and 'line_hit' in pos[0] else None)
    return summary
if __name__=='__main__':
    cv.setNumThreads(3)
    OUT.mkdir(exist_ok=True)
    for study in sys.argv[1:]:
        if study=='lock':lock();continue
        if study=='new':
            if not (OUT/'protocol.json').is_file():raise ValueError('freeze before evaluation')
            lock()
        if study not in ('dev','renal','new'):raise ValueError(study)
        rows=dev() if study=='dev' else renal(study=='new')
        result=report(rows)
        print(study,result,flush=True)
        write_table(OUT/(study+'.csv'),rows)
        save(OUT/(study+'.json'),result)
