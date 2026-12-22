"""Reproduce development results from the bundled numerical tracks and score native trials."""
import argparse,csv
import numpy as np
import cv2 as cv
from replay_motion import verify,records,GROUPS
from v9_eval import score,references,native
from v10_phase import spectrum,detect,window
from v10_challenge import ROOT,OUT,CLIPS,CASES,load,save,freeze

METHODS=('v9','plain','v10')
RENAL={'lap_lower','lap_upper','lap_pole','lap_pedicle','robot_early','robot_fat','robot_vessel','robot','hand'}

def write_table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def development():
    total=verify()
    archived=load(ROOT/'v9_results/blind.json')
    predictions={}
    for group in GROUPS:
        for name,info in records(group):
            predictions[name]=dict(v9=archived[name]['blind'],
                plain=detect(spectrum(info,False),info),v10=detect(spectrum(info),info))
    truth=references()
    if set(predictions)!=set(truth) or len(truth)!=total:raise ValueError('incomplete development set')
    rows=[]
    for name,results in predictions.items():
        r=truth[name]
        for method,spots in results.items():
            row=score(name,r,method,spots)
            xy=native([spots[0]['x'],spots[0]['y']]) if spots else [None,None]
            rows.append(dict(row,x=xy[0],y=xy[1],target_x=r['target'][0],target_y=r['target'][1]))
    write_table(OUT/'development.csv',rows)
    return rows

def challenge():
    rows=[]
    for name,center in CLIPS:
        doc=load(OUT/(name+'.json'))
        if doc['name']!=name or doc['center']!=center:raise ValueError(name)
        if doc['status']!='ok':
            print('no track, excluded background',name,doc['status'])
            continue
        if [(q['kind'],q['rate'],q['amp']) for q in doc['cases']]!=CASES:raise ValueError(name)
        scale=1920/doc['size'][0]
        for q in doc['cases']:
            for method in METHODS:
                p=q[method]
                xy=[p[0]['x'],p[0]['y']] if p else [None,None]
                err=float(np.linalg.norm(np.subtract(xy,doc['target']))) if p and q['rate'] else None
                delta=abs(q['rate']-p[0]['bpm']) if err is not None else None
                rows.append(dict(name=name,method=method,kind=q['kind'],amp=q['amp'],rate=q['rate'],
                    count=len(p),bpm=p[0]['bpm'] if p else None,
                    error=round(err*scale,3) if err is not None else None,df=delta,
                    hit=bool(err is not None and err*scale<=60 and delta<=6),
                    status=q['status'],seconds=q.get('seconds'),width=doc['size'][0],height=doc['size'][1],
                    amp_native=round(q['amp']/scale,4),error_native=err,x=xy[0],y=xy[1],
                    target_x=doc['target'][0],target_y=doc['target'][1]))
    write_table(OUT/'renal.csv',rows)
    return rows

def summarize(rows):
    def stats(method):
        r=[s for s in rows if s['method']==method]
        pos=[s for s in r if s['rate']]
        hit=[s for s in pos if s['hit']]
        controls=[s for s in r if not s['rate']]
        weak=[s for s in pos if s['amp']<1]
        return dict(n=len(pos),hit=len(hit),weak_n=len(weak),weak_hit=sum(q['hit'] for q in weak),
            wrong=sum(q['count']>0 and not q['hit'] for q in pos),quiet=sum(not q['count'] for q in pos),
            median_hit_error=round(float(np.median([s['error'] for s in hit])),2) if hit else None,
            curve_hits=sum(q.get('line_hit',False) for q in hit) if 'line_hit' in r[0] else None,
            control_n=len(controls),control_spots=sum(s['count']>0 for s in controls))
    return {m:stats(m) for m in METHODS}

def real():
    from v8_run import datasets
    prior=load(ROOT/'v9_results/blind.json')
    rows=[]
    for name,data,grid in datasets():
        if name.rsplit('_',1)[0] not in RENAL:continue
        q=window(data)
        spots=q['spots']
        rows.append(dict(name=name,status=q['status'],v9=len(prior[name]['blind']),v10=len(spots),
            bpm=spots[0]['bpm'] if spots else None,x=spots[0]['x'] if spots else None,
            y=spots[0]['y'] if spots else None))
    if len(rows)!=128:raise ValueError('incomplete renal cache')
    write_table(OUT/'original.csv',rows)
    print('original',len(rows),sum(r['status'] in ('candidate','quiet') for r in rows),
          sum(bool(r['v9']) for r in rows),sum(bool(r['v10']) for r in rows))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--original',action='store_true',help='needs local v7 motion cache')
    parser.add_argument('--renal',action='store_true',help='score precomputed renal challenge')
    args=parser.parse_args()
    cv.setNumThreads(3)
    freeze()
    if args.original:real()
    for study,func in [('renal',challenge)] if args.renal else [('development',development)]:
        result=summarize(func())
        print(study,result)
        save(OUT/(study+'_summary.json'),result)
