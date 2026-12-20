"""Compare like-for-like reference-rate methods, rate perturbations and unmodified controls."""
from v9_eval import references,OUT,WORK,HERE,np,save,load,score
from v8_inputs import INPUT,cv
from v61 import analyze
from v6_phase import paths_for,features
from v9_phase import detect

def archive(name):
    p=WORK if name.startswith('curve_') else (INPUT if len(name)==2 else HERE/'v6_cache')
    with np.load(p/(name+'.npz')) as z:return dict(z)

def rate_grid():
    cv.setNumThreads(3)
    cases=references()
    rows=[]
    for n,r in cases.items():
        data=archive(n)
        info,_=paths_for(**data)
        feat=features(info) if info and info['valid'].sum()>=60 else None
        # Every control is scored at each positive rate tested on the same footage.
        rr=[r['rate']] if r['amp'] else sorted(set(a['rate'] for k,a in cases.items() if a['amp'] and k.replace('curve_','')[0]==n[0]))
        for rate in rr:
            base=analyze(data,np.array([3.,3.]),hr=rate)['spots']
            for shift in ([-4,0,4] if r['amp'] else [0]):
                v=detect(feat,info,rate+shift) if feat is not None else []
                rows.append(dict(score(n,r,'guided',v),input_rate=rate+shift,delta=shift))
                if shift==0:
                    rows.append(dict(score(n,r,'baseline',base),input_rate=rate,delta=0))
                    rows.append(dict(score(n,r,'baseline' if base else 'guided',base or v),method='union',input_rate=rate,delta=0))
        if len(rows)%20==0:print(n,flush=True)
    save(OUT/'reference.json',rows)
    for method,shift in [('baseline',0),('guided',-4),('guided',0),('guided',4),('union',0)]:
        z=[r for r in rows if r['method']==method and r['delta']==shift]
        pos=[r for r in z if r['amp']]
        neg=[r for r in z if not r['amp']]
        print(method,shift,sum(r['hit'] for r in pos),sum(r['hit'] for r in pos if r['amp']<1),sum(r['count']>0 for r in neg),len(neg))
if __name__=='__main__':rate_grid()
