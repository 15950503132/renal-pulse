"""Cache a blind result before reading any synthetic ground truth for that case."""
from v8_inputs import OLD,INPUT,HERE,load,save,cv,np,VIP,hashlib
from v8_run import datasets
from v8_refine import center_window
from v9_curves import OUT,WORK
from v9_phase import window
from v6_phase import paths_for,features
from v9_phase import detect

def run():
    cv.setNumThreads(3)
    OUT.mkdir(exist_ok=True)
    locked=OUT/'detector.json'
    fp=hashlib.sha256((HERE/'v9_phase.py').read_bytes()).hexdigest()
    if locked.exists():assert load(locked)['sha']==fp
    else:save(locked,dict(sha=fp,top=1,rate_tol=6,point_tol=60,axis_tol=20,line_tol=30))
    net=VIP()
    base=load(OUT/'v8_replay.json')
    def cases():
        for p in sorted(WORK.glob('curve_*.npz')):
            with np.load(p) as z:yield p.stem,dict(z),[640,360]
        for p in sorted(INPUT.glob('[DF]?.npz')):
            with np.load(p) as z:yield p.stem,dict(z),[640,360]
        yield from datasets()
    rows={}
    for name,data,grid in cases():
        synthetic=name.startswith('curve_') or name in base
        res=window(data,ablation=synthetic)
        res['grid']=grid
        if name.startswith('curve_'):
            save(OUT/(name+'.json'),load(WORK/(name+'.json')))
            center=cv.imread(str(INPUT/(name[6]+'00.png')))
            res['baseline']=center_window(data,center,net)['centers']
        elif name in base:res['baseline']=base[name]['centers']
        rows[name]=res
        if len(rows)%20==0:print(len(rows),name,flush=True)
        if len(rows)==55:save(OUT/'hd_blind.json',rows)
    assert len(rows)==239
    save(OUT/'blind.json',rows)
    # Reference-rate comparisons never feed back into blind searches.
    frequencies={r['name']:r['rate'] for r in load(HERE/'v8_results/scores.json') if r['method']=='base'}
    guided={}
    for name,data,grid in cases():
        if name not in base and not name.startswith('curve_'):continue
        rate=frequencies.get(name) if name in base else load(WORK/(name+'.json'))['rate']
        info,_=paths_for(**data)
        if info and info['valid'].sum()>=60:
            feat=features(info)
            good=rate or 90
            other=good+30 if good<=120 else good-30
            guided[name]=dict(reference=good,wrong=other,guided=detect(feat,info,good),mismatch=detect(feat,info,other))
        else:guided[name]=dict(guided=[],mismatch=[])
    save(OUT/'guided.json',guided)
if __name__=='__main__':run()
