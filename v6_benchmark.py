"""Evaluate blind search, field exclusion only, known rate, mismatched rate."""
import csv
import time
import copy
from semi_video import evaluate
from v6_cache import *
from v6_frozen import candidates,paths_for,features
from v6_challenge import trials,STUDY,freeze
from hd_run import Result
from detector import STATUS

MODES=['v5','fov','blind','reference','wrong']
NAMES=['V5','V5 加视野筛选','V6 盲检','V6 给定频率','V6 错频对照']


def screened(v5,valid):
    out=copy.deepcopy(v5)
    spots=[]
    for s in v5['spots']:
        i,j=np.floor((np.array(s['xy'])+.5)/24).astype(int).T
        if valid[j,i].all():spots.append(s)
    out['spots']=spots
    if not spots and out['status']=='candidate':out['status']='quiet'
    return out


def one(name,key,code,hr,a,doc):
    path=CACHE/(name+'.npz')
    deadline=time.time()+270
    while not path.exists():
        if time.time()>deadline:raise FileNotFoundError(path)
        time.sleep(2)
    with np.load(path) as z:data=dict(z)
    fps=float(data['fps'])
    def native(r,sec,info):
        return as_native(r,len(data['scores'])//2/fps,np.float32([3,3]),sec,fps,info)
    v5=native(*assess(data['raw'],data['scores'],data['changes'],fps))
    if key in 'AB':
        old=load(ROOT/key/(code+'.json'))
        assert old['status']==v5['status'] and len(old['spots'])==len(v5['spots'])
        for left,right in zip(v5['spots'],old['spots']):
            assert abs(left['bpm']-right['bpm'])<.01
            assert max(abs(left[c]-right[c]) for c in ['x','y'])<.05
    info,status=paths_for(**data)
    if info is None:
        fov=v5
        def search(rate):return v5
    else:
        fov=screened(v5,info['fov'])
        feat=features(info) if info['valid'].sum()>=60 else None
        def search(rate):
            if not feat:return native(Result('coverage'),0,{})
            return native(candidates(feat,info,rate),info['seconds'],dict(excluded_tracks=int((~info['valid']).sum())))
    freqs=[k[1] for k in list(trials(key))[1::3]]
    refs=[hr] if hr else freqs
    wrong=freqs[(freqs.index(hr)+1)%3] if hr else None
    tests=[('v5',None,v5),('fov',None,fov),('blind',None,search(None))]
    tests.extend(('reference',rate,search(rate)) for rate in refs)
    if wrong:tests.append(('wrong',wrong,search(wrong)))
    reports=[]
    folder=OUT/name
    folder.mkdir(exist_ok=True)
    for mode,ref,det in tests:
        result,target=evaluate(key,code,hr,a,doc,det)
        result.update(method=mode,reference=ref)
        reports.append(result)
        suffix=mode+(str(ref) if ref else '')
        save(folder/(suffix+'.json'),det)
    print(name,' | '.join(f"{r['method']} {r['state']} {r['count']}" for r in reports),flush=True)
    return reports


def run():
    cv.setNumThreads(2)
    freeze()
    rows=[]
    for key in 'ABC':
        doc=load((STUDY if key=='C' else ROOT)/key/'source.json')
        for code,hr,amp in trials(key):
            name=key+code
            result=OUT/name/'comparison.json'
            if result.exists():rr=load(result)
            else:
                rr=one(name,key,code,hr,amp,doc)
                save(result,rr)
            rows.extend(rr)
    save(OUT/'comparison.json',rows)
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','group','method','amplitude_px','frequency','ref','outcome','extra','count','status','target_x','target_y','det_x','det_y','peak','error_px','trajectory_median_px','all_peaks'])
        for r in rows:
            p=r['selected'] or {}
            w.writerow([r[k] for k in ['case','group','method','amplitude','frequency','reference','state','extra','count','status']]+
                       (r['target'] or [None,None])+[p.get(k) for k in ['x','y','bpm','error','median']]+
                       [','.join(str(c['bpm']) for c in r['candidates'])])
    for group in ['AB','C']:
        for mode in MODES:
            subset=[r for r in rows if r['key'] in group and r['method']==mode]
            print(group,mode,[sum(r['hit'] for r in subset if r['amplitude']==a) for a in AMPS],
                  'extra',sum(r['extra'] for r in subset if r['amplitude']),
                  'control',[r['count'] for r in subset if not r['amplitude']])

if __name__=='__main__':run()
