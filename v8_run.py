"""Replay fixed input motion arrays. Score only after all blind outputs have been written."""
from v8_inputs import HERE,CACHE,OLD,OUT,INPUT,load,save,np,cv,hashlib
from v8_source import analyze,rank
import time

def datasets():
    for path in sorted((HERE/'v6_cache').glob('[ABC]??.npz')):
        with np.load(path) as z:
            yield path.stem,dict(z),[640,360]
    for path in sorted(OLD.glob('*/blind.json')):
        d=load(path)
        name=d['name']
        fps=d.get('analysis_fps',20)
        with np.load(CACHE/name/'data.npz') as z:arr=dict(z)
        for w in d['windows']:
            k=w['center']
            a={s:v[k-3*fps:k+3*fps-int(s in ('raw','changes'))] for s,v in arr.items()}
            yield name+'_'+str(k),dict(a,fps=fps),d.get('analysis_size',[640,360])

def run():
    cv.setNumThreads(3)
    code=hashlib.sha256((HERE/'v8_source.py').read_bytes()).hexdigest()
    manifest=load(OUT/'inputs.json')
    records={}
    for name,a,grid in datasets():
        prior=np.load(INPUT/(name+'.npy'))
        result=analyze(a)
        m=rank(result['spots'],grid=grid)
        v=rank(result['spots'],prior,grid)
        records[name]=dict(grid=grid,status=result['status'],seeds=result['seeds'],motion=m,fused=v)
        if len(records)%20==0:print(len(records),name,flush=True)
    assert set(records)==set(manifest['frames'])
    save(OUT/'blind.json',dict(algorithm_sha=code,model_sha=manifest['model'],results=records))
    print('done',len(records))
if __name__=='__main__':run()
