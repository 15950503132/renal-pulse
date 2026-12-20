"""Replay new end-to-end center estimator, including tool exclusion, on 40 HD inputs."""
from v8_inputs import HERE,INPUT,OUT,save,cv,np,load,VIP
from v8_refine import center_window
def check():
    cv.setNumThreads(3)
    vip=VIP()
    records={}
    rows=load(OUT/'scores.json')
    for p in sorted((HERE/'v6_cache').glob('[ABC]??.npz'))+sorted(INPUT.glob('[DF]?.npz')):
        n=p.stem
        with np.load(p) as z:result=center_window(dict(z),cv.imread(str(INPUT/(n+'.png'))),vip)
        records[n]=result
        ref=next(r for r in rows if r['name']==n and r['method']=='aligned')
        assert len(result['centers'])==ref['count'],n
        if ref['count']:
            s=result['centers'][0]
            assert np.hypot(s['x']-ref['x'],s['y']-ref['y'])<.02 and s['paired']==ref['refined'],n
        if len(records)%10==0:print(n,flush=True)
    assert len(records)==40
    save(OUT/'replay.json',records)
if __name__=='__main__':check()
