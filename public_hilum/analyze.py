"""Offline native-frame comparison. Run with a local source matching the article MP4."""
from pathlib import Path
import sys,json,hashlib,csv
from fractions import Fraction
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from v6_cache import get_case
from hd_phase import HD
from hd_video import frames
from v6_phase import paths_for,features
import v9_phase as v9,v10_phase as v10
from v7_motion import matches
import numpy as np,cv2 as cv
SIZE=(1920,1080)
RATE=Fraction(30000,1001)
SRC=DIR/'index.bin'
def run(start,sec):
    cv.setNumThreads(3)
    count=round(sec*float(RATE))
    stem=str(start)
    cache=DIR/(stem+'.npz')
    base=int(np.ceil(start*float(RATE)-.00001))
    if not cache.exists():
        engine=HD(SIZE)
        def feed():
            for i,im in enumerate(frames(SRC,SIZE,start,count)):
                if i%150==0:print('HD',start,i,count,flush=True)
                yield im
        a=get_case(engine,feed(),RATE)
        np.savez(cache,**a)
    else:
        with np.load(cache) as z:a=dict(z)
    assert len(a['scores'])==count
    times=sorted(float(q['pts_time']) for q in json.loads((DIR/'packets.json').read_text())['packets'] if q['stream_index']==1)
    assert np.max(abs(np.array(times[base:base+count])-(base+np.arange(count))/float(RATE)))<.0001
    result=[]
    for j in range(0,count-179,30):
        seg={k:v[j:j+180-int(k in ('raw','changes'))] for k,v in a.items() if k!='fps'}
        info,status=paths_for(**seg,fps=float(RATE))
        t=(base+j+90)/float(RATE)
        row=dict(time=round(t,3),frame=j+90,quality=status,tracks=0,v9=[],v10=[])
        if info:
            row['tracks']=int(info['valid'].sum())
            row['seconds']=info['seconds']
            if row['tracks']<60:row['quality']='coverage'
            else:
                row['v9']=v9.detect(features(info),info)
                row['v10']=v10.detect(v10.spectrum(info),info)
                for key in ('v9','v10'):
                    for s in row[key]:
                        s['native_xy']=[round(3*s[k]+1,2) for k in ('x','y')]
                        s['repeat']=[]
                        if result:
                            for prev in result[-1][key]:
                                dist=matches(prev,s,30)
                                if dist is not None:
                                    s['repeat'].append(result[-1]['time'])
                                    prev['repeat'].append(row['time'])
        result.append(row)
        print(row['time'],row['quality'],row['tracks'],[(k,s['bpm'],s['native_xy']) for k in ['v9','v10'] for s in row[k]],flush=True)
    d=dict(start=start,base=base,count=count,rate=str(RATE),min_diff=float(a['changes'].min()),
           duplicates=int((a['changes']<.12).sum()),windows=result,hashes={p:hashlib.sha256((DIR.parent/p).read_bytes()).hexdigest()
           for p in ['v9_phase.py','v10_phase.py','v6_phase.py','hd_phase.py','hybrid.py','instrument_model/best.pt']})
    (DIR/(stem+'.json')).write_text(json.dumps(d,indent=1))
if __name__=='__main__':run(*map(int,sys.argv[1:]))
