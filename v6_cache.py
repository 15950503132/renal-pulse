"""Reproduce V5 on unchanged inputs, save native-frame wavelet vectors for paired analysis."""
from semi_run import *
from hybrid import refine,follow
from hd_video import frames
import sys
OUT=HERE/'v6_results'
CACHE=HERE/'v6_cache'
def get_case(engine,video,rate):
    last=prev=None
    raw=[];scores=[];changes=[];thumbs=[]
    while True:
        batch=list(itertools.islice(video,8))
        if not batch:break
        gray=[cv.cvtColor(f,6) for f in batch]
        for g in gray:
            thumb=cv.resize(g,(640,360),interpolation=cv.INTER_AREA)
            if prev is not None:
                changes.append(cv.absdiff(prev,thumb)[60:300,106:534].mean())
            prev=thumb
            thumbs.append(cv.resize(thumb,(320,180),interpolation=cv.INTER_AREA))
        raw.extend(engine.fields(([last] if last is not None else [])+gray))
        scores.extend(engine.engine.masks(batch))
        last=gray[-1]
    return dict(raw=np.stack(raw),scores=np.stack(scores),changes=np.array(changes),thumbs=np.stack(thumbs),fps=float(rate))

def cache(name,eng,video,rate):
    path=CACHE/(name+'.npz')
    if path.exists():return
    t=time.time()
    data=get_case(eng,video,rate)
    temp=CACHE/(name+'_tmp.npz')
    np.savez(temp,**data)
    temp.replace(path)
    print(name,'done',round(time.time()-t,1),flush=True)

def run():
    cv.setNumThreads(3)
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    engine=HD(SIZE)
    for key in 'BA':
        folder=ROOT/key
        doc=load(folder/'source.json')
        images=read_source(key)
        mask=np.load(folder/'tool.npz')['mask']
        for code in ['00','05','04','06','01','02','03','07','08','09']:
            _,freq,amp=next(x for x in cases() if x[0]==code)
            cache(key+code,engine,sequence(images,doc,mask,freq,amp),Fraction(doc['rate']))
        del images
if __name__=='__main__':run()
