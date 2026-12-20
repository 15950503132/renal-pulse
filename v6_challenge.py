"""Separate source and frequencies not used for selecting V6 thresholds."""
import semi_run as s
from v6_cache import OUT,CACHE,cache
from semi_run import HERE,load,save,cv,HD,SIZE,Fraction,sequence,np,hashlib
CLIP=('aTSG2tm6baY',155,(730,650),'食管切除')
STUDY=OUT/'challenge'
FREQ=(72,90,120)

def trials(key):
    for code,hr,a in s.cases():
        yield code,FREQ[(int(code)-1)//3] if key=='C' and a else hr,a

def source_c():
    p=next((s.ATLAS/'raw_data').rglob(CLIP[0]+'.mp4'))
    doc=load(STUDY/'C/source.json')
    return list(s.frames(p,SIZE,doc['source_start'],doc['n']))

def freeze():
    lock=STUDY/'frozen.json'
    record=dict(source=list(CLIP[:2]),anchor=list(CLIP[2]),frequencies=list(FREQ),amp=list(s.AMPS),
                radius_px=60,tolerance=6,sha256=hashlib.sha256((HERE/'v6_frozen.py').read_bytes()).hexdigest())
    if lock.exists():assert load(lock)==record
    else:save(lock,record)

def run():
    cv.setNumThreads(3)
    CACHE.mkdir(exist_ok=True)
    if not (STUDY/'C/source.json').exists():
        s.SOURCES['C']=CLIP
        old=s.ROOT
        s.ROOT=STUDY
        try:s.prepare('C')
        finally:s.ROOT=old
    freeze()
    doc=load(STUDY/'C/source.json')
    images=source_c()
    m=np.load(STUDY/'C/tool.npz')['mask']
    engine=HD(SIZE)
    for code,hr,a in trials('C'):
        cache('C'+code,engine,sequence(images,doc,m,hr,a),Fraction(doc['rate']))
if __name__=='__main__':run()
