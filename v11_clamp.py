"""Separate exploratory analysis of the placement footage, no known occlusion time."""
from v11_bridge import DIR,OUT,frames,save,RATE,np,cv
from v11_series import sequence
from v6_cache import get_case
from hd_phase import HD

def run():
    cv.setNumThreads(3)
    size=(1920,1080)
    start=650
    data=get_case(HD(size),frames(DIR/'v11_extended.bin',size,start,540),RATE)
    fps=float(RATE)
    def windows():
        for j in range(0,361,30):
            yield j+90,dict(fps=fps,**{k:v[j:j+180-int(k in ('raw','changes'))]
                    for k,v in data.items() if k!='fps'})
    result=sequence(windows(),fps)
    for row in result['rows']:
        row['time']=round((int(np.ceil(start*fps))+row['frame'])/fps,3)
        print(row['time'],row['status'],[(s['bpm'],s['method']) for s in row['spots']],flush=True)
    save(OUT/'placement.json',result)
if __name__=='__main__':run()
