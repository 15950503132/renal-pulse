from v6_phase import *
from pathlib import Path
def run():
    cv.setNumThreads(3)
    for p in sorted(Path('v6_cache').glob('???.npz')):
        with np.load(p) as data: info,s=paths_for(**data)
        if not info:print(p.stem,s);continue
        f=features(info)
        ref=f['ref']
        pt=np.array([434,425] if p.stem[0]=='B' else [1120,706])/3
        nearby=np.linalg.norm(ref-pt,axis=-1)<20
        peaks=f['amp'].argmax(0)
        freq=f['freqs'][peaks]
        fit=f['fit'][peaks,np.arange(len(ref))]
        amp=f['amp'].max(0)
        index=(freq>=46)&(freq<=150)&f['ok']
        def stats(region):
            if not region.any():return '-'
            idx=(fit*region).argmax()
            return [int(region.sum()),int(freq[idx]),round(float(amp[idx]),3),round(fit[idx],2),ref[idx].astype(int).tolist()]
        print(p.stem,len(ref),'near',stats(index&nearby),'away',stats(index&~nearby),'med',round(float(np.median(amp)),3),flush=True)
if __name__=='__main__':run()
