"""Screen for delayed labels and a distinct visible-artery comparator, blind to motion output."""
from v7_collect import *
from PIL import Image
import csv
from concurrent.futures import ThreadPoolExecutor

def labels(p):
    with Image.open(p) as im:
        hist=im.histogram()
        return (hist[3],hist[42],im.width*im.height)

def scan():
    jobs=[]
    rows=[]
    for row in csv.DictReader((ATLAS/'audit.csv').open(encoding='utf-8-sig')):
        if int(row['major artery'])==0:continue
        key=row['video']
        p=ATLAS/'raw_data'/row['procedure']/(key+'.mp4')
        if not p.is_file():continue
        folder=ATLAS/'annotations'/row['split']/row['procedure']/key
        cap=cv.VideoCapture(str(p));fps=cap.get(5);cap.release()
        if fps<14:continue
        step=max(1,int(fps/15))
        rate=fps/step
        for name,ids in load(folder/'clip_index.json')['clips'].items():
            ids=sorted(ids)
            if ids[-1]-ids[0]+1!=len(ids) or len(ids)<6*rate:continue
            clip=folder/name
            samples=[]
            for i in ids[::max(1,round(rate/3))]:
                f=clip/'masks'/f'frame_{i:06d}.png'
                if f.exists():
                    jobs.append(f)
                    samples.append((i,len(jobs)-1))
            if samples:rows.append(dict(clip=str(clip.relative_to(ATLAS)),source=str(p.relative_to(ATLAS)),step=step,rate=rate,first=ids[0],last=ids[-1],samples=samples))
    print('scan',len(rows),len(jobs),flush=True)
    with ThreadPoolExecutor(6) as pool:stats=list(pool.map(labels,jobs))
    for r in rows:
        r['samples']=[[i,*stats[k]] for i,k in r['samples']]
    save(CACHE/'screen.json',rows)
    return rows

def blocks(rows):
    early=[];visible=[]
    for r in rows:
        a=np.array(r['samples'])
        ii=a[:,0]
        frac=a[:,1]/a[:,3]
        valid=a[:,2]==0
        rate=r['rate']
        for i,ix in enumerate(ii):
            rel=(ii-ix)/rate
            if rel[0]>-5.95 or not valid[i]:continue
            prev=(rel>=-6.1)&(rel<0)
            if not valid[prev].all() or prev.sum()<14:continue
            later=(rel>=0)&(rel<=1.5)
            if frac[prev].max()==0 and (frac[later]>.0004).sum()>=2:
                k=int(np.where(later & (frac>.0004))[0][0])
                early.append((float(frac[later].max()),r,int(ix),int(ii[k])))
            center=np.argmin(abs(rel+3))
            if frac[center]>.0004 and (frac[prev]>.0004).mean()>.8:
                visible.append((float(np.median(frac[prev])),r,int(ix),int(ii[center])))
    def best(items):
        keep={}
        for v in sorted(items,key=lambda a:-a[0]):
            keep.setdefault(v[1]['source'],v)
        return list(keep.values())
    return best(early),best(visible)

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    rows=load(CACHE/'screen.json') if (CACHE/'screen.json').exists() else scan()
    for name,group in zip(['early','visible'],blocks(rows)):
        print(name,len(group))
        for x,r,ts,ls in group:print(round(x,4),r['clip'],ts,ls)
