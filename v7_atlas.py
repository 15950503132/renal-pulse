"""ATLAS delayed-label and visible-label reference panels. Never infer occlusion from absent labels."""
from v7_screen import *


def tasks():
    rows=load(CACHE/'screen.json')
    for g,group in zip(['D','V'],blocks(rows)):
        for j,(area,r,idx,ref) in enumerate(group):
            f=ATLAS/r['clip']
            rate=r['rate']
            if g=='D':
                # Find first pixel of a newly annotated structure near sampled onset.
                earliest=ref
                for k in range(idx-round(rate),ref+1):
                    p=f/'masks'/f'frame_{k:06d}.png'
                    if p.exists() and labels(p)[0]>0:
                        earliest=k;break
                end=earliest
                start=end-round(rate*6)
                if start<r['first']:
                    print('short',f);continue
            else:
                start=ref-round(3*rate)
                end=start+round(rate*6)
            yield f'{g}{j+1:02d}',r,start,end,ref


def read_image(f,k):
    path=f/'images'/f'frame_{k:06d}.jpg'
    if not path.exists():return None
    a=cv.imdecode(np.fromfile(str(path),np.uint8),1)
    return cv.resize(a,(640,360),interpolation=cv.INTER_AREA)


def mask(f,k):
    with Image.open(f/'masks'/f'frame_{k:06d}.png') as im:
        a=np.asarray(im)
    return cv.resize(a,(640,360),interpolation=cv.INTER_NEAREST)


def collect(engine,name,r,start,end,ref):
    f=ATLAS/r['clip']
    p=ATLAS/r['source']
    rate=r['rate']
    folder=CACHE/name
    if (folder/'label.json').exists():return
    folder.mkdir(exist_ok=True,parents=True)
    doc=dict(name=name,src=p.name,clip=r['clip'],ref=ref,rate=rate,start_index=start,end_exclusive=end)
    if name.startswith('D'):
        try:
            stats=[labels(f/'masks'/f'frame_{k:06d}.png') for k in range(start,end)]
        except FileNotFoundError:
            doc['invalid']='缺少连续帧标注'
        else:
            if any(v[0]+v[1]>0 for v in stats):doc['invalid']='前窗含动脉或未标区域'
    cap=cv.VideoCapture(str(p))
    seek=start*r['step']
    cap.set(1,seek)
    rgb=[]
    for k in range(seek,(max(end-1,ref)+1)*r['step']):
        ok,a=cap.read()
        if not ok:break
        rgb.append(cv.resize(a,(640,360),interpolation=cv.INTER_AREA))
    cap.release()
    errors=[]
    for k in [start,start+round(rate*3),end-1,ref]:
        pair=read_image(f,k)
        at=(k-start)*r['step']
        if pair is None or at>=len(rgb):errors.append(255);continue
        errors.append(round(float(cv.absdiff(pair,rgb[at]).mean()),2))
    doc['frame_mae']=errors
    if max(errors)>7:doc['invalid']='无法可靠对齐原片与标注'
    if 'invalid' in doc:
        print(name,doc['invalid'],errors,flush=True);save(folder/'label.json',doc);return
    # Use the frame immediately BEFORE onset as the final frame. No later
    # image reaches the detector. Sample at 20 Hz from this isolated block.
    ix=np.rint(np.arange(120)*rate*r['step']/20).astype(int)
    if name.startswith('V'):ix[60]=(ref-start)*r['step']
    assert ix[-1]<(end-start)*r['step']
    data=[rgb[k] for k in ix]
    for i in (0,60,119):cv.imwrite(str(folder/f'{i}.jpg'),data[i])
    at=(ref-start)*r['step']
    gt=mask(f,ref)
    assert (gt==3).any()
    cv.imwrite(str(folder/'reference.png'),rgb[at])
    cv.imwrite(str(folder/'labels.png'),gt)
    if name.startswith('D'):
        doc['delay']=(ref-end)/rate
        np.savez(folder/'bridge.npz',g=np.stack([cv.cvtColor(a,6) for a in rgb[ix[60]:at+1]]))
    gray=[cv.cvtColor(a,6) for a in data]
    thumbs=np.stack([cv.resize(a,(320,180),interpolation=cv.INTER_AREA) for a in gray])
    changes=np.abs(np.diff(thumbs[:,30:150,53:267].astype('f'),axis=0)).mean((1,2))
    np.savez(folder/'data.npz',raw=engine.fields(gray),scores=engine.masks(data),thumbs=thumbs,changes=changes)
    save(folder/'meta.json',dict(name=name,start=start/rate,n=120,title=p.stem,video=p.name,pmc=None))
    save(folder/'label.json',doc)
    print(name,'OK',errors,flush=True)


if __name__=='__main__':
    cv.setNumThreads(3)
    engine=Hybrid()
    for args in tasks():collect(engine,*args)
