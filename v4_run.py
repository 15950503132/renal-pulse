"""Stream V4 and the no-instrument ablation on identical windows."""
import argparse, json,hashlib
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import cv2 as cv
from detector import STATUS,WINDOW,FPS,STEP,Result
from pipeline import validate,overlay,describe,encode
from vip_frames import HERE,ATLAS,video
from public_run import CLIPS,ROOT
from hybrid import Hybrid,refine,analyze
from instrument import BASE

OUT=HERE/'v4_results'
STATUS['instrument']='器械重叠，暂不判读'
PAD=(WINDOW-STEP)//2


def sources():
    for p in sorted((HERE/'fusion_results').glob('*/metrics.json')):
        c=json.loads(p.read_text(encoding='utf8'))['config']
        name=c['clip']
        src=Path(c['source'])
        if (src.stat().st_size,src.stat().st_mtime_ns)!=(c['size'],c['mtime']):
            raise ValueError('Source changed: '+name)
        old=HERE/'phase_review'/name/'phase.json'
        kind='肾手术教学' if name in ('hand','robot') else 'ATLAS'
        yield name,src,c['start'],c['duration'],kind,old,p
    for name,pmc,t,d,label in CLIPS:
        src=ROOT/'sources'/(pmc+'.mp4')
        if hashlib.md5(src.read_bytes()).hexdigest()!=json.loads((ROOT/'protocol.json').read_text())['md5'][pmc]:
            raise ValueError('Source changed: '+name)
        yield name,src,t,d,'公开肾切除',ROOT/name/'phase.json',ROOT/name/'flow/metrics.json'


@lru_cache(None)
def footer(sec,status):
    panel=Image.new('RGB',(640,62),'#102730')
    draw=ImageDraw.Draw(panel)
    try:
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    except OSError:
        draw.text((8,10),f"V4 {sec}s | {status} | pink: excluded | yellow: motion | research only")
        return np.array(panel)[:,:,::-1]
    draw.text((12,4),{0:'未判读',4:'4 秒探索',6:'6 秒分析'}[sec]+'   /   '+STATUS[status],font=font,fill='white')
    draw.text((12,32),'粉色  预测器械排除区',fill='#ffa3ce',font=font)
    draw.text((199,32),'黄圈  局部周期运动',fill='#ffd153',font=font)
    draw.text((428,32),'离线研究  ·  不用于手术决策',fill='white',font=font)
    return np.asarray(panel)[:,:,::-1]


def marked(frame,mask,r,sec,k,stamp):
    h,w=frame.shape[:2]
    binary=cv.resize(mask.astype('uint8'),(w,h),interpolation=cv.INTER_NEAREST)
    region=binary>0
    picture=frame.copy()
    picture[region]=picture[region]*.84+np.array([164,53,240])*.16
    cv.drawContours(picture,cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],
                    -1,(190,107,255),1,cv.LINE_AA)
    if r.spots:
        picture=overlay(picture,r,k,False)[:h]
    out=np.vstack([picture,footer(sec,r.status)])
    cv.putText(out,f'V4   {stamp:.2f} s',(464,h+21),0,.49,(230,240,240),1,cv.LINE_AA)
    return out


def label_stats(frame,mask):
    with Image.open(frame) as f:
        label=cv.resize(np.asarray(f),(256,144),interpolation=cv.INTER_NEAREST)
    gt=label==1
    pred=(mask>=128)&(label!=42)
    return [int((gt&pred).sum()),int(gt.sum()),int(pred.sum())]


def bundle(r,sec):
    return dict(status=r.status,seconds=sec,tracks=r.tracks,spots=len(r.spots))


def run(engine,out,name,src,start,duration,kind='本地片段',old=None,metrics=None,hr=None,roi=(0,0,1,1),progress=print):
    validate(start,duration,hr,roi)
    folder=out/name
    folder.mkdir(parents=True,exist_ok=False)
    history=json.loads(old.read_text(encoding='utf8')) if old else None
    archive=json.loads(metrics.read_text(encoding='utf8')) if metrics else None
    ann=None
    if kind=='ATLAS':
        ann=next((ATLAS/'annotations').glob('*/'+src.parent.name+'/'+src.stem+'/clip_%04d'%int(name.split('_')[-1])))
    seq=video(src,start,duration)
    block=[]
    gray=[]
    raw=scores=None
    rows=[]
    count=0
    edge=Result('edge')
    for f in seq:
        block.append(f)
        if len(block)==WINDOW:break
    if len(block)<WINDOW:
        raise ValueError('视频不足六秒，请检查起点及长度')
    h,w=block[0].shape[:2]
    with encode(folder/'review.mp4',(w,h+62)) as send:
        while len(block)==WINDOW:
            before=len(gray)
            gray.extend(cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in block[before:])
            new=engine.fields(gray[max(0,before-1):])
            extra=engine.masks(block[before:])
            raw=new if raw is None else np.concatenate((raw[STEP:],new))
            scores=extra if scores is None else np.concatenate((scores[STEP:],extra))
            fields,mask=refine(raw,scores)
            r,sec,diag=analyze(gray,fields,mask,hr,roi)
            t=(count+WINDOW//2)/FPS
            row=describe(t,r)
            row.update(seconds=sec,source_s=round(t+start,5),detail=diag)
            for s,spot in zip(row['spots'],r.spots):
                s['xy']=spot.xy.round(3).tolist()
            a,asec,_=analyze(gray,*refine(raw,None),hr,roi)
            row['unmasked']=bundle(a,asec)
            if history:
                prior=history['windows'][len(rows)]
                assert prior['t']==t and abs(prior['source_s']-start-t)<.001
                for key,v in [('v3',prior),('v2',prior['flow'])]:
                    row[key]=dict(status=v['status'],seconds=v['seconds'],tracks=v['tracks'],spots=len(v['spots']))
                match=archive['windows'][len(rows)]['mask']
                if ann and match:
                    path=ann/'masks'/('frame_%06d.png'%match['index'])
                    row['mask_counts']=label_stats(path,scores[60])
                    if name=='Vbcmx6eCqko_clip_0004' and t==3:
                        row['audit']=[bool(mask[60,int(y//8),int(x//8)]) for x,y in [(371,290),(437,177),(503,164)]]
            rows.append(row)
            for k in range(0 if count==0 else PAD,PAD+STEP):
                src_time=start+(count+k)/FPS
                if k<PAD:
                    send(marked(block[k],mask[k],edge,0,0,src_time))
                else:
                    image=marked(block[k],mask[k],r,sec,k-(WINDOW-sec*FPS)//2,src_time)
                    send(image)
                    if k==WINDOW//2 and (t==3 or r.spots):
                        cv.imencode('.jpg',image)[1].tofile(str(folder/'sample.jpg'))
            count+=STEP
            del block[:STEP],gray[:STEP]
            for f in seq:
                block.append(f)
                if len(block)==WINDOW:break
            if len(rows)%10==0:progress(f'{name}  {start+t:.1f} s')
        if len(block)>WINDOW-STEP:
            scores=np.concatenate([scores[STEP:],engine.masks(block[WINDOW-STEP:])])
        else:scores=scores[STEP:]
        from hybrid import mask_grid
        tail=mask_grid(scores,(w//8,h//8))
        for k in range(PAD,len(block)):
            send(marked(block[k],tail[k],edge,0,0,start+(count+k)/FPS))
    n=count+len(block)
    if history:assert history['frames']==n and len(history['windows'])==len(rows)
    result=dict(name=name,source=src.name,group=kind,start=start,frames=n,roi=roi,hr=hr,windows=rows,
                model=hashlib.sha256((BASE/'best.pt').read_bytes()).hexdigest())
    (folder/'v4.json').write_text(json.dumps(result,indent=1,ensure_ascii=False),encoding='utf8')
    progress(f"{name} {n} frames {sum(x['status'] in ('quiet','candidate') for x in rows)} measured, {sum(len(x['spots']) for x in rows)} spots")
    return result


def single(src,out,start,duration,hr,roi=(0,0,1,1),progress=print):
    from v4_report import build
    cv.setNumThreads(3)
    out.mkdir(parents=True,exist_ok=False)
    run(Hybrid(),out,'clip',src,start,duration,hr=hr,roi=roi,progress=progress)
    build(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    opt=p.add_mutually_exclusive_group(required=True)
    opt.add_argument('--batch',action='store_true')
    opt.add_argument('--video',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--duration',type=float,default=16)
    p.add_argument('--hr',type=float)
    args=p.parse_args()
    cv.setNumThreads(3)
    if args.video:
        if not args.out:p.error('Specify a new --out folder')
        single(args.video,args.out,args.start,args.duration,args.hr)
    else:
        engine=Hybrid()
        for job in sorted(sources(),key=lambda x:(x[4]=='ATLAS',x[0]!='Vbcmx6eCqko_clip_0004',x[0])):
            root=args.out or OUT
            if not (root/job[0]/'v4.json').exists():
                run(engine,root,*job,progress=lambda msg:print(msg,flush=True))
