"""V5 native video analysis. Process one sliding window plus a small frame batch."""
import argparse
import hashlib
import json
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from pipeline import validate,describe
from detector import Result,STATUS
from hybrid import mask_grid
from instrument import BASE
from hd_phase import HD,assess
from hd_video import probe,frames,encode
from hd_export import Geometry

HERE=Path(__file__).resolve().parent
ROOT=HERE/'hd_review'
LABELS=dict(STATUS,instrument='器械重叠，暂不判读')


@lru_cache(48)
def badge(w,status,sec):
    k=w/1920
    im=Image.new('RGB',(round(980*k),round(50*k)),(12,35,45))
    draw=ImageDraw.Draw(im)
    try:
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',round(24*k))
        draw.text((round(18*k),round(6*k)),f'V5 HD    {str(sec)+" 秒" if sec else "未判读"}  ·  {LABELS[status]}',font=font,fill='white')
        draw.text((round(466*k),round(6*k)),'粉色  器械排除',font=font,fill='#ff9fc9')
        draw.text((round(655*k),round(6*k)),'黄圈  周期运动',font=font,fill='#ffd465')
        draw.text((round(840*k),round(6*k)),'仅供研究',font=font,fill='white')
    except OSError:
        draw.text((8,8),f'V5 HD / {status} / {sec}s / pink: tool exclusion / yellow: motion / research only',fill='white')
    return np.asarray(im)[:,:,::-1]


def marked(frame,mask,r,sec,index,scale,stamp,roi,geometry,score,number,row):
    h,w=frame.shape[:2]
    out=frame.copy()
    geometry.draw(out,score,mask,number,stamp,row)
    if tuple(roi)!=(0,0,1,1):
        x,y,rw,rh=roi
        cv.rectangle(out,(round(x*w),round(y*h)),(round((x+rw)*w),round((y+rh)*h)),(236,202,65),2)
    for s in r.spots:
        center=tuple(np.rint((s.xy[index]+.5)*scale-.5).astype(int))
        radius=round(s.radius*scale[0])
        cv.circle(out,center,radius,(15,30,32),8,cv.LINE_AA)
        cv.circle(out,center,radius,(22,210,255),5,cv.LINE_AA)
        cv.putText(out,f'{s.bpm:.0f} / min',(min(w-180,center[0]+radius),max(48,center[1])),0,.85,(22,210,255),2,cv.LINE_AA)
    banner=badge(w,r.status,sec)
    out[h-banner.shape[0]:,:banner.shape[1]]=banner
    cv.putText(out,f'{w}x{h}    {stamp:.3f} s',(w-round(w*.235),h-round(w*.009)),0,w/2400,(240,240,240),2,cv.LINE_AA)
    return out


def as_native(r,t,scale,sec,fps,info):
    row=describe(t,r)
    row.update(seconds=sec,detail=info)
    for d,s in zip(row['spots'],r.spots):
        points=(s.xy+.5)*scale-.5
        center=points[len(points)//2]
        d.update(x=round(float(center[0]),2),y=round(float(center[1]),2),
                 radius=round(s.radius*scale[0]),xy=points.round(3).tolist())
        d['amplitude_640px']=d.pop('amplitude')
        d['trace_640px_20hz']=d.pop('trace')
    if 'floor_px' in info:info['floor_640px']=info.pop('floor_px')
    for reject in info.get('rejected',[]):
        reject['xy']=((np.array(reject['xy'])+.5)*scale-.5).round(2).tolist()
        reject['radius']=round(reject['radius']*scale[0])
    return row


def process(src,out,start,duration,hr=None,roi=(0,0,1,1),progress=print,name='clip',kind='本地片段'):
    src,out=Path(src),Path(out)
    validate(start,duration,hr,roi)
    if not src.is_file():raise FileNotFoundError(src)
    size,rate,begin,total=probe(src,start,duration)
    fps=float(rate)
    w,h=size
    out.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(3)
    progress(f'{name}  {w}×{h}  {fps:.3f} fps  ·  正在加载模型')
    engine=HD(size,roi)
    span=2*round(3*fps)
    rows=[]
    raw,scores,changes=[],[],[]
    last=None
    prev=None
    n=emitted=0
    edge=Result('edge')
    # Decode twice in parallel so hundreds of HD RGB frames never need to
    # be stored. The second decoder provides unscaled pixels for the overlay.
    with closing(frames(src,size,begin,total)) as reader,closing(frames(src,size,begin,total)) as display,encode(out/'review.mp4',size,rate,total) as send,Geometry(out,size) as geometry:
        def extend(end):
            nonlocal n,last,prev
            while n<end:
                batch=[next(reader) for _ in range(min(8,end-n))]
                gray=[cv.cvtColor(im,cv.COLOR_BGR2GRAY) for im in batch]
                for im in gray:
                    thumb=cv.resize(im,engine.canonical[::-1],interpolation=cv.INTER_AREA)
                    hh=thumb.shape[0]
                    if prev is not None:
                        changes.append(cv.absdiff(prev,thumb)[hh//6:5*hh//6,106:534].mean())
                    prev=thumb
                raw.extend(engine.fields(([last] if last is not None else [])+gray))
                last=gray[-1]
                scores.extend(engine.engine.masks(batch))
                n+=len(batch)
                if n%32<8 or n==end:progress(f'{name}   原始帧 {n} / {total}   ·   {w}×{h}')
        first=0
        k=0
        while first+span<=total:
            extend(first+span)
            assert len(raw)==span-1 and len(scores)==span
            center=first+span//2
            r,sec,info=assess(np.stack(raw),np.stack(scores),changes,fps,hr,roi,
                              engine.bounds if engine.local else None)
            row=as_native(r,center/fps,engine.scale,sec,fps,info)
            row.update(frame=center,source_s=round(begin+center/fps,6))
            masks=mask_grid(np.stack(scores),engine.shape[::-1])
            next_first=round((k+1)*2*fps)
            left=round(k*2*fps+span//2-fps)
            right=round((k+1)*2*fps+span//2-fps)
            row['display_frames']=[left,right]
            rows.append(row)
            while emitted<right:
                f=next(display)
                active=emitted>=left
                idx=emitted-center+round((sec/2)*fps)
                image=marked(f,masks[emitted-first],r if active else edge,sec if active else 0,
                             idx,engine.scale,begin+emitted/fps,roi,geometry,scores[emitted-first],
                             emitted,row if active else None)
                if emitted==center:
                    for label,picture in [('raw',f),('marked',image)]:
                        cv.imencode('.jpg',picture,[cv.IMWRITE_JPEG_QUALITY,96])[1].tofile(str(out/f'{label}_{center}.jpg'))
                    cv.imencode('.png',image,[cv.IMWRITE_PNG_COMPRESSION,2])[1].tofile(str(out/f'overlay_{center}.png'))
                send(image)
                emitted+=1
            if next_first+span>total:break
            advance=next_first-first
            del raw[:advance],scores[:advance],changes[:advance]
            first=next_first
            k+=1
        # Tail is displayed but not analysed without a complete window.
        while n<total:
            batch=[next(reader) for _ in range(min(8,total-n))]
            scores.extend(engine.engine.masks(batch))
            n+=len(batch)
        masks=mask_grid(np.stack(scores),engine.shape[::-1])
        while emitted<total:
            send(marked(next(display),masks[emitted-first],edge,0,0,engine.scale,begin+emitted/fps,roi,
                        geometry,scores[emitted-first],emitted,None))
            emitted+=1
        if next(reader,None) is not None or next(display,None) is not None:raise RuntimeError('解码帧数不符')
    actual=probe(out/'review.mp4')
    if actual[:2]!=(size,rate) or actual[3]!=total:raise RuntimeError('高清回放尺寸、帧率或帧数不符')
    doc=dict(name=name,source=src.name,group=kind,size=size,rate=str(rate),frames=total,requested_start=start,
             start=begin,roi=roi,hr=hr,windows=rows,device=engine.native.device,phase_waves=engine.native.waves,
             grid=engine.shape,phase_stride=engine.native.stride,model=hashlib.sha256((BASE/'best.pt').read_bytes()).hexdigest(),
             phase_rect_xyxy=engine.rect,local_phase=engine.local,dis_size=engine.canonical[::-1],
             pairs=engine.pairs_seen,warped_pairs=engine.compensated,geometry=True)
    doc['dis_size']=[i//2 for i in doc['dis_size']]
    (out/'hd.json').write_text(json.dumps(doc,indent=1,ensure_ascii=False),encoding='utf8')
    progress(f'{name}  已核对 {total} 帧  ·  {len(rows)} 窗  ·  {sum(len(r["spots"]) for r in rows)} 处周期运动')
    return doc


def single(src,out,start,duration,hr,roi=(0,0,1,1),progress=print):
    from hd_report import build
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    process(src,out/'clip',start,duration,hr,roi,progress)
    build(out)


def batch(out=ROOT):
    for f in sorted((HERE/'fusion_results').glob('*/metrics.json')):
        name=f.parent.name
        if not name.startswith(('aTSG2tm6baY_','pfMlLui0jhA_')):continue
        c=json.loads(f.read_text(encoding='utf8'))['config']
        if (out/name/'hd.json').exists():continue
        src=Path(c['source'])
        if (src.stat().st_size,src.stat().st_mtime_ns)!=(c['size'],c['mtime']):
            raise ValueError('原片已变更')
        process(src,out/name,c['start'],c['duration'],name=name,kind='ATLAS')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--batch',action='store_true')
    source.add_argument('--video',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--duration',type=float,default=16)
    p.add_argument('--hr',type=float)
    p.add_argument('--roi',type=float,nargs=4,default=(0,0,1,1))
    args=p.parse_args()
    if args.video:
        if not args.out:p.error('请提供新的 --out 目录')
        single(args.video,args.out,args.start,args.duration,args.hr,args.roi)
    else:
        batch(args.out or ROOT)
        from hd_report import build
        build(args.out or ROOT)
