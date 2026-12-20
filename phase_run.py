"""Run independent phase detection, optionally alongside archived optical-flow results."""
import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from detector import WINDOW, STEP, FPS, Result
from pipeline import validate, describe, encode, overlay
from vip_frames import HERE, video
from wave_phase import PhaseBank, prepare_fields, analyze_phase

OUT=HERE/'phase_review'
PAD=(WINDOW-STEP)//2


def run_clip(bank,src,dest,start,duration,hr=None,roi=(0,0,1,1),baseline=None,synthetic=False,progress=print):
    validate(start,duration,hr,roi)
    dest.mkdir(parents=True,exist_ok=False)
    frames=video(src,start,duration)
    block=[]
    gray=[]
    fields=None
    rows=[]
    count=0
    edge=Result('edge')
    for f in frames:
        block.append(f)
        if len(block)==WINDOW:
            break
    if len(block)<WINDOW:
        raise ValueError('片段不足 6 秒，请检查起点和时长')
    h,w=block[0].shape[:2]
    with encode(dest/'phase.mp4',(w,h+44)) as send:
        for frame in block[:PAD]:
            send(overlay(frame,edge,0,synthetic))
        while len(block)==WINDOW:
            gray.extend(cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in block[len(gray):])
            if fields is None:
                fields=prepare_fields(bank,gray)
            else:
                fields=np.concatenate([fields[STEP:],prepare_fields(bank,gray[-STEP-1:])])
            t=(count+WINDOW//2)/FPS
            diag={}
            result,secs=analyze_phase(gray,fields,hr,roi,diag)
            r=describe(t,result)
            r.update(seconds=secs,source_s=round(start+t,5),phase_quality=diag)
            for item,spot in zip(r['spots'],result.spots):
                item['xy']=spot.xy.round(3).tolist()
            if baseline:
                prev=baseline['windows'][len(rows)]
                if prev['t']!=t or abs(start+t-prev['source_s'])>.001:
                    raise ValueError('Timestamp mismatch')
                r['flow']={k:prev[k] for k in ('status','seconds','tracks','spots')}
            rows.append(r)
            for k in range(PAD,PAD+STEP):
                tagged=overlay(block[k],result,k-(WINDOW-secs*FPS)//2,synthetic)
                cv.putText(tagged,'PHASE  '+(f'{secs}s' if secs else '--'),(286,h+29),0,.46,(200,236,225),1,cv.LINE_AA)
                send(tagged)
            count+=STEP
            del block[:STEP],gray[:STEP]
            for f in frames:
                block.append(f)
                if len(block)==WINDOW:
                    break
            if len(rows)%10==0:
                progress(f'{dest.name}   {t:.1f} s')
        for frame in block[PAD:]:
            send(overlay(frame,edge,0,synthetic))
    n=count+len(block)
    if baseline and (baseline['config']['n_frames']!=n or len(rows)!=len(baseline['windows'])):
        raise ValueError('Frame count mismatch')
    info=dict(clip=dest.name,source=src.name,start=start,frames=n,hr=hr,roi=roi,fps=FPS,
              synthetic=synthetic,device=bank.device,windows=rows)
    (dest/'phase.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    progress(f'{dest.name}   {n} 帧   '+str([(r["seconds"],r["status"]) for r in rows if r['seconds']]))
    return info


def batch(out):
    bank=PhaseBank()
    files=list((HERE/'fusion_results').glob('*/metrics.json'))
    if len(files)!=22:
        raise ValueError('Expected all 22 archived clips')
    for path in sorted(files,key=lambda p:(p.parent.name not in ['hand','robot'],p.parent.name)):
        old=json.loads(path.read_text(encoding='utf-8'))
        c=old['config']
        src=Path(c['source'])
        if (src.stat().st_size,src.stat().st_mtime_ns)!=(c['size'],c['mtime']) or c['fps']!=FPS:
            raise ValueError('Original clip changed: '+str(src))
        run_clip(bank,src,out/c['clip'],c['start'],c['duration'],c['hr'],
                 c.get('roi',[0,0,1,1]),baseline=old)


def single(src,out,start,duration,hr,roi=(0,0,1,1),progress=print):
    from phase_report import report
    cv.setNumThreads(4)
    out.mkdir(parents=True,exist_ok=False)
    run_clip(PhaseBank(),src,out/'clip',start,duration,hr,roi,
             synthetic=src.resolve()==(HERE/'synthetic/phantom.mp4').resolve(),progress=progress)
    report(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--batch',action='store_true')
    mode.add_argument('--video',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--duration',type=float,default=16)
    p.add_argument('--hr',type=float)
    args=p.parse_args()
    cv.setNumThreads(4)
    if args.batch:
        batch(args.out or OUT)
    elif not args.out:
        p.error('--out is required for single video')
    else:
        single(args.video,args.out,args.start,args.duration,args.hr)
