"""Batch repeat of archived windows or a new local clip, with VIP-guided motion."""
import argparse
import json
import numpy as np
from pathlib import Path
from PIL import Image
import cv2 as cv
from detector import FPS, STEP, WINDOW, STATUS, Result
from pipeline import validate,describe
from deform import analyze_window
from vip_frames import ATLAS,CACHE,HERE,VIP,video,cohort,prepare
from atlas_tracker import sequential
from detector import detect

OUT=HERE/'fusion_results'


def labels(root,src,name,info):
    if not info or name in ('robot','hand'):
        return None
    folder=next((root/'annotations').glob('*/'+src.parent.name+'/'+src.stem+'/clip_%04d'%int(name.split('_')[-1])))
    fps=info['config']['source_fps']
    return folder,fps/max(1,int(fps/15))


def compare_label(frame,prob,meta,t):
    if not meta:
        return None
    folder,rate=meta
    estimate=int((t+.5/FPS)*rate)
    # Search by image agreement alone, never by mask agreement.
    best=1e6
    for ix in range(estimate-2,estimate+3):
        path=folder/'images'/f'frame_{ix:06d}.jpg'
        if path.exists():
            paired=cv.imdecode(np.fromfile(str(path),np.uint8),1)
            paired=cv.resize(paired,(640,frame.shape[0]),interpolation=cv.INTER_AREA)
            error=float(cv.absdiff(paired,frame).mean())
            if error<best:
                best=error
                matched=ix
    if best>7:
        return None
    path=folder/'masks'/f'frame_{matched:06d}.png'
    if not path.exists():
        return None
    with Image.open(path) as mask:
        y=cv.resize(np.asarray(mask),prob.shape[::-1],interpolation=cv.INTER_NEAREST)
    if (y==42).all():
        return None
    gt=y==2
    pred=(prob>=128)&(y!=42)
    return dict(index=matched,mae=round(best,3),tp=int((gt&pred).sum()),
                pred=int(pred.sum()),gt=int(gt.sum()),artery=int(((y==3)&pred).sum()))


def process(dest,name,src,start,duration,cache,info=None,root=ATLAS,hr=None,roi=(0,0,1,1)):
    dest.mkdir(parents=True,exist_ok=False)
    meta=labels(root,src,name,info)
    with np.load(cache) as data:
        prob=data['prob']
        config=json.loads(str(data['meta']))
    if (config['name'],config['size'],config['mtime'],config['duration'],config['start'])!=(
            src.name,src.stat().st_size,src.stat().st_mtime_ns,duration,start):
        raise ValueError('Wrong cached frames')
    if info and round(info['config']['duration']*FPS)!=len(prob):
        raise ValueError('Different clip duration from prior run')
    config.update(hr=hr,roi=roi,n_frames=len(prob),clip=name,source=str(src.resolve()),version='2.0')
    windows=[]
    gray=[]
    color=[]
    for i,frame in enumerate(video(src,start,duration)):
        gray.append(cv.cvtColor(frame,cv.COLOR_BGR2GRAY))
        color.append(frame)
        if len(gray)<WINDOW:
            continue
        lo=i+1-WINDOW
        center=lo+WINDOW//2
        t=center/FPS
        result,detail=analyze_window(gray,prob[lo:i+1],hr,roi)
        row=describe(t,result)
        row.update(detail)
        row['source_s']=start+t
        row['vein_area']=float((prob[center]>=128).mean())
        row['mask']=compare_label(color[WINDOW//2],prob[center],meta,start+t)
        if info:
            prev=info['windows'][len(windows)]
            assert prev['t']==t
            row['previous']=prev['status']
            if src.suffix.lower() in ('.wmv','.asf'):
                row['archived_before_seek_fix']=prev['status']
                row['previous']=detect(gray,tracker=sequential).status
        for spot,det in zip(result.spots,row['spots']):
            det['xy']=np.round(spot.xy,2).tolist()
        windows.append(row)
        del gray[:STEP],color[:STEP]
    if not windows or i+1!=len(prob) or (info and len(windows)!=len(info['windows'])):
        raise ValueError('Window alignment error or clip shorter than 6 s')
    (dest/'metrics.json').write_text(json.dumps(dict(config=config,windows=windows),
                                               ensure_ascii=False,indent=2),encoding='utf-8')
    print(name,[(r['t'],r['seconds'],r['status']) for r in windows],flush=True)


def single(src,out,start,duration,hr,roi=(0,0,1,1),progress=print):
    from fusion_report import build
    validate(start,duration,hr,roi)
    cv.setNumThreads(4)
    out.mkdir(parents=True,exist_ok=False)
    cache=out/'clip.npz'
    progress('VIP20K 静脉分割')
    prepare(VIP(),src,start,duration,cache)
    progress('非刚性运动补偿与频谱分析')
    process(out/'clip','clip',src,start,duration,cache,hr=hr,roi=roi)
    progress('生成复核视频及报告')
    build(out,out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--atlas',type=Path,default=ATLAS)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--video',type=Path)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--duration',type=float,default=16)
    p.add_argument('--hr',type=float)
    args=p.parse_args()
    cv.setNumThreads(4)
    if args.video:
        validate(args.start,args.duration,args.hr,(0,0,1,1))
        if args.out==OUT:
            p.error('For --video, specify a new --out directory')
        single(args.video,args.out,args.start,args.duration,args.hr)
    else:
        for name,src,start,duration,info in cohort(args.atlas):
            dest=args.out/name
            if not (dest/'metrics.json').exists():
                process(dest,name,src,start,duration,CACHE/(name+'.npz'),info,args.atlas)
