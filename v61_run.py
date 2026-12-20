"""Local V6.1 research mode. No rate supplied means blind analysis."""
from pathlib import Path
from contextlib import closing
import argparse,json,html
import cv2 as cv
import numpy as np
from pipeline import validate
from hd_export import Geometry
from hd_phase import HD
from hd_run import LABELS
from hd_video import probe,frames,encode
from hybrid import mask_grid
from v61 import analyze


def single(src,out,start,duration,hr,roi=(0,0,1,1),progress=print):
    validate(start,duration,hr,roi)
    src,out=Path(src),Path(out)
    size,rate,begin,total=probe(src,start,duration)
    out.mkdir(parents=True,exist_ok=False)
    cv.setNumThreads(3)
    fps=float(rate)
    n=2*round(3*fps)
    processor=HD(size,roi)
    w,h=size
    results=[]
    raw,scores,changes,thumbs=[],[],[],[]
    last=previous=None
    read=sent=0
    k=0
    first=0
    with closing(frames(src,size,begin,total)) as reader,closing(frames(src,size,begin,total)) as display,encode(out/'review.mp4',size,rate,total) as send,Geometry(out,size) as geom:
        def emit(end,active,row):
            nonlocal sent
            masks=mask_grid(np.stack(scores),processor.shape[::-1])
            while sent<end:
                im=next(display).copy()
                index=sent-first
                r=row if sent>=active else None
                geom.draw(im,scores[index],masks[index],sent,begin+sent/fps,r)
                if tuple(roi)!=(0,0,1,1):
                    x,y,rw,rh=roi
                    cv.rectangle(im,(round(x*w),round(y*h)),(round((x+rw)*w),round((y+rh)*h)),(236,202,65),2)
                if r:
                    for s in r['spots']:
                        j=sent-r['frame']+len(s['xy'])//2
                        pt=tuple(np.rint(s['xy'][j]).astype(int))
                        for c,th in [((19,29,34),9),((26,216,255),5)]:
                            cv.circle(im,pt,s['radius'],c,th,cv.LINE_AA)
                        cv.putText(im,f"{s['bpm']:.0f} / min",(pt[0]+20,pt[1]-20),0,1,(26,216,255),2,cv.LINE_AA)
                mode='BLIND' if hr is None else f'REF {hr:g}'
                status='EDGE' if not r else r['status'].upper()
                cv.rectangle(im,(0,h-55),(min(w,1210),h),(40,27,12),-1)
                cv.putText(im,f'V6.1    {mode}    {status}    {begin+sent/fps:.3f} s     |     RESEARCH ONLY',(24,h-17),0,1,(244,245,239),2,cv.LINE_AA)
                if r and sent==r['frame']:
                    cv.imencode('.png',im,[cv.IMWRITE_PNG_COMPRESSION,2])[1].tofile(str(out/f'frame_{sent}.png'))
                send(im)
                sent+=1
        while first+n<=total:
            while read<first+n:
                batch=[next(reader) for _ in range(min(8,first+n-read))]
                gray=[cv.cvtColor(b,cv.COLOR_BGR2GRAY) for b in batch]
                raw.extend(processor.fields(([last] if last is not None else [])+gray))
                last=gray[-1]
                for g in gray:
                    thumb=cv.resize(g,processor.canonical[::-1],interpolation=cv.INTER_AREA)
                    hh=len(thumb)
                    thumbs.append(cv.resize(thumb,(320,hh//2),interpolation=cv.INTER_AREA))
                    if previous is not None:
                        changes.append(cv.absdiff(previous,thumb)[hh//6:5*hh//6,106:534].mean())
                    previous=thumb
                scores.extend(processor.engine.masks(batch))
                read+=len(batch)
                if read%32<8:progress(f'V6.1    {read}/{total} 帧')
            data=dict(raw=np.stack(raw),scores=np.stack(scores),thumbs=np.stack(thumbs),changes=changes,fps=fps)
            row=analyze(data,processor.scale,hr,roi,processor.bounds if processor.local else None)
            center=first+n//2
            row.update(frame=center,t=center/fps,source_s=begin+center/fps)
            results.append(row)
            emit(round((k+1)*2*fps+n//2-fps),round(k*2*fps+n//2-fps),row)
            k+=1
            step=round(2*k*fps)-first
            if first+step+n>total:break
            for array in (raw,changes,thumbs,scores):del array[:step]
            first+=step
        while read<total:
            batch=[next(reader) for _ in range(min(8,total-read))]
            scores.extend(processor.engine.masks(batch))
            read+=len(batch)
        emit(total,total,None)
        if next(reader,None) is not None or next(display,None) is not None:raise ValueError('原片长度不一致')
    if probe(out/'review.mp4')!=(size,rate,0,total):raise ValueError('回放帧率或长度不一致')
    doc=dict(name=src.name,size=size,rate=str(rate),start=begin,hr=hr,roi=roi,frames=total,windows=results)
    (out/'v61.json').write_text(json.dumps(doc,indent=1,ensure_ascii=False),encoding='utf8')
    table=''
    for r in results:
        peaks='、'.join(f"{s['bpm']:g} 次/分" for s in r['spots']) or '—'
        table+=f"""<tr><td><button onclick="document.querySelector('video').currentTime={r['t']}">{r['source_s']:.3f} 秒</button></td><td>{LABELS[r['status']]}</td><td>{peaks}</td><td><a href="frame_{r['frame']}.png">中心帧</a></td></tr>"""
    mode='盲检' if hr is None else f'锁相参考 {hr:g} 次/分'
    (out/'index.html').write_text(f"""<!doctype html><meta charset="utf-8"><title>V6.1 局部运动复核</title>
    <style>body{{max-width:1080px;margin:auto;background:#ecf3f4;font:16px/1.65 Microsoft YaHei,sans-serif;color:#103443;padding:24px}}
    video,table{{width:100%;background:white}}td,th{{padding:10px;text-align:left}}a{{color:#087274}}button{{cursor:pointer}}</style>
    <h1>V6.1 · {mode}</h1><p>{html.escape(src.name)}　{w} × {h}　{fps:.3f} fps</p>
    <p>黄圈为周期运动，粉色为器械排除。锁相模式可能产生同频背景候选。结果未验证用于肾动脉定位，仅供离线研究。</p>
    <video controls muted src="review.mp4"></video><p><a href="pulse.csv">显示轨迹</a>　<a href="contours.jsonl.gz">器械轮廓</a>　<a href="v61.json">逐窗数据</a></p>
    <table><tr><th>原片时刻</th><th>状态</th><th>检测频率</th><th>截图</th></tr>{table}</table>""",encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--duration',type=float,default=12)
    p.add_argument('--hr',type=float)
    p.add_argument('--roi',nargs=4,type=float,default=(0,0,1,1))
    a=p.parse_args()
    single(a.video,a.out,a.start,a.duration,a.hr,a.roi)
