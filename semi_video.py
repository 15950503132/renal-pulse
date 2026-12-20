"""Evaluate after detection, draw high definition overlays, export all time series."""
import csv
import gzip
import subprocess
import time
from PIL import Image,ImageFont,ImageDraw
from semi_run import *
from hd_video import encode,FFMPEG,FLAGS
from hd_run import LABELS

CYAN=(241,236,10)
GOLD=(22,211,255)
INK=(27,24,10)


def evaluate(key,code,freq,amp,doc,det):
    n=doc['n']
    mid=n//2
    target=np.array(doc['track'])+displacements(n,Fraction(doc['rate']),freq,amp)
    candidates=[]
    for i,s in enumerate(det['spots']):
        xy=np.array(s['xy'])
        first=mid-len(xy)//2
        d=np.linalg.norm(xy-target[first:first+len(xy)],axis=1)
        dist=float(d[len(xy)//2])
        diff=abs(s['bpm']-freq)
        candidates.append(dict(id=i+1,x=s['x'],y=s['y'],bpm=s['bpm'],
                          error=round(dist,3) if amp else None,df=round(diff,2) if amp else None,
                          median=round(float(np.median(d)),3) if amp else None,
                          p95=round(float(np.percentile(d,95)),3) if amp else None,
                          hit=bool(amp and dist<=THRESHOLD and diff<=TOL)))
    picked=min(candidates,key=lambda d:(not d['hit'],d['error'] or 0)) if candidates and amp else None
    hit=bool(picked and picked['hit'])
    state=('命中' if hit else ('未命中' if det['status'] in ['quiet','candidate'] else '弃判')) if amp else ('对照有圈' if candidates else '对照无圈' if det['status']=='quiet' else '对照弃判')
    result=dict(case=key+code,key=key,group=doc['group'],frequency=freq or None,amplitude=amp,
                target=target[mid].round(3).tolist() if amp else None,status=det['status'],sec=det['seconds'],
                state=state,tracks=det['tracks'],count=len(candidates),candidates=candidates,hit=hit,
                selected=picked,extra=len(candidates)-int(hit),rate=doc['rate'],frames=n,
                source_center=round(doc['source_start']+mid/float(Fraction(doc['rate'])),5))
    return result,target


def panels(r):
    def font(size):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
    head=Image.new('RGB',(1920,68),'#0b2431')
    pen=ImageDraw.Draw(head)
    pen.text((32,10),'V5   /   半合成实验    '+r['case']+'    ·    '+r['group'],font=font(30),fill='#eaf3f6')
    pen.text((744,12),'青色十字  注入位置',font=font(26),fill='#49f3eb')
    pen.text((1050,12),'黄色圆圈  全部检测候选',font=font(26),fill='#ffd353')
    pen.text((1520,12),'人工信号    ·    仅供研究',font=font(26),fill='#ffc69e')
    bar=Image.new('RGB',(1920,116),'#0b2431')
    pen=ImageDraw.Draw(bar)
    p=r['selected']
    freq=r['frequency']
    if freq:
        inject_text=f"{freq} 次/分    {r['amplitude']:g} px"
        target='(%0.1f, %0.1f)'%tuple(r['target'])
        coord=('(%0.1f, %0.1f)'%(p['x'],p['y'])) if p else '无候选'
        dist=f"{p['error']:.1f} px" if p else '—'
    else:
        inject_text='零注入对照'
        target=coord=dist='—'
    detected=' / '.join(str(round(c['bpm'])) for c in r['candidates']) or '无'
    data=[(32,'注入设置',inject_text),(411,'注入坐标',target),(777,'匹配或最近候选',coord),
          (1162,'候选频率 / 分',detected),(1444,'中心帧误差',dist),(1706,'判定',r['state'])]
    for x,title,value in data:
        pen.text((x,10),title,font=font(23),fill='#a8bfca')
        pen.text((x,47),value,font=font(32),fill=('#76e3ad' if r['hit'] else '#ffd392') if x==1706 else '#f4f9fb')
    return tuple(np.array(img)[:,:,::-1].copy() for img in (head,bar))


def render(key,code,freq,amp,doc,images,mask,det,out):
    r,target=evaluate(key,code,freq,amp,doc,det)
    top,bar=panels(r)
    n=r['frames'];rate=Fraction(doc['rate'])
    folder=out/key
    temp=folder/(code+'.part.mp4')
    movie=folder/(code+'.mp4')
    times=range(n)
    sequence_frames=sequence(images,doc,mask,freq,amp)
    with gzip.open(folder/(code+'.csv.gz'),'wt',encoding='utf-8-sig',newline='') as f,encode(temp,SIZE,rate,n) as send:
        w=csv.writer(f)
        w.writerow(['frame','source_s','injected_x','injected_y','candidate','x','y','bpm','distance_px'])
        for k,im in zip(times,sequence_frames):
            frame=im.copy()
            frame[:len(top)]=top
            frame[-len(bar):]=bar
            tc=k/float(rate)
            truth=tuple(np.rint(target[k]).astype(int))
            base=[k,round(doc['source_start']+tc,6)]+(target[k].round(3).tolist() if amp else ['',''])
            active=0
            for i,spot in enumerate(det['spots']):
                xy=spot['xy']
                index=k-n//2+len(xy)//2
                if not 0<=index<len(xy):continue
                active+=1
                pos=tuple(np.rint(xy[index]).astype(int))
                dist=round(float(np.linalg.norm(target[k]-xy[index])),3) if amp else ''
                w.writerow(base+[i+1,*xy[index],spot['bpm'],dist])
                for color,thick in [(INK,9),(GOLD,5)]:
                    cv.circle(frame,pos,int(spot['radius']),color,thick,cv.LINE_AA)
                cv.circle(frame,pos,8,INK,-1,cv.LINE_AA)
                cv.circle(frame,pos,6,GOLD,-1,cv.LINE_AA)
                tx=int(max(12,min(1700,pos[0]-76)));ty=int(max(104,min(948,pos[1]-spot['radius']-14)))
                cv.rectangle(frame,(tx-5,ty-28),(tx+174,ty+8),INK,-1)
                cv.putText(frame,f"#{i+1}   {spot['bpm']:.0f} / min",(tx,ty),0,.76,GOLD,2,cv.LINE_AA)
            if not active:w.writerow(base+['']*5)
            if amp:
                for c,thick in [(INK,9),(CYAN,5)]:
                    cv.drawMarker(frame,truth,c,cv.MARKER_CROSS,52,thick,cv.LINE_AA)
                    cv.circle(frame,truth,33,c,thick-2,cv.LINE_AA)
            cv.rectangle(frame,(25,87),(298,134),INK,-1)
            cv.putText(frame,f"t {tc:04.2f}s   {k+1}/{n}",(40,120),0,.87,(239,242,248),2,cv.LINE_AA)
            if k==n//2:
                cv.imencode('.jpg',frame,[cv.IMWRITE_JPEG_QUALITY,97])[1].tofile(str(folder/(code+'.jpg')))
            send(frame)
    temp.replace(movie)
    save(folder/(code+'.metrics.json'),r)
    print(r['case'],r['state'],r['selected'],flush=True)


def run(out=ROOT):
    cv.setNumThreads(3)
    for key in SOURCES:
        folder=out/key
        doc=load(folder/'source.json')
        images=read_source(key)
        mask=np.load(folder/'tool.npz')['mask']
        for code,freq,amp in cases():
            if (folder/(code+'.metrics.json')).exists():continue
            src=folder/(code+'.json')
            deadline=time.time()+150
            while not src.exists():
                if time.time()>deadline:raise TimeoutError(src)
                time.sleep(1)
            render(key,code,freq,amp,doc,images,mask,load(src),out)
        del images
        playlist=folder/'video_list.txt'
        playlist.write_text(''.join("file '"+code+".mp4'\n" for code,_,_ in cases()),encoding='ascii')
        if not (folder/'all.mp4').exists():
            subprocess.run([FFMPEG,'-loglevel','error','-n','-f','concat','-safe','1','-i',str(playlist),
                            '-c','copy','-movflags','+faststart',str(folder/'all.mp4')],check=True,creationflags=FLAGS)


if __name__=='__main__':run()
