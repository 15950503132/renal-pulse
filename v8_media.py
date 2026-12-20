"""Research-only video. Center-frame agreement is evaluated on native frames."""
from v8_inputs import OUT,OLD,VIP,renal,load,frames,cv,np,CACHE,save
from hybrid import mask_grid
from v7_media import bar,circle
from hd_video import encode
from pathlib import Path
import tempfile

def movie():
    tag='robot_fat_24_848'
    det=load(OUT/'blind.json')
    old=load(OLD/tag/'blind.json')
    p=next(p for name,p,*_ in renal() if name=='robot_fat')
    net=VIP()
    masks=mask_grid(np.load(CACHE/tag/'data.npz')['scores'],(106,60))[-192:]
    counts=[]
    assert net.sha==det['model_sha']
    head=bar(68,[(24,12,28,'01    原始录像    /    848 × 480    24 fps','#e2effb'),(873,12,28,'02    局部相位与运动源拟合','#e2effb'),(1374,15,23,'未验证血管位置    仅供研究','#ffcd7d')])
    bottom=bar(92,[(25,10,21,'Langbo 等    /    PMC12974973    /    CC BY 4.0    ·    节选与叠加','#aac9da'),
        (874,10,22,'绿线   VIP20K 排除器械后','#62e9bc'),(1212,10,22,'黄圈   局部相位','#ffd15b'),(1442,10,22,'紫圈   拟合首选点','#e8a7ff')])
    ims=list(frames(p,(848,480),216,192))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        film=Path(tmp)/'review.mp4'
        with encode(film,(1696,640),24,192) as send:
            for j in range(0,len(ims),4):
                # One-frame inference matches the cached center-frame prior exactly.
                for i in range(j,j+4):
                    frame=ims[i]
                    prior=net([frame])[0]
                    row=old['windows'][-2 if i<96 else -1]
                    idx=i+24*(219-int(row['source_s']))
                    k=tag+'_'+str(row['center'])
                    s=row['spots'][0]
                    v=det['results'][k]['fused'][0]
                    gap=float(np.hypot(s['x']-v['x'],s['y']-v['y']))
                    agree=gap<=20 and abs(s['bpm']-v['bpm'])<=6
                    a=frame.copy()
                    vessel=cv.resize(prior,(848,480))>=128
                    tool=cv.resize(masks[i].astype('uint8'),(848,480),interpolation=0).astype(bool)
                    counts.append([int(vessel.sum()),int((vessel&tool).sum())])
                    contours,_=cv.findContours((vessel&~tool).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
                    cv.drawContours(a,contours,-1,(154,238,69),2,cv.LINE_AA)
                    for point,r,col in [(s,26,(91,209,255)),(v,15,(255,167,233))]:
                        xy=point['xy']
                        pt=tuple(np.rint(xy[idx+len(xy)//2-72]).astype(int))
                        circle(a,pt,col,r)
                    caption='两法中心接近，保留复核' if agree else '两法中心分离，暂不合并'
                    text=f"窗口中心 {int(row['source_s'])} 秒　 /　相距 {gap:.1f} 像素　 /　{caption}"
                    line=bar(44,[(874,0,22,text,'#a9f3df' if agree else '#ffcd7d')])
                    panel=np.vstack((head,np.hstack([frame,a]),bottom))
                    panel[-44:]=line
                    cv.putText(panel,f"{216+i/24:.2f} s    |    {int(s['bpm'])} cycles/min    |    V8   RESEARCH ONLY",(25,620),0,.68,(244,245,242),2,cv.LINE_AA)
                    if i in [72,120]:cv.imwrite(str(OUT/f'{216+i//24}.jpg'),panel,[cv.IMWRITE_JPEG_QUALITY,96])
                    send(panel)
        film.replace(OUT/'review.mp4')
    save(OUT/'tool_overlap.json',counts)
if __name__=='__main__':movie()
