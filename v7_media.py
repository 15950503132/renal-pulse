"""Offline research review. All positions refer to the displayed frame."""
from PIL import Image,ImageFont,ImageDraw
from v7_collect import CACHE,OUT,load,cv,np,renal
from hd_video import frames,encode
import tempfile
from functools import lru_cache

@lru_cache(None)
def font(n):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)

def bar(h,items,w=1696):
    canvas=Image.new('RGB',(w,h),'#0c1b2b')
    draw=ImageDraw.Draw(canvas)
    for x,y,n,txt,color in items:
        assert draw.textlength(txt,font=font(n))+x<w,txt
        draw.text((x,y),txt,font=font(n),fill=color)
    return np.asarray(canvas)[:,:,::-1].copy()

def circle(a,pt,c,r):
    for color,thick in [((18,22,33),5),(c,3)]:
        cv.circle(a,pt,r,color,thick,cv.LINE_AA)
        cv.drawMarker(a,pt,color,cv.MARKER_CROSS,12,thick,cv.LINE_AA)

def movie():
    p=next(q for name,q,*_ in renal() if name=='robot_fat')
    d=load(OUT/'robot_fat_24_848'/'blind.json')
    data=np.load(OUT/'lk.npz')
    chosen=abs(data['peak']-105)<=6
    xy=np.rint(data['xy'][:,chosen]).astype(int)
    top=bar(66,[(25,13,26,'01   原片   /   848 × 480    24 fps','#f2f7ff'),
                (870,13,26,'02   运动复核   /   离线分析 · 无人工注入','#f2f7ff'),
                (1360,16,22,'未确认血管位置   仅供研究','#ffcc74')])
    bot=bar(94,[(26,8,22,'PMC12974973   /   Langbo 等   CC BY 4.0    ·    节选、静音并叠加运动轨迹','#a3bbce'),
                (872,8,22,'黄圈   局部相位首选点','#ffd15b'),(1160,8,22,'紫圈   双侧反向运动首选点','#e9a7ff'),
                (872,47,21,'青点   8 秒内主频为 99–111 次/分的光流轨迹    ·    频率未经心电验证','#54e9dc')])
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        from pathlib import Path
        film=Path(td)/'review.mp4'
        with encode(film,(1696,640),24,192) as put:
            for i,f in enumerate(frames(p,(848,480),216,192)):
                row=d['windows'][-2 if i<96 else -1]
                idx=i+24*(219-int(row['source_s']))
                a=f.copy()
                for pt in xy[i]:cv.circle(a,tuple(pt),2,(213,240,72),-1,cv.LINE_AA)
                a=cv.addWeighted(a,.78,f,.22,0)
                for key,col,radius in [('spots',(91,209,255),28),('opposed',(255,167,233),20)]:
                    s=row[key][0]
                    circle(a,tuple(np.rint(s['xy'][idx]).astype(int)),col,radius)
                panel=np.vstack((top,np.hstack([f,a]),bot))
                t=216+i/24
                cv.putText(panel,f'{t:06.2f} s     |     window {int(row["source_s"])-3}-{int(row["source_s"])+3} s      |     {int(row["spots"][0]["bpm"])} cycles/min',
                        (27,618),cv.FONT_HERSHEY_SIMPLEX,.78,(249,244,231),2,cv.LINE_AA)
                if i==96:cv.imwrite(str(OUT/'poster.jpg'),panel,[cv.IMWRITE_JPEG_QUALITY,96])
                put(panel)
        film.replace(OUT/'kidney_review.mp4')

def atlas():
    for name in ('V07','V12'):
        path=CACHE/name
        a=cv.imread(str(path/'reference.png'))
        m=cv.imread(str(path/'labels.png'),0)==3
        a[m]=(a[m]*.35+.65*np.float32([135,255,59])).astype(np.uint8)
        pts=np.argwhere(m)[:,::-1]
        for s in load(OUT/name/'blind.json')['windows'][0]['opposed']:
            pt=np.rint([s['x'],s['y']]).astype(int)
            closest=pts[np.linalg.norm(pts-pt,axis=1).argmin()]
            cv.line(a,tuple(pt),tuple(closest),(247,250,253),1,cv.LINE_AA)
            circle(a,tuple(pt),(255,167,233),10)
            label='%.1f px'%np.linalg.norm(closest-pt)
            for c,w in [((0,0,0),4),((252,254,255),1)]:
                cv.putText(a,label,tuple(pt+[12,-12]),cv.FONT_HERSHEY_SIMPLEX,.53,c,w,cv.LINE_AA)
        cv.imwrite(str(OUT/name/'distance.png'),a)

if __name__=='__main__':
    atlas()
    movie()
