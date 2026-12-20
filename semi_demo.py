"""Native clinical background, semi-synthetic test, registered zoom with actual tracks."""
from semi_run import *
from hd_video import encode
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache

@lru_cache(None)
def font(s,b):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',s)

def canvas(step,row):
    navy='#0c222f';mint='#65ebdf';yellow='#ffcf4b'
    im=Image.new('RGB',SIZE,navy)
    d=ImageDraw.Draw(im)
    def title(x,y,str_,s,c='#f9fcfc',b=False):
        d.text((x,y),str_,font=font(s,b),fill=c)
    title(42,26,'V5    /    组织搏动检测',39,mint,True)
    for j,label in enumerate(['01    原片对照','02    注入 2.25 px','03    注入 5 px']):
        x=580+300*j
        title(x,34,label,27,mint if j==step else '#9eb6c0',j==step)
        if j==step:d.rounded_rectangle((x,86,x+236,90),radius=2,fill=mint)
    title(1492,32,'半合成实验   ·   仅供研究',29,'#fcd6ac')
    title(1445,136,'组织随动放大   ×5',32,'#eefaff',True)
    title(1445,202,'原图标记与局部中心对照',23,'#acc7cf')
    title(1445,706,'＋  注入点',29,mint,True)
    title(1664,706,'○  检测中心',29,yellow,True)
    d.line((1445,766,1865,766),fill='#345460',width=2)
    title(1445,792,'检测结果',25,'#adbec7')
    title(1445,838,['未检出候选','未命中','命中   78 次/分'][step],40,[mint,'#ffba8b',mint][step],True)
    title(1445,914,['未添加人工位移','有人工位移，无检测候选','中心帧误差  4.81 px'][step],28)
    title(44,935,'真实半结肠切除录像    /    同一段 6 秒组织运动',28,'#d3e2e8')
    title(44,994,'未注入信号' if not step else '人工注入    78 次/分      峰值位移    '+str(row['amplitude'])+' px',34,mint,True)
    return np.asarray(im)[:,:,::-1].copy()

def point(a,p,detect):
    p=tuple(np.rint(p).astype(int))
    for color,size in [((34,25,12),7),((34,213,255) if detect else (226,245,40),4)]:
        if detect:cv.circle(a,p,12,color,size,cv.LINE_AA)
        else:cv.drawMarker(a,p,color,cv.MARKER_CROSS,32,size,cv.LINE_AA)

def make():
    cv.setNumThreads(3)
    folder=ROOT/'B'
    doc=load(folder/'source.json')
    images=read_source('B')
    masks=np.load(folder/'tool.npz')['mask']
    site=np.float32(doc['track'])
    with encode(ROOT/'demo.mp4',SIZE,25,450) as send:
        for step,code in enumerate(['00','05','06']):
            row=load(folder/(code+'.metrics.json'))
            d=load(folder/(code+'.json'))
            amp=row['amplitude']
            target=site+displacements(150,25,78,amp)
            im=canvas(step,row)
            for i,f in enumerate(sequence(images,doc,masks,78,amp)):
                out=im.copy()
                # Preserve 1:1 native pixels in primary crop.
                out[116:916,44:1404]=f[100:900,:1360]
                origin=np.float32([44,16])
                z=cv.getRectSubPix(f,(84,84),tuple(site[i]))
                out[260:680,1445:1865]=cv.resize(z,(420,420),interpolation=cv.INTER_CUBIC)
                centre=np.float32([1654.5,469.5])
                if amp:
                    point(out,target[i]+origin,False)
                    point(out,centre+(target[i]-site[i])*5,False)
                for s in d['spots']:
                    xy=np.float32(s['xy'][i])
                    point(out,centre+(xy-site[i])*5,True)
                    for c,sz in [((28,25,12),8),((34,213,255),5)]:
                        cv.circle(out,tuple(np.rint(xy+origin).astype(int)),s['radius'],c,sz,cv.LINE_AA)
                cv.putText(out,f'{i/25:.2f} s   /   6.00 s',(1024,983),0,1,(232,233,235),2,cv.LINE_AA)
                cv.rectangle(out,(44,1060),(44+int(1360*(i+1)/150),1065),(214,223,55),-1)
                send(out)
                if i==75 and step==2:cv.imwrite(str(ROOT/'demo_preview.jpg'),cv.resize(out,(960,540),interpolation=cv.INTER_AREA))
    cap=cv.VideoCapture(str(ROOT/'demo.mp4'))
    assert cap.get(5)==25 and cap.get(3)==1920 and cap.get(4)==1080
    assert all(cap.grab() for _ in range(450)) and not cap.grab()
    cap.release()

if __name__=='__main__':make()
