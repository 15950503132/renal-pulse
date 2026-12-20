"""Matched comparison on continuous clinical backgrounds. All marker data from saved detections."""
from semi_demo import *
from v6_cache import OUT
from v6_challenge import STUDY,source_c

def panel(title,no,hr,metrics,labels):
    im=Image.new('RGB',SIZE,'#0c2130');d=ImageDraw.Draw(im)
    def text(x,y,s,size,c='white',bold=False):
        d.text((x,y),s,font=font(size,bold),fill=c)
    text(32,20,f'{no:02d}   /   '+title,37,'#f6fafc',True)
    text(1300,28,'真实录像背景    ·    半合成研究    ·    非临床验证',24,'#ffdab5')
    for j,label in enumerate(labels):
        x=32+j*624
        text(x,108,label,31,'#83e4db',True)
        r=metrics[j]
        p=r['selected']
        text(x,518,r['state'],31,'#ffdd8a' if not r['hit'] else '#64ebbd',True)
        detail=f"{r['count']} 个候选"
        if p:detail+=f"    中心帧偏差 {p['error']:.1f} px"
        text(x+176,525,detail,25)
        peaks='  /  '.join(str(round(c['bpm'])) for c in r['candidates']) or '—'
        text(x,926,'候选频率    '+peaks+'   次/分',25,'#bcd0dc')
    text(32,1001,'上排完整画面    ·    下排局部放大',28)
    text(629,1001,'＋  注入位置',28,'#56f6e4',True)
    text(949,1001,'○  检测候选',28,'#ffcf42',True)
    text(1332,1001,'零注入对照中没有青色十字',25,'#a3c1d0')
    return np.asarray(im)[:,:,::-1].copy()


def make(fusion=False):
    cv.setNumThreads(3)
    scenes=[('A00',78,'未注入    /    脾切除录像左侧黑边',(260,350)),
            ('B05',78,'注入 2.25 px    /    每分钟 78 次',None),
            ('B07',108,'注入 0.75 px    /    每分钟 108 次',None),
            ('B00',60,'未注入    /    参考频率也会带来额外候选',(322,206))]
    if fusion:scenes.insert(3,('C03',72,'注入 5 px    /    V6.1 调整后的回顾性复测',None))
    filename='fusion.mp4' if fusion else 'comparison.mp4'
    key=None
    with encode(OUT/filename,SIZE,25,150*len(scenes)) as send:
        for no,(name,hr,title,focus) in enumerate(scenes,1):
            if name[0]!=key:
                key=name[0]
                folder=(STUDY if key=='C' else ROOT)/key
                doc=load(folder/'source.json')
                tool=np.load(folder/'tool.npz')['mask']
                frames=source_c() if key=='C' else read_source(key)
                site=np.float32(doc['track'])
            rows=[r for r in load(OUT/'all.json') if r['case']==name]
            version='V6.1' if fusion else 'V6'
            prefix='fusion_' if fusion else ''
            labels=['V5   原算法',version+'   盲检',f'{version}   锁相参考 {hr} 次/分']
            modes=['v5',prefix+'blind',prefix+'reference']
            if key=='C':
                modes=['v5','blind','fusion_blind']
                labels=['V5   原算法','V6   盲检','V6.1   融合盲检']
            metrics=[next(x for x in rows if x['method']==mode and x['reference'] in (None,hr)) for mode in modes]
            dets=[load(OUT/name/(m+(str(hr) if 'reference' in m else '')+'.json')) for m in modes]
            amp=rows[0]['amplitude']
            rate=float(Fraction(doc['rate']))
            deltas=displacements(doc['n'],rate,hr,amp)
            board=panel(title,no,hr,metrics,labels)
            for j in range(150):
                k=round(j/25*rate);im=board.copy()
                frame=inject(frames[k],site[k],deltas[k],tool[k])
                center=site[k] if amp else np.float32(focus)
                true=site[k]+deltas[k]
                zoomsize=(312,171) if not amp else (156,86)
                local=cv.resize(cv.getRectSubPix(frame,zoomsize,tuple(center)),(608,336),interpolation=cv.INTER_CUBIC)
                small=cv.resize(frame,(608,342),interpolation=cv.INTER_AREA)
                for m,det in enumerate(dets):
                    x=32+m*624
                    for y,bg,scale,origin in [(162,small,608/1920,np.zeros(2)),(574,local,608/zoomsize[0],center-np.array(zoomsize)/2)]:
                        panel_img=bg.copy()
                        if amp:point(panel_img,(true-origin)*scale,False)
                        for s in det['spots']:
                            ix=k-(doc['n']-len(s['xy']))//2
                            if 0<=ix<len(s['xy']):
                                p=(np.array(s['xy'][ix])-origin)*scale
                                if y==162:
                                    for col,width in [((31,21,14),6),((45,216,255),3)]:
                                        cv.circle(panel_img,tuple(np.rint(p).astype(int)),round(s['radius']*scale),col,width,cv.LINE_AA)
                                else:point(panel_img,p,True)
                        im[y:y+len(bg),x:x+608]=panel_img
                cv.rectangle(im,(32,1063),(32+round(1856*(j+1)/150),1067),(186,208,72),-1)
                if j==75:
                    cv.imwrite(str(OUT/(prefix+name+'.jpg')),cv.resize(im,(960,540),interpolation=cv.INTER_AREA))
                send(im)
            print(name,flush=True)
    v=cv.VideoCapture(str(OUT/filename))
    assert v.get(3)==1920 and v.get(4)==1080 and v.get(5)==25 and all(v.grab() for _ in range(150*len(scenes))) and not v.grab()
    v.release()

if __name__=='__main__':make()
