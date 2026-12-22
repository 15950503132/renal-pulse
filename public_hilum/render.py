from analyze import *
from hybrid import mask_grid
from hd_video import encode
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache

AMBER='#ffcb6c'
MINT='#54ead2'
LIGHT='#f4f7fa'
DIM='#a6becd'
NAVY='#091a29'
@lru_cache(None)
def font(sz,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/'+('msyhbd.ttc' if b else 'msyh.ttc'),sz)
def put(d,x,y,s,size=24,c=LIGHT,b=False):
    f=font(size,b)
    assert d.textlength(s,font=f)+x<1915,s
    d.text((x,y),s,font=f,fill=c)
def stamp(t):
    return f'{int(t)//60:02}:{int(t)%60:02}'
def doc(key):return json.loads((DIR/(str(key)+'.json')).read_text())
def panel(r,st,n,zoom=False):
    img=Image.new('RGB',(1920,1080),NAVY);d=ImageDraw.Draw(img)
    d.rectangle((1536,0,1919,863),fill='#10293c')
    put(d,1566,35,'RENAL  /  PULSE',26,MINT,True)
    put(d,1566,94,'单窗复核' if zoom else '肾动脉分离' if st!=628 else '夹闭章节',38,LIGHT,True)
    put(d,1566,157,'原片窗口中心   '+stamp(r['time']),24,DIM)
    put(d,1566,206,'分析时长   '+str(r.get('seconds','—'))+' 秒',23,DIM)
    d.line((1566,268,1886,268),fill='#38536b',width=2)
    for k,y,c in [('v10',305,MINT),('v9',514,AMBER)]:
        put(d,1566,y,k.upper()+'   '+('首选候选' if r[k] else '检测'),28,c,True)
        if r[k]:
            s=r[k][0]
            put(d,1566,y+50,str(s['bpm'])+' 次/分',42,LIGHT,True)
            put(d,1566,y+125,'邻近支持轨迹   '+str(s['support']),23,DIM)
        else:
            txt={'coverage':'追踪覆盖不足','unstable':'运动不稳定','ok':'未检出候选'}[r['quality']]
            put(d,1566,y+66,txt,29,DIM,True)
    d.line((1566,727,1886,727),fill='#38536b',width=2)
    put(d,1566,752,'器械排除轮廓',24,'#91b9ff')
    put(d,1566,799,'频率按视频时间计算',22,DIM)
    if not zoom:
        put(d,32,885,'01  /  真实录像盲检' if st!=628 else '02  /  真实录像盲检',29,LIGHT,True)
        put(d,400,888,'未注入模拟信号    ·    未提供心率    ·    每窗仅显示排名第一的位置',24,DIM)
        put(d,1630,888,f'窗口    {n+1:02} / 60',25,LIGHT,True)
        for i,q in enumerate(allrows):
            c=MINT if q['v10'] else AMBER if q['v9'] else '#526979' if q['quality']=='ok' else '#283e53'
            x=32+30*i+int(i>=53)*35
            d.rectangle((x,949,x+25,965),fill=c)
            if i==n:d.rectangle((x-2,941,x+27,975),outline=LIGHT,width=3)
    else:
        put(d,28,880,'V10  /  局部位移',28,MINT,True)
        put(d,29,928,'最近 5 条轨迹的主轴投影',21,DIM)
        trace=np.asarray(doc('audit_516_540')['trace'])
        pts=[(350+i*1530/(len(trace)-1),924-42*x/max(abs(trace))) for i,x in enumerate(trace)]
        d.line((350,924,1880,924),fill='#44576a',width=1)
        d.line(pts,fill=MINT,width=3)
    put(d,30,1007,'Fox Chase Cancer Center    /    1080p 教学录像节选    ·    离线分析',22,DIM)
    put(d,1015,1002,'候选仅表示周期运动，不能确认动脉位置或心率。仅供研究。',26,AMBER,True)
    return cv.cvtColor(np.asarray(img),cv.COLOR_RGB2BGR)
def paint(bg,im,row,j,mask,zoom=False):
    arr=bg.copy()
    v=cv.resize(im,(1536,864),interpolation=cv.INTER_AREA)
    cs,_=cv.findContours(mask.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    cs=[np.rint((c+.5)*6-.5).astype('int32') for c in cs if cv.contourArea(c)>8]
    cv.drawContours(v,cs,-1,(255,185,145),2,cv.LINE_AA)
    for key,col,radius in [('v9',(108,203,255),37),('v10',(210,234,84),44)]:
        if not row[key]:continue
        q=row[key][0]
        path=q['xy']
        k=j-row['frame']+len(path)//2
        if not 0<=k<len(path):continue
        x,y=np.rint((np.array(path[k])+.5)*2.4-.5).astype(int)
        for color,thick in [((12,20,27),8),(col,4)]:
            cv.circle(v,(x,y),radius,color,thick,cv.LINE_AA)
            cv.putText(v,key.upper(),(x+radius+5,y+5),cv.FONT_HERSHEY_SIMPLEX,.8,color,max(2,thick-2),cv.LINE_AA)
        cv.circle(v,(x,y),3,col,-1,cv.LINE_AA)
    arr[:864,:1536]=v
    if zoom:
        px=round(350+(j-450)*1530/179)
        cv.line(arr,(px,877),(px,971),(251,251,251),2)
    return arr
entries=[(st,row) for st in [516,554,628] for row in doc(st)['windows']]
allrows=[r for _,r in entries]
def write():
    assert len(entries)==60
    cv.setNumThreads(3)
    with (DIR/'windows.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['section','center_s','quality','duration_s','tracks','version','rank','cycles_per_min','native_x','native_y','support','score','adjacent_in_block'])
        for start,r in entries:
            for k in ['v9','v10']:
                for rank,s in enumerate(r[k] or [None],1):
                    w.writerow([6 if start!=628 else 8,r['time'],r['quality'],r.get('seconds'),r['tracks'],k]+
                         ([rank,s['bpm'],*s['native_xy'],s['support'],s['score'],str(s['repeat'])] if s else [None]*7))
    with encode(DIR/'fox_compare.mp4',SIZE,RATE,1799) as send,encode(DIR/'fox_focus.mp4',SIZE,RATE,180) as focus:
        n=0
        for st in [516,554,628]:
            d=doc(st)
            with np.load(DIR/f'{st}.npz') as z:mask=mask_grid(z['scores'],(256,144))
            if st==516:
                selected=next(r for r in d['windows'] if r['frame']==540)
                zoom=panel(selected,516,0,True)
            for j,im in enumerate(frames(SRC,SIZE,st,d['count'])):
                if st==516 and 450<=j<630:
                    fr=paint(zoom,im,selected,j,mask[j],True)
                    if j==540:cv.imwrite(str(DIR/'focus.jpg'),fr,[cv.IMWRITE_JPEG_QUALITY,95])
                    focus(fr)
                if j<75 or j>=75+30*len(d['windows'])-int(st==516):continue
                idx=(j-75)//30
                r=d['windows'][idx]
                if (j-75)%30==0:
                    bg=panel(r,st,n);n+=1
                    if n%10==0:print('rendered',n,flush=True)
                send(paint(bg,im,r,j,mask[j]))
        assert n==60
if __name__=='__main__':write()
