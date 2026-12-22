"""Local-only V11 replay. The image is the unmodified source except for the overlays."""
from v11_fox import DIR,OUT,load,np,cv
from hybrid import mask_grid
from hd_video import encode,frames
from fractions import Fraction
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache

RATE=Fraction(30000,1001)
SIZE=(1920,1080)
MINT='#54ead2';AMBER='#ffcb6c';LIGHT='#f4f7fa';DIM='#a6becd'
@lru_cache(None)
def font(n,b):return ImageFont.truetype('C:/Windows/Fonts/'+('msyhbd.ttc' if b else 'msyh.ttc'),n)
def put(d,x,y,s,size=24,c=LIGHT,b=False):
    f=font(size,b)
    assert d.textlength(s,font=f)+x<1915,s
    d.text((x,y),s,font=f,fill=c)
def panel(rows,i):
    r=rows[i]
    s=r['spots'][0] if r['spots'] else None
    pic=Image.new('RGB',SIZE,'#091a29')
    d=ImageDraw.Draw(pic)
    d.rectangle((1536,0,1919,863),fill='#10293c')
    put(d,1566,36,'RENAL  /  PULSE   V11',26,MINT,True)
    put(d,1566,98,'肾动脉分离' if i<53 else '夹闭章节',39,LIGHT,True)
    t=int(r['time'])
    put(d,1566,169,f'原片窗口中心   {t//60:02}:{t%60:02}',24,DIM)
    d.line((1566,240,1884,240),fill='#38536b',width=2)
    status={'coverage':'追踪覆盖不足','unstable':'运动不稳定','ok':'未检出候选'}
    put(d,1566,288,'首选位置',22,DIM)
    if s:
        color=MINT if s['method']=='v10' else AMBER
        put(d,1566,333,'V10 保留' if s['method']=='v10' else 'V11 区域补充',32,color,True)
        put(d,1566,407,str(s['bpm'])+' 次/分',43,LIGHT,True)
        put(d,1566,490,'邻近支持轨迹   '+str(s['support']),22,DIM)
    else:put(d,1566,357,status[r['status']],32,LIGHT,True)
    d.line((1566,568,1884,568),fill='#38536b',width=2)
    put(d,1566,608,'跨窗持续性',23,DIM)
    put(d,1566,658,'通过' if s and s['event'] else '未通过' if s else '—',33,LIGHT,True)
    put(d,1566,764,'蓝线为器械排除轮廓',23,'#91b9ff')
    put(d,1566,805,'频率按视频时间计算',22,DIM)
    put(d,30,884,'真实录像   /   无模拟注入',28,LIGHT,True)
    put(d,535,886,'●  V10 保留',24,MINT,True)
    put(d,775,886,'●  区域补充',24,AMBER,True)
    put(d,1010,886,'●  未报点',24,DIM)
    put(d,1230,886,'●  追踪不足',24,'#738694')
    put(d,1660,886,f'窗口   {i+1:02} / 60',25,LIGHT,True)
    for k,q in enumerate(rows):
        color=(MINT if q['spots'][0]['method']=='v10' else AMBER) if q['spots'] else '#9fb5c7' if q['status']=='ok' else '#374e61'
        x=32+30*k+int(k>=53)*35
        d.rectangle((x,949,x+25,965),fill=color)
        if i==k:d.rectangle((x-2,941,x+27,975),outline=LIGHT,width=3)
    put(d,30,1007,'Fox Chase Cancer Center    /    1080p 教学录像节选    ·    离线分析',22,DIM)
    put(d,1015,1002,'候选仅表示周期运动，不能确认动脉位置或心率。仅供研究。',26,AMBER,True)
    return cv.cvtColor(np.asarray(pic),cv.COLOR_RGB2BGR)
def run():
    rows=load(OUT/'fox.json')['rows']
    cv.setNumThreads(3)
    n=0
    with encode(OUT/'V11_fox_60s.mp4',SIZE,RATE,1799) as send:
        for st in [516,554,628]:
            d=load(DIR/f'{st}.json')
            with np.load(DIR/f'{st}.npz') as z:mask=mask_grid(z['scores'],(256,144))
            for j,im in enumerate(frames(DIR/'index.bin',SIZE,st,d['count'])):
                if j<75 or j>=75+30*len(d['windows'])-int(st==516):continue
                if (j-75)%30==0:
                    r=rows[n]
                    assert r['start']==st and r['frame']==j+15
                    bg=panel(rows,n);n+=1
                arr=bg.copy()
                view=cv.resize(im,(1536,864),interpolation=cv.INTER_AREA)
                cs,_=cv.findContours(mask[j].astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
                contours=[np.rint((c+.5)*6-.5).astype('int32') for c in cs if cv.contourArea(c)>8]
                cv.drawContours(view,contours,-1,(255,185,145),2,cv.LINE_AA)
                if r['spots']:
                    s=r['spots'][0]
                    xy=np.asarray(s['xy'])
                    point=xy[len(xy)//2+j-r['frame']]
                    x,y=np.rint((point+.5)*2.4-.5).astype(int)
                    color=(210,234,84) if s['method']=='v10' else (108,203,255)
                    for col,w in [((12,20,27),8),(color,4)]:
                        cv.circle(view,(x,y),40,col,w,cv.LINE_AA)
                    cv.circle(view,(x,y),3,color,-1,cv.LINE_AA)
                arr[:864,:1536]=view
                if j==r['frame'] and r['spots']:cv.imwrite(str(OUT/('shot_'+str(int(r['time']))+'.jpg')),arr)
                send(arr)
        assert n==60
if __name__=='__main__':run()
