"""Local, standalone review for native video semi-synthetic pulse experiments."""
import csv
import gzip
import json
import hashlib
import statistics
from pathlib import Path
from fractions import Fraction
import cv2 as cv
import numpy as np
from semi_run import ROOT,SOURCES,cases,load,SIZE,save
from hd_video import probe


def verify(key,code):
    folder=ROOT/key
    path=folder/(code+'.mp4')
    doc=load(folder/'source.json')
    n=doc['n']*(10 if code=='all' else 1)
    size,rate,start,total=probe(path)
    assert size==SIZE and rate==Fraction(doc['rate']) and total==n,(path,size,rate,total)
    video=cv.VideoCapture(str(path))
    checks=[]
    for i in range(n):
        assert video.grab(),(path,i)
        if i%doc['n']==doc['n']//2:
            ok,image=video.retrieve()
            assert ok and image.shape==(1080,1920,3)
            ref=cv.imread(str(folder/((f"{i//doc['n']:02d}" if code=='all' else code)+'.jpg')))
            diff=cv.absdiff(image,ref).mean()
            assert diff<7,(path,diff)
            checks.append(round(float(diff),3))
    assert not video.grab()
    video.release()
    return dict(file=path.name,source=key,frames=total,rate=str(rate),size=size,center_diffs=checks,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def build():
    records=[]
    rows=[]
    candidate_rows=[]
    traces=[]
    for key in SOURCES:
        for code,freq,amp in cases():
            folder=ROOT/key
            data=load(folder/(code+'.metrics.json'))
            hit=data['hit']
            picked=data['selected'] or {}
            targets=data['target'] or [None,None]
            fields=[data['case'],data['group'],data['source_center'],freq or None,amp,*targets,
                    data['state'],data['count'],data['extra']]
            rows.append(fields+[picked.get(k) for k in ('id','x','y','bpm','df','error','median','p95')])
            for c in data['candidates']:
                candidate_rows.append(fields+[c[k] for k in ('id','x','y','bpm','df','error','median','p95','hit')])
            with gzip.open(folder/(code+'.csv.gz'),'rt',encoding='utf-8-sig') as stream:
                samples=list(csv.DictReader(stream))
            counts=set()
            series=[]
            for x in samples:
                counts.add(int(x['frame']))
                traces.append([data['case'],*x.values()])
                if x['candidate'] and amp:
                    d=np.hypot(float(x['x'])-float(x['injected_x']),float(x['y'])-float(x['injected_y']))
                    assert abs(float(x['distance_px'])-d)<.002
                    if int(x['candidate'])==picked['id']:series.append(float(x['distance_px']))
            assert len(counts)==data['frames']
            if series:
                assert len(series)==data['frames']
                assert abs(series[len(series)//2]-picked['error'])<.002
            data['series']=series
            data['path']=key+'/'+code
            records.append(data)
    main=['case','group','source_center_s','injected_cpm','amplitude_px','injected_x','injected_y',
          'outcome','candidates','unmatched']
    coord=['id','detected_x','detected_y','detected_cpm','frequency_delta','center_error_px','trajectory_median_px','trajectory_p95_px']
    for name,labels,values in [('summary',main+coord,rows),('candidates',main+coord+['hit'],candidate_rows),
                                ('tracks',['case',*samples[0].keys()],traces)]:
        with (ROOT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(labels)
            writer.writerows(values)
    save(ROOT/'summary.json',records)
    pos=[r for r in records if r['amplitude']]
    hits=[r for r in pos if r['hit']]
    med=statistics.median(r['selected']['error'] for r in hits) if hits else None
    stats=f"{len(hits)} / {len(pos)} 组命中　·　命中组中心误差中位数 {med:.2f} px" if med is not None else '无命中'
    (ROOT/'index.html').write_text(PAGE.replace('@stats',stats).replace('@data',json.dumps(records,ensure_ascii=False)),
                                  encoding='utf8')


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>真实手术背景 · 半合成搏动实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf3f5;color:#123444;font:15px/1.65 'Microsoft YaHei',sans-serif}
main{max-width:1280px;margin:auto;padding:18px}header,section{background:white;border-radius:15px;padding:22px 26px;margin-bottom:15px}
header{background:#0c2836;color:white}h1,h2,h3,p{margin:0 0 10px}h1{font-size:27px}h2{font-size:19px}
header b{font-size:19px;color:#89dfd3}header p{color:#ffddab;margin:10px 0 0}a{color:#006d72;text-underline-offset:4px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}.scroll{overflow:auto}.line{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin:8px 0}
table{width:100%;border-collapse:collapse;text-align:center;white-space:nowrap}td,th{padding:6px}th{background:#eff4f6}
button{font:inherit;padding:7px 10px;border:1px solid #ccd6dc;border-radius:7px;background:#f3f5f6;color:#354f59;cursor:pointer}
td button{width:100%}button.hit{background:#daf2eb;color:#00574c;border-color:#9bd4c9}button.sel{box-shadow:0 0 0 3px #196389 inset}
video{display:block;background:#0c2230;width:100%;max-height:630px;border-radius:9px}
#title{margin-right:auto}#note{color:#466474;font-variant-numeric:tabular-nums}
#charts{display:grid;grid-template-columns:minmax(210px,1fr) 2fr;gap:24px;margin:15px 0}
canvas{width:100%;height:auto;border:1px solid #dbe6ea;border-radius:10px}
#list{font-variant-numeric:tabular-nums}#list td{border-bottom:1px solid #dde9ed}
.muted{color:#566d79;font-size:14px}small{color:#b0e8e3;letter-spacing:2px}
@media(max-width:860px){.grid,#charts{grid-template-columns:1fr}main{padding:7px}section,header{padding:13px}h1{font-size:22px}td,th{padding:4px}button{font-size:13px;padding:7px 4px}}
</style><main>
<header><small>V5　/　1920 × 1080　/　离线研究</small>
<h1>真实手术背景上的人工搏动</h1><b>@stats</b>
<p>两个真实片段反复注入 18 组人工位移，另有 2 组零注入对照。没有肾门或真实隐藏血管标注，不能据此推断临床检出率。</p></header>
<section><h2>选择条件，查看对应录像</h2><div class="grid" id="groups"></div>
<p class="muted">行表示每分钟周期数，列表示峰值位移。绿色格子显示命中组的中心误差。蓝色内框表示当前录像。</p></section>
<section><div class="line"><h2 id="title"></h2><button id="mid">定位中心帧</button><a id="link">高清录像</a><a id="still" target="_blank">原尺寸截图</a></div>
<video id="movie" muted controls playsinline loop preload="metadata"></video>
<p id="note"></p>
<div class="scroll"><table id="list"><thead><tr><th>标记</th><th>中心 x</th><th>中心 y</th><th>次/分</th><th>位置误差 px</th><th>频差 / 分</th><th>结果</th></tr></thead><tbody id="rows"></tbody></table></div>
<div id="charts"><div><h3>中心帧偏移</h3><canvas id="position" width="420" height="260"></canvas></div>
<div><h3>全窗轨迹距离 · 像素</h3><canvas id="distance" width="840" height="260"></canvas></div></div>
<p id="numbers"></p><p class="muted">坐标原点为画面左上角，右为 x 正方向，下为 y 正方向。左图青色十字是注入中心，黄色实点是命中或最近候选，刻度随偏移调整。右图为同一候选与注入中心的逐帧距离。数值按原始像素计算。</p></section>
<section><h2>如何解读</h2>
<p>本机 ATLAS 录像 A 为脾切除片段，起点 207.0068 秒，180 帧，约 29.97 fps。B 为半结肠切除片段，起点 174.44 秒，150 帧，25 fps。先按画面稳定性、组织纹理和遮挡选择片段与点位。两段均保留原始镜头、器械和组织运动，每段约 6 秒。</p>
<p>以中心帧为锚点，独立的稀疏光流向前后追踪组织，在随动中心叠加正弦位移。空间包络为标准差 58 px 的高斯函数，位移沿 (0.28, 0.96) 方向，器械区抑制注入。峰值为单侧最大位移，单位为原图像素。该模型只模拟表面周期形变，没有模拟血管深度或真实组织力学。</p>
<p>检测直接使用注入后的未标记原尺寸帧，未输入参考频率、注入位置或目标搜索框。V5 使用全画面，按照原有评分阈值运行。评价与绘图在检测之后完成，播放器使用重新编码的回放。为便于复核，黄圈展示离线整窗轨迹，每组只判定一次。</p>
<p>沿用前次对照标准，同一候选在中心帧距离 ≤60 px 且频差 ≤6 次/分才算命中。多候选先选满足条件的最近者，没有命中则展示最近候选的偏差。无候选时距离未定义。轨迹距离不是各帧独立检测结果。</p>
<p>A 片左侧黑边附近在零注入时就有 48 次/分候选。B 片对照无候选。未注入不代表背景无生理运动，未匹配候选也没有真实动脉标注。较弱的两档信号均未命中，不能用这两段录像确定普遍检测下限。</p>
<div class="line"><a href="summary.csv">20 组结果 CSV</a><a href="candidates.csv">全部候选 CSV</a><a href="tracks.csv">逐帧坐标 CSV</a><a href="protocol.json">实验设置与代码指纹</a><a href="verification.json">回放校验</a></div></section></main>
<script>
const data=@data;
const id=k=>document.getElementById(k),movie=id('movie'),buttons=[];
function make(tag,base,t){const el=document.createElement(tag);el.textContent=t;base.append(el);return el}
for(const k of ['A','B']){
 const group=make('div',id('groups'),''),items=data.filter(r=>r.key==k),line=make('div',group,'');line.className='line';
 make('strong',line,k+' · '+items[0].group);make('a',line,'连续回放 10 组').href=k+'/all.mp4';
 const table=make('table',group,''),top=table.insertRow();
 for(const s of ['次/分','0.75 px','2.25 px','5 px'])make('th',top,s);
 function btn(r,td){const b=make('button',td,r.hit?r.selected.error.toFixed(2)+' px':r.state);
 b.classList.toggle('hit',r.hit);b.onclick=()=>choose(r);buttons.push([r,b]);}
 for(const f of [60,78,108]){const row=table.insertRow();make('th',row,f);for(const r of items.filter(x=>x.frequency===f))btn(r,row.insertCell());}
 const zero=table.insertRow();make('th',zero,'0 px');const cell=zero.insertCell();cell.colSpan=3;btn(items[0],cell);
}
function draw(r){
 const l=id('position').getContext('2d'),g=id('distance').getContext('2d'),p=r.selected;
 for(const c of [l,g]){c.clearRect(0,0,c.canvas.width,260);c.font='18px sans-serif';c.fillStyle='#405a66';c.lineWidth=2;}
 if(!p){for(const c of [l,g])c.fillText(r.amplitude?'无检测候选，无法计算距离':'零注入，无指定目标',32,128);return;}
 const dx=p.x-r.target[0],dy=p.y-r.target[1],s=Math.ceil(Math.max(12,Math.abs(dx),Math.abs(dy))*1.15);
 function line(c,x,y,u,v,col){c.strokeStyle=col;c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke()}
 const x=210+dx*96/s,y=128+dy*96/s;
 line(l,30,128,390,128,'#d2dee1');line(l,210,16,210,231,'#d2dee1');
 line(l,210,128,x,y,'#667982');line(l,199,128,221,128,'#009e9d');line(l,210,117,210,139,'#009e9d');
 l.beginPath();l.arc(x,y,7,0,2*Math.PI);l.fillStyle='#d5870a';l.fill();
 l.fillStyle='#405a66';l.fillText('Δx '+dx.toFixed(2)+'    Δy '+dy.toFixed(2)+'   px',22,248);
 const maximum=Math.ceil(Math.max(...r.series)*1.12);
 for(let i=0;i<=4;i++){let y=212-46*i;line(g,76,y,815,y,'#e0e9ed');g.fillText((i*maximum/4).toFixed(1),8,y+4);}
 for(let i=0;i<=6;i++)g.fillText(i+'s',68+i*122,242);
 g.beginPath();g.strokeStyle='#137d82';g.lineWidth=3;
 r.series.forEach((v,i)=>g.lineTo(76+732*i/r.series.length,212-184*v/maximum));g.stroke();
 line(g,442,20,442,212,'#c68421');
}
function choose(r){
 for(const [record,b] of buttons)b.classList.toggle('sel',record===r);
 id('title').textContent=r.case+' · '+r.group+'　'+(r.amplitude?r.frequency+' 次/分　'+r.amplitude+' px':'零注入对照')+'　'+r.state;
 movie.src=id('link').href=r.path+'.mp4';id('still').href=movie.poster=r.path+'.jpg';
 movie.onloadedmetadata=()=>{movie.pause();movie.currentTime=r.key==='A'?3.003:3};
 id('mid').onclick=()=>{movie.pause();movie.currentTime=r.key==='A'?3.003:3};
 id('note').textContent='原片中心时刻 '+r.source_center.toFixed(3)+' 秒　·　'+r.frames+' 帧　·　'+r.tracks+' 条有效轨迹　·　'+r.count+' 个检测候选';
 id('rows').replaceChildren();
 function row(cells){let tr=id('rows').insertRow();for(const x of cells)tr.insertCell().textContent=x??'—';}
 if(r.target)row(['注入',...r.target,r.frequency,'—','—','已知位置']);
 for(const c of r.candidates)row(['候选 '+c.id,c.x,c.y,c.bpm,c.error,c.df,c.hit?'命中':r.amplitude?'未匹配':'背景候选']);
 if(!r.count)row(['未出圈','—','—','—','—','—',r.state]);
 id('numbers').textContent=r.selected?'候选 '+r.selected.id+' 的全窗距离中位数为 '+r.selected.median.toFixed(2)+' px，第 95 百分位为 '+r.selected.p95.toFixed(2)+' px。':'';
 draw(r);
}
choose(data.find(x=>x.case==='B06')||data[0]);
</script></html>"""


if __name__=='__main__':
    build()
    cv.setNumThreads(2)
    verified=[verify(key,c) for key in SOURCES for c in [k for k,_,_ in cases()]+['all']]
    save(ROOT/'verification.json',verified)
    print('Verified',len(verified),'files, including both collections')
