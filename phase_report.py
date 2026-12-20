"""Side-by-side audit of matched windows, served from local files only."""
import csv
import json
from pathlib import Path
import numpy as np
from detector import STATUS
from phase_run import OUT

FIRST='Vbcmx6eCqko_clip_0004'


def report(folder=OUT):
    clips=[json.loads(p.read_text(encoding='utf-8')) for p in folder.glob('*/phase.json')]
    if not clips:
        raise ValueError('No phase results')
    order=[FIRST,'hand','robot','5YDMlxTl0k8_62','6qb-oFqRjbE_22']
    clips.sort(key=lambda x:(order.index(x['clip']) if x['clip'] in order else 9,x['clip']))
    rows=[r for c in clips for r in c['windows']]
    paired='flow' in rows[0]
    with (folder/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('片段 原片秒 相位窗秒 相位状态 相位有效点 频带内点 初筛周期点 幅度门槛px 同频排除圈数 最终圈数 光流窗秒 光流状态 光流圈数'.split())
        for c in clips:
            for r in c['windows']:
                q=r['phase_quality']
                flow=r.get('flow',{})
                w.writerow([c['clip'],r['source_s'],r['seconds'],STATUS[r['status']],r['tracks'],q.get('band'),
                            q.get('periodic'),q.get('floor_px'),len(q.get('rejected',[])),len(r['spots']),
                            flow.get('seconds'),STATUS.get(flow.get('status'),''),len(flow['spots']) if flow else ''])
    def line(title,items):
        valid=[r for r in items if r['status'] in ('candidate','quiet')]
        cells=[title,len(items),sum(r['seconds']==6 for r in valid),sum(r['seconds']==4 for r in valid),
               len(items)-len(valid),sum(bool(r['spots']) for r in items)]
        return '<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>'
    table=line('复数小波相位',rows)
    note=extra=''
    if paired:
        if len(clips)!=22:
            raise ValueError('Incomplete batch')
        table+=line('非刚性光流 + VIP20K',[r['flow'] for r in rows])
        usable=lambda r:r['status'] in ('candidate','quiet')
        a,b,c,d=[sum((usable(r),usable(r['flow']))==pair for r in rows)
                 for pair in ((True,True),(True,False),(False,True),(False,False))]
        note=f'双方均可判读 {a} 窗，仅相位法可判读 {b} 窗，仅光流法可判读 {c} 窗，双方均未判读 {d} 窗。两法使用相同中心时刻，能连续跟踪的时长可能不同。'
        ph=json.loads((folder/'phantoms.json').read_text())
        audit=clips[0]['windows'][0]['phase_quality']['rejected']
        extra=DETAIL.replace('__SHARE__',f'{audit[0]["fraction"]:.1%}')
        for key in ('phase','flow'):
            hits=[v[key]['distance'] for v in ph if v[key]['hit']]
            fp=sum(v[key]['n'] for v in ph if not v['positive'])
            extra=extra.replace('__'+key+'__',f'{len(hits)} / 10　·　{np.median(hits):.2f} px　·　{fp} 圈')
    subtitle=f'{len(clips)} 段录像　/　{sum(c["frames"] for c in clips):,} 帧　/　{len(rows)} 个重叠窗口'
    page=PAGE.replace('__SUB__',subtitle).replace('__ROWS__',table).replace('__NOTE__',note).replace('__DETAIL__',extra)
    payload=json.dumps([clips,STATUS],ensure_ascii=False).replace('<',r'\u003c')
    (folder/'index.html').write_text(page.replace('__PAYLOAD__',payload),encoding='utf-8')
    print(subtitle,note)


DETAIL="""<div class="two">
<section><h2>误圈复核 · 半结肠切除术</h2>
<p>最初在原片 88.75 秒附近出现 3 个约 76 次/分的运动候选。与 ATLAS 第 2660 帧核对，圈心分别是肠系膜、器械、器械。三圈与标注的大动脉区域均无重叠，标注不能确认深部结构。</p>
<p>达到振幅门槛且与该频率相差不超过 6 次/分的点占 __SHARE__，分布在四个象限。新增的同频检查将此窗列为未判读。该规则根据本批结果制定，尚无独立临床验证。</p>
<a href="../phase_results/candidate.png">初版误圈截图</a>　<a href="audit.csv">标注核查 CSV</a>　<a href="../phase_results/Vbcmx6eCqko_clip_0004/phase.mp4">初版录像</a></section>
<section><h2>合成对照 · 18 组</h2><small>依次为命中数、命中时中心误差中位数、8 组对照的圈数</small>
<p><b>相位</b>　__phase__</p><p><b>光流</b>　__flow__</p>
<p>标称中心距离 ≤ 20 px 且频差 ≤ 6 次/分计为命中。光流使用非刚性补偿，合成纹理没有静脉标签，因此使用全零先验。误差以中心帧计算。该结果仅反映模拟信号恢复能力。</p>
<a href="phantoms.csv">逐场景 CSV</a>　<a href="../phase_demo/phase.mp4">合成演示 · 已知频率 78 次/分</a></section></div>"""

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>局部相位 · 搏动复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#14313a;font:14px/1.7 "Microsoft YaHei",sans-serif}
main{max-width:1230px;margin:auto;padding:25px}header,.line{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap}
h1,h2,p{margin:5px 0}h1{font-size:25px}h2{font-size:17px}small,.muted{font-size:13px;color:#506973}strong,a{color:#086c69}
section{background:white;border:1px solid #dce6ea;border-radius:12px;margin:12px 0;padding:17px;min-width:0;overflow:auto}
.two,.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.grid{grid-template-columns:minmax(0,1.75fr) minmax(340px,1fr)}
.warn{padding:10px 14px;border-left:4px solid #e4a22c;background:#fff3d9;color:#67450b;margin:13px 0}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:6px 10px;text-align:right;border-bottom:1px solid #e0e9eb}th{background:#eff7f7}td:first-child,th:first-child{text-align:left}
video{background:#102730;width:100%;max-height:60vh;display:block;margin:10px 0;border-radius:7px}
button,select{padding:6px 10px;border-radius:6px;border:1px solid #c5d4da;background:white;font:inherit;cursor:pointer;color:inherit}button.on{background:#e0f5f1;border-color:#128c83}
select{max-width:100%;width:100%}#rows{max-height:490px;overflow:auto}#rows button{display:grid;width:100%;grid-template-columns:76px 1fr 1fr;align-items:center;margin:6px 0;text-align:left;font-size:13px;gap:5px}
#info{background:#f3f7f8;padding:10px;border-radius:7px}#plot{display:flex;gap:3px;align-items:end;height:62px;border-bottom:1px solid #c3d7dc}#plot i{flex:1;background:#7594a3;border-radius:2px 2px 0 0}#plot i.band{background:#16837d}
@media(max-width:830px){main{padding:10px}.two,.grid{display:block}section{padding:12px}}
</style><main><header><div><strong>离线研究　/　03</strong><h1>复数小波 · 局部相位搏动复核</h1><div class="muted">__SUB__</div></div><a href="comparison.csv">逐窗结果 CSV</a></header>
<div class="warn">黄圈表示局部周期运动，光流视频的青色为静脉预测。均不能确认或排除肾动脉，不可用于手术决策。未判读的窗口不计为阴性。</div>
<section><table><thead><tr><th>方法</th><th>总窗口</th><th>完整 6 秒</th><th>另计 4 秒探索</th><th>未判读</th><th>候选窗</th></tr></thead>
<tbody>__ROWS__</tbody></table><p class="muted">__NOTE__</p></section>
<div class="grid"><section><div class="line"><h2 id="headline"></h2><div><button id="phase">局部相位</button> <button id="flow">光流复核</button></div></div>
<video id="v" muted controls playsinline></video><div class="line"><b id="clock"></b><a id="json">相位数据 JSON</a></div>
<div id="info"></div></section>
<section><h2>选择片段与中心时刻</h2><select id="select" aria-label="片段"></select>
<p class="muted">原片秒数　　相位状态　　　　光流状态</p><div id="rows"></div></section></div>
__DETAIL__
<p class="muted">分析频率为 20 帧/秒，窗口每 2 秒滑动。短窗要求至少 4 个完整周期。实际运动频率受视频剪辑和变速影响，不能作为心率读数。未使用稳定监护参考值时搜索 45–150 次/分。</p></main>
<script>
const [data,labels]=__PAYLOAD__, el=id=>document.getElementById(id), v=el('v');
let clip,selected=-7,view='phase';
const names={hand:'手辅助肾手术',robot:'机器人肾手术',Vbcmx6eCqko_clip_0004:'同频误圈复核',clip:'本地视频'};
const desc=r=>r?(r.seconds?r.seconds+'秒 · ':'')+labels[r.status]:'—';
function show(k){
 if(selected===k)return;selected=k;
 Array.from(el('rows').children).forEach((b,i)=>b.classList.toggle('on',k===i));
 let r=clip.windows[k];if(!r){el('info').textContent='边缘帧未分析';return}
 let q=r.phase_quality;
 let html='<b>相位　'+desc(r)+'</b>　'+(r.flow?'光流　'+desc(r.flow):'');
 if(q.histogram){
 html+='<br>有效点 '+r.tracks+'　·　频率范围内 '+q.band+'　·　初筛周期点 '+q.periodic;
 if(q.rejected?.length)html+='<p>已排除 '+q.rejected.length+' 个范围过广的同频候选。</p>';
 r.spots.forEach(s=>html+='<p>'+s.bpm+' 次/分　·　振幅 '+s.amplitude+' px　·　支持点 '+s.support+'</p>');
 html+='<div id="plot">'+q.histogram.map((n,j)=>'<i class="'+(j>=3&&j<=12?'band':'')+'" title="'+(20+j*10)+' 至 '+(30+j*10)+' 次/分，'+n+' 个点" style="height:'+60*n/Math.max(...q.histogram,1)+'px"></i>').join('')+'</div><small>相位主频分布 · 每格 10 次/分，从 20 到 310。绿色为 50–150 次/分区间。条高按本窗最大值归一化。</small>';
 }
 el('info').innerHTML=html;
}
function seek(k){v.pause();v.currentTime=clip.windows[k].t;show(k)}
function source(which,t){
 view=which;el('phase').classList.toggle('on',which==='phase');el('flow').classList.toggle('on',which==='flow');
 v.onloadedmetadata=()=>{v.currentTime=t;show(Math.floor(t/2)-1)};
 v.src=which==='phase'?clip.clip+'/phase.mp4':'../fusion_results/'+clip.clip+'/review.mp4';
}
function load(i){
 clip=data[i];selected=-7;el('rows').innerHTML='';el('headline').textContent=names[clip.clip]||clip.clip;
 el('flow').hidden=!clip.windows[0].flow;el('json').href=clip.clip+'/phase.json';
 clip.windows.forEach((r,k)=>{let b=document.createElement('button');b.innerHTML='<b>'+r.source_s.toFixed(2)+'</b><span>'+desc(r)+'</span><span>'+desc(r.flow)+'</span>';b.onclick=()=>seek(k);el('rows').append(b)});
 let first=clip.windows.find(r=>r.status==='shared'||r.spots.length)||clip.windows.find(r=>r.seconds===6)||clip.windows.find(r=>r.seconds)||clip.windows[0];
 source('phase',first.t);
}
data.forEach((x,i)=>{let o=document.createElement('option');o.value=i;o.textContent=(names[x.clip]||x.clip)+'  /  '+x.start.toFixed(2)+' s';el('select').append(o)});
el('select').onchange=e=>load(+e.target.value);el('phase').onclick=()=>source('phase',v.currentTime);el('flow').onclick=()=>source('flow',v.currentTime);
v.ontimeupdate=()=>{el('clock').textContent='原片 '+(clip.start+v.currentTime).toFixed(2)+' s';show(Math.floor(v.currentTime/2)-1)};
load(0);
</script></html>"""


if __name__=='__main__':
    report()
