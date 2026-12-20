"""Local review dashboard with paired comparisons and per-frame audit data."""
import csv
import json
import numpy as np
from detector import STATUS
from fusion_video import render
from fusion_run import OUT,CACHE


def summary(rows):
    usable=[r for r in rows if r["status"] in ("candidate","quiet")]
    counts=[len(rows),sum(r.get('previous') in ('candidate','quiet') for r in rows),
            sum(r['seconds']==6 for r in usable),sum(r['seconds']==4 for r in usable),
            len(rows)-len(usable),sum(bool(r['spots']) for r in rows)]
    return counts


def build(out,cache=CACHE):
    clips=[]
    for p in out.glob('*/metrics.json'):
        obj=json.loads(p.read_text(encoding='utf-8'))
        c=obj['config']
        if not (p.parent/'review.mp4').exists():
            render(p.parent,cache/(p.parent.name+'.npz'))
        group='肾手术补充' if c['clip'] in ('hand','robot') else 'ATLAS' if 'previous' in obj['windows'][0] else '本地片段'
        title={'hand':'手辅助肾手术','robot':'机器人肾手术','5YDMlxTl0k8_62':'肾脏与大动脉同框',
               '6qb-oFqRjbE_22':'肾脏可见'}.get(c['clip'],c['clip'])
        clips.append(dict(group=group,name=c['clip'],title=title,start=c['start'],rows=obj['windows']))
    order=['hand','robot','5YDMlxTl0k8_62','6qb-oFqRjbE_22']
    clips.sort(key=lambda x:(order.index(x['name']) if x['name'] in order else 4,x['name']))
    rows=[r for x in clips for r in x['rows']]
    with (out/'windows.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('分组 片段 原片中心秒 旧版状态 新版状态 有效秒数 有效点数 候选数 全局残差px 非刚性残差px 融合残差px 静脉预测面积比例 匹配帧 匹配平均绝对差 交集像素 预测像素 大静脉标注像素'.split())
        for x in clips:
            for r in x['rows']:
                m=r.get('mask') or {}
                w.writerow([x['group'],x['name'],round(r['source_s'],4),STATUS.get(r.get('previous'),'—'),
                            STATUS[r['status']],r['seconds'],r['tracks'],len(r['spots']),
                            *[r.get('variants',{}).get(k,{}).get('median_step_px','') for k in ['rigid','local','fusion']],
                            r['vein_area'],*[m.get(k,'') for k in ['index','mae','tp','pred','gt']]])
    groups={g:summary([r for x in clips if x['group']==g for r in x['rows']]) for g in sorted(set(x['group'] for x in clips))}
    compare=''
    valid=[r for r in rows if r.get('variants')]
    if valid:
        arr=np.array([[r['variants'][key]['median_step_px'] for key in ('rigid','local','fusion')] for r in valid])
        if (arr[:,0]>0).all():
            a,b=np.median(1-arr[:,1:]/arr[:,:1],axis=0)
            compare+=f'<p><b>运动残差</b>　以同一批轨迹的全局补偿为基准，{len(valid)} 个窗内，非刚性补偿与融合方案的残差降幅中位数分别为 {a:.1%} 和 {b:.1%}。这是跟踪点逐帧位移的变化，不能证明动脉定位更准。</p>'
    masks=[r['mask'] for r in rows if r['mask']]
    if masks:
        tp,pred,gt=[sum(m[k] for m in masks) for k in ('tp','pred','gt')]
        compare+=f'<p><b>静脉分割</b>　{len(masks)} 张可核对的 ATLAS 窗中心帧中，{sum(m["gt"]>0 for m in masks)} 张包含大静脉标注。汇总像素 Dice 为 {2*tp/max(pred+gt,1):.3f}，精确率 {tp/max(pred,1):.1%}，召回率 {tp/max(gt,1):.1%}。两套标注定义存在差异，青色区域可能误标其他组织。</p>'
    data=json.dumps([clips,STATUS],ensure_ascii=False)
    table=''.join('<tr><td>'+g+'</td>'+''.join('<td>'+str(n)+'</td>' for n in a)+'</tr>' for g,a in groups.items())
    if '本地片段' in groups:
        table=table.replace('</td><td>0</td>','</td><td>—</td>',1) if groups['本地片段'][0] else table
    html=PAGE.replace('__DATA__',data).replace('__TABLE__',table).replace('__COMPARE__',compare)
    (out/'index.html').write_text(html,encoding='utf-8')
    print(groups,compare)


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>组织运动与静脉分割复核</title>
<style>
*{box-sizing:border-box}body{background:#eef3f4;color:#123238;margin:0;font:14px/1.65 "Microsoft YaHei",sans-serif}main{max-width:1210px;margin:auto;padding:26px}
h1,h2,p{margin:6px 0}h1{font-size:24px}h2{font-size:17px}a{color:#00665f}header,.line{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
section,aside{background:white;border:1px solid #dce5e6;padding:17px;border-radius:12px;margin:12px 0;min-width:0}
.grid{display:grid;grid-template-columns:minmax(0,1.68fr) minmax(310px,1fr);gap:14px}
strong{letter-spacing:.08em;color:#00766c}small,.small{font-size:13px;color:#506873}
video{width:100%;max-height:64vh;background:#102730;border-radius:6px;margin-top:9px}
.warn{background:#fff4dc;color:#714912;border-left:4px solid #da912a;padding:9px 12px;margin:12px 0}
table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{padding:6px 10px;text-align:right;border-bottom:1px solid #e2ebed}th{background:#f1f7f6;color:#3e5961}td:first-child,th:first-child{text-align:left}
button,select{font:inherit;background:white;color:inherit;border:1px solid #cadadb;border-radius:6px;padding:6px;cursor:pointer}select{max-width:100%;width:100%;margin-bottom:8px}
#rows{overflow:auto;max-height:435px}button{display:block;width:100%;text-align:left;margin:6px 0;padding:9px}button:hover,button.on{background:#e5f5f1;border-color:#1b9385}
b.tag{font-size:13px;color:#12665d}#detail{background:#f2f6f6;padding:12px;border-radius:6px}
@media(max-width:840px){main{padding:12px}.grid{display:block}.grid section{margin-bottom:10px}}
</style>
<main><header><div><strong>VIP20K　/　离线研究　02</strong><h1>组织运动与静脉分割复核</h1></div><a href="windows.csv">导出逐窗 CSV</a></header>
<div class="warn">青色为模型预测的静脉区域，黄圈只表示周期运动。两者都不能确认或排除肾动脉。不可用于术中定位或手术决策。</div>
<section style="overflow:auto"><table><thead><tr><th>片段来源</th><th>总窗数</th><th>旧版可分析</th><th>新版 6 秒</th><th>另计 4 秒探索</th><th>未判读</th><th>候选窗</th></tr></thead>
<tbody>__TABLE__</tbody></table><small>窗口每 2 秒滑动一次，计数存在时间重叠。新版 6 秒和 4 秒分开统计。旧版为此前逐帧跟踪版本。</small></section>
<div class="grid"><section><div class="line"><h2 id="title"></h2><a id="raw">查看数据 JSON</a></div>
<video id="v" controls muted playsinline preload="metadata"></video><div class="line"><span id="clock"></span><small>选择窗口可跳转到中心帧</small></div>
<div id="detail"></div></section>
<aside><h2>片段与窗口</h2><select id="clips" aria-label="选择片段"></select>
<div class="line small"><span>原片中心秒数</span><span>窗口质量与检测状态</span></div><div id="rows"></div></aside></div>
<section><h2>结果解读</h2>__COMPARE__
<p>跟踪不稳、局部邻域不足或连续近静止时不判断搏动，仍会显示 VIP20K 预测。窗口不足 6 秒时，只有中央 4 秒有足够连续轨迹才进入短窗分析。残差单位为分析图像像素每帧。</p></section></main>
<script>
const [clips,statuses]=__DATA__, $=id=>document.getElementById(id),v=$('v');
let current,idx=-5;
clips.forEach((x,i)=>{let o=document.createElement('option');o.value=i;o.textContent=x.group+' · '+x.title+'  ('+x.rows.filter(r=>r.seconds).length+'/'+x.rows.length+')';$('clips').append(o)});
function show(k){
 if(idx===k)return;idx=k;let r=current.rows[k];
 Array.from($('rows').children).forEach((el,j)=>el.classList.toggle('on',k===j));
 if(!r){$('detail').textContent='边缘帧，缺少完整窗口。';return}
 let txt='<b>'+statuses[r.status]+'</b>　中心帧静脉预测面积 '+(r.vein_area*100).toFixed(2)+'%';
 if(r.variants){
 txt+='<br>全局 → 非刚性 → 融合的残差　'+['rigid','local','fusion'].map(key=>r.variants[key].median_step_px.toFixed(4)).join(' → ')+' px/帧';
 r.spots.forEach((s,i)=>{txt+='<br>候选 '+(i+1)+'　'+s.bpm+' 次/分　·　支持点 '+s.support+'　·　静脉预测重合 '+(100*r.vip_track_fraction[i]).toFixed(1)+'%'})
 }
 $('detail').innerHTML=txt;
}
function jump(i){v.pause();v.currentTime=current.rows[i].t;show(i)}
function loadClip(i){
 current=clips[i];idx=-5;$('title').textContent=current.title+'　/　'+current.start.toFixed(2)+' s 起';
 $('raw').href=current.name+'/metrics.json';$('rows').innerHTML='';
 current.rows.forEach((r,j)=>{let b=document.createElement('button');b.innerHTML='<div class="line"><b>'+r.source_s.toFixed(2)+' s</b><b class="tag">'+(r.seconds?r.seconds+' 秒 · ':'')+statuses[r.status]+'</b></div><small>旧版 '+(statuses[r.previous]||'—')+'　·　有效点 '+r.tracks+'</small>';b.onclick=()=>jump(j);$('rows').append(b)});
 let k=current.rows.findIndex(r=>r.spots.length);if(k<0)k=current.rows.findIndex(r=>r.seconds===6);if(k<0)k=current.rows.findIndex(r=>r.seconds>0);
 v.onloadedmetadata=()=>jump(Math.max(0,k));v.src=current.name+'/review.mp4';
}
v.ontimeupdate=()=>{$('clock').textContent='原片 '+(current.start+v.currentTime).toFixed(2)+' s';show(Math.floor(v.currentTime/2)-1)};
$('clips').onchange=e=>loadClip(Number(e.target.value));loadClip(0);
</script></html>"""


if __name__=='__main__':
    build(OUT)
