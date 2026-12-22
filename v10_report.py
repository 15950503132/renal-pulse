"""Build an offline comparison. Source frames are optional local siblings, never embedded."""
import csv,json
from pathlib import Path
OUT=Path(__file__).resolve().parent/'v10_results'
def read(f):
    return json.loads((OUT/f).read_text(encoding='utf8'))
def build():
    groups=[read(k+'.json') for k,_ in read('protocol.json')['clips']]
    summary=[read(s+'_summary.json') for s in ('renal','development')]
    with (OUT/'misses.csv').open(encoding='utf-8-sig') as f:
        misses=list(csv.DictReader(f))
    n=sum(int(r['qualifying_seeds'])==0 for r in misses)
    html=PAGE.replace('DATA_HERE',json.dumps(groups,ensure_ascii=False)).replace('SUMMARY_HERE',json.dumps(summary))
    html=html.replace('MISSED_HERE',str(len(misses))).replace('NOSEED_HERE',str(n))
    (OUT/'index.html').write_text(html,encoding='utf-8')

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>V10 · 肾手术背景搏动盲测</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#172d39;font:15px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:28px auto;padding:0 20px}h1,h2,p{margin:0 0 10px}h1{font-size:clamp(23px,4vw,32px)}h2{font-size:19px}small{font-size:13px;color:#486571}
section{background:white;padding:20px;border:1px solid #d5e1e4;border-radius:12px;margin:16px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:24px}
.frame{position:relative;width:100%;background:#142733;border-radius:9px;overflow:hidden}
svg,.frame img{position:absolute;inset:0;width:100%;height:100%}
.frame img{object-fit:fill}label{display:inline-block;margin:4px 12px 8px 0}select,button{background:#fff;color:#153341;border:1px solid #b0c9d0;border-radius:6px;padding:8px;cursor:pointer;font:inherit}
button{color:#fff;background:#12675f}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:7px 5px;text-align:right;border-bottom:1px solid #dde5e7}td:first-child,th:first-child{text-align:left}th{color:#426776}tr:last-child{font-weight:bold;color:#006c60}
a{color:#046465;margin-right:16px}#detail{margin:12px 0}.note{color:#895019}strong{color:#01695d}
</style><main>
<small>RENAL PULSE　/　V10　　离线研究</small><h1>肾手术背景中的局部搏动盲测</h1>
<p>真实手术画面上叠加已知位移，按首选点的位置与频率评分。未验证真实隐藏动脉位置，不可用于手术决策。</p>
<section><div class="grid"><div><h2>新增肾手术背景测试</h2><div id="renal"></div><small>5 段可用视频片段来自 3 个来源。另 1 段运动不稳定，未能生成注入试验。对照含 5 组原片和 5 组单次牵拉。</small></div>
<div><h2>既有 1080p 开发集</h2><div id="dev"></div><small>同一批数据用于调试和回放，5 个背景均为非肾手术。弱信号按 1920 像素宽度下峰值小于 1 像素定义。</small></div></div></section>
<section><h2>逐组查看中心位置</h2>
<label>片段 <select id="clip"></select></label><label>试验 <select id="trial"></select></label>
<button id="next">下一组 →</button>　<label><input type="checkbox" id="show" checked>原片中心帧</label>
<p id="meta"></p><div class="frame" id="panel"><img id="src" alt=""><svg id="plot" role="img" aria-label="注入点与检测位置"></svg></div>
<small id="legend"></small><div id="detail"></div>
<small>青色十字为模拟中心，虚线为容许半径。橙色圆环为 V9 首选点，粉色方框为 V10 首选点。底图为未经注入的同一中心帧，周期注入在这一时刻位移为零。无底图时按相同坐标展示。原片与单次牵拉仅统计是否出点。</small></section>
<section><h2>如何解读结果</h2>
<p>按画幅宽度折算至 1920 像素，中心偏差 ≤60 像素且频差 ≤6 次/分为命中。各组均未输入心率、注入位置或血管标注。去掉白化的版本保留 V10 的其余步骤。对照原片可能已有生理运动，出点不能直接视为临床误报。</p>
<p>V10 在新测试的 MISSED_HERE 个漏检中，有 NOSEED_HERE 个在目标范围内找不到同时满足主频及拟合分数门槛的轨迹。原片另测 128 个重叠窗，40 个通过质量检查，V9 和 V10 分别在 31 和 3 个窗口报点。</p>
<p class="note">同一背景上的多次模拟彼此相关。两种运动形式分别搭配固定中心频率，无法分离形态和频率对检测的影响。没有报点不能排除真实血管。</p>
<a href="renal.csv">新增盲测</a><a href="misses.csv">漏检核查</a><a href="original.csv">无注入复测</a><a href="development.csv">开发集</a><a href="protocol.json">固定参数</a></section>
</main><script>
const data=DATA_HERE, summary=SUMMARY_HERE, el=id=>document.getElementById(id);
const methods=[['v9','V9'],['plain','V10 去掉白化'],['v10','V10']];
const names={lap_lower:'下方入路',lap_pole:'肾下极',robot_early:'机器人早期片段',robot_fat:'脂肪分离',robot:'机器人肾手术'};
const clips=data.filter(d=>d.status==='ok');
function table(id,headers,rows){el(id).innerHTML='<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
['renal','dev'].forEach((id,i)=>table(id,['方法','命中','弱信号命中','对照出点'],methods.map(([k,l])=>{let r=summary[i][k];return [l,r.hit+'/'+r.n,r.weak_hit+'/'+r.weak_n,r.control_spots+'/'+r.control_n]})));
clips.forEach(d=>el('clip').add(new Option(names[d.name]+' · '+d.center+' 秒',d.name)));
const labels={zero:'原片',transient:'单次牵拉',shift:'整体位移',expand:'双侧扩张'};
clips[0].cases.forEach((c,i)=>el('trial').add(new Option(labels[c.kind]+(c.rate?' · '+c.rate+' 次/分 · '+c.amp+' px 等效':''),i)));
el('trial').selectedIndex=2;
function draw(){
 const d=clips[el('clip').selectedIndex],c=d.cases[el('trial').selectedIndex], [w,h]=d.size, [x,y]=d.target, r=w/32;
 const img=el('src'),plot=el('plot'),panel=el('panel');
 panel.style.aspectRatio=w+'/'+h;img.onerror=()=>{img.hidden=true;el('legend').textContent='仅坐标示意 · 未加载本地底图'};img.onload=()=>{img.hidden=!el('show').checked;el('legend').textContent='来源 PMC'+d.pmc+' · '+d.center+' 秒'};
 img.src=d.name+'.png';img.hidden=!el('show').checked;
 el('meta').textContent=w+' × '+h+'　分析 '+c.seconds+' 秒　'+(c.rate?'原片标称峰值 '+(c.amp*w/1920).toFixed(3)+' px　容许半径 '+r.toFixed(1)+' px':'对照组，无周期性注入');
 plot.setAttribute('viewBox','0 0 '+w+' '+h);
 let shapes=c.rate?'<g stroke="#45fff2" fill="none" stroke-width="2.5"><circle cx="'+x+'" cy="'+y+'" r="'+r+'" stroke-dasharray="5 4"/><path d="M'+(x-10)+' '+y+'h20 M'+x+' '+(y-10)+'v20"/></g>':'';
 table('detail',['方法','首选点 (x, y)','次/分','原片误差','结果'],methods.map(([k,l])=>{
   const p=c[k][0];if(!p)return [l,'—','—','—','未报点'];
   if(k==='v9')shapes+='<circle cx="'+p.x+'" cy="'+p.y+'" r="14" fill="none" stroke="#ffad35" stroke-width="3"/>';
   if(k==='v10')shapes+='<rect x="'+(p.x-9)+'" y="'+(p.y-9)+'" width="18" height="18" fill="none" stroke="#ff609f" stroke-width="3"/>';
   const err=Math.hypot(x-p.x,y-p.y);return [l,p.x.toFixed(1)+', '+p.y.toFixed(1),p.bpm,c.rate?err.toFixed(1)+' px':'—',!c.rate?'出点':err<=r&&Math.abs(c.rate-p.bpm)<=6?'命中':'偏离'];
 }));
 plot.innerHTML=shapes;
}
el('trial').onchange=el('clip').onchange=el('show').onchange=draw;
el('next').onclick=()=>{let i=el('trial').selectedIndex+1;if(i===clips[0].cases.length){i=0;el('clip').selectedIndex=(el('clip').selectedIndex+1)%clips.length}el('trial').selectedIndex=i;draw()};
draw();
</script></html>"""
if __name__=='__main__':build()
