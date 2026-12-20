"""Self-contained local report, apart from the sibling video."""
import json
from detector import STATUS


def write_report(out, config, records):
    payload = json.dumps([config, records, STATUS], ensure_ascii=False)
    (out/"index.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>组织搏动 · 离线复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f5;color:#152f35;font:15px/1.6 "Microsoft Yahei",sans-serif}
main{max-width:1190px;margin:auto;padding:30px}header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:26px;margin:0}h2{font-size:17px;margin:0 0 10px}p{margin:7px 0}small,.sub{color:#49636b;font-size:13px}
.tag{color:#0b645c;font-weight:bold;letter-spacing:1px}a{color:#096d64;text-underline-offset:4px}
.note{background:#fff4d9;border-left:4px solid #efae30;padding:10px 15px;margin:18px 0;color:#614718}
.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(310px,1fr);gap:18px}
article,aside{background:white;border:1px solid #dae3e3;border-radius:14px;padding:18px;min-width:0}
video{display:block;width:100%;border-radius:7px;background:#102730;max-height:65vh}aside{max-height:660px;overflow:auto}
button{font:inherit;cursor:pointer;border:1px solid #dae5e6;border-radius:6px;background:white;color:inherit}
#list button{width:100%;display:grid;grid-template-columns:70px 1fr 30px;gap:5px;align-items:center;text-align:left;padding:10px;margin:4px 0;font-size:14px}
#list button:hover,button.active{background:#e5f5f1;border-color:#159887}#list b{text-align:center}
.dot{background:#ffc73f;border-radius:50%;width:10px;height:10px;display:inline-block;margin-right:6px}
#detail{margin-top:14px}svg{display:block;width:100%;height:74px;background:#f4f8f8;border-radius:6px;margin:8px 0}
#timeline{display:flex;gap:2px;margin:13px 0 6px}#timeline button{padding:0;flex:1;height:16px;min-width:0;border:0;border-radius:2px}
#timeline button.active{outline:2px solid #123e43;outline-offset:1px}#filter{accent-color:#0a8275}
footer{margin:18px 0} @media(max-width:830px){main{padding:12px}.grid{display:block}aside{margin-top:15px;max-height:400px}}
</style>
<main>
<header><div><div class="tag" id="type"></div><h1>组织搏动复核</h1></div>
<div><a href="windows.csv">窗口数据 CSV</a>　<a href="overlay.mp4">圈选视频</a></div></header>
<div class="note">黄圈仅表示局部周期运动，可能来自牵拉或邻近组织传导。无圈不能排除血管。仅用于离线研究，不可用于术中定位或手术决策。</div>
<div class="grid"><article>
<video controls muted playsinline src="overlay.mp4" poster="preview.png"></video>
<div id="timeline"></div>
<div class="row sub"><span>金色为候选窗，灰色为质量不足，浅绿为未达条件</span><span id="time"></span></div>
<div id="detail"></div>
</article><aside><h2 id="count"></h2><div class="row sub"><span>原片中心时间 · 点击跳转</span><label><input type="checkbox" id="filter">只看候选</label></div>
<div id="list"></div></aside></div>
<footer class="sub"><p id="meta"></p>
每窗分析 6 秒，仅在中间 2 秒显示对应圈选。首尾缺少完整窗口的帧不判读。圈旁数字为编号和运动主频（次/分），不是心率测量值。轨迹数指通过质量检查的点数，拟合度不代表动脉概率。</footer>
</main>
<script>
const [cfg,rows,statusText]=__DATA__;
const $=id=>document.getElementById(id), video=document.querySelector("video");
const hits=rows.filter(r=>r.spots.length);
$("type").textContent=cfg.synthetic?"合成数据  /  功能验证":"离线研究  /  运动分析";
$("count").textContent=hits.length+" 个候选窗 · 共 "+rows.length+" 窗";
$("meta").textContent="原片起点 "+cfg.start+" s　·　片长 "+cfg.duration+" s　·　"+(cfg.hr?"参考心率 "+cfg.hr+" ± 8 次/分":"无参考心率，搜索 45–150 次/分")+"　·　分析尺寸 "+cfg.width+" × "+cfg.height+"　·　ROI "+cfg.roi.join(", ");
let active=-2;
function select(i){
 if(active===i)return;
 active=i;
 document.querySelectorAll("button.active").forEach(b=>b.classList.remove("active"));
 document.querySelectorAll('[data-i="'+i+'"]').forEach(b=>b.classList.add("active"));
 const r=rows[i];
 if(!r){$("detail").textContent="边缘帧缺少完整时间窗，未分析。";return}
 let html='<div class="row"><strong>'+statusText[r.status]+'</strong><small>原片 '+(r.t+cfg.start-3).toFixed(2)+' – '+(r.t+cfg.start+3).toFixed(2)+' s　·　有效轨迹 '+r.tracks+'</small></div>';
 r.spots.forEach((s,j)=>{
 const m=Math.max(...s.trace.map(Math.abs),0.01);
 const pts=s.trace.map((v,k)=>(600*k/(s.trace.length-1))+","+(37-32*v/m)).join(" ");
 html+='<p><i class="dot"></i>候选 '+(j+1)+'　'+s.bpm+' 次/分　·　振幅 '+s.amplitude+' px　·　支持点 '+s.support+'</p><svg viewBox="0 0 600 74" preserveAspectRatio="none"><path d="M0 37H600 M200 0V74 M400 0V74" stroke="#ccdada"/><polyline points="'+pts+'" stroke="#098377" fill="none" stroke-width="2"/></svg><small>6 秒主方向位移（纵轴 ±'+m.toFixed(2)+' px）　·　中心 ('+s.x+', '+s.y+')　·　拟合度 '+s.fit.toFixed(2)+'</small>';
 });
 $("detail").innerHTML=html;
}
rows.forEach((r,i)=>{
 let title=(cfg.start+r.t).toFixed(2)+" s";
 for(const id of ["list","timeline"]){
 const b=document.createElement("button");b.dataset.i=i;b.title=title+" "+statusText[r.status];
 if(id==="list") b.innerHTML="<span>"+title+"</span><span>"+(r.spots.length?'<i class="dot"></i>':'')+statusText[r.status]+"</span><b>"+(r.spots.length||"–")+"</b>";
 else b.style.background=r.spots.length?"#ffc73f":r.status==="quiet"?"#abdcd3":"#cdd5d7";
 b.onclick=()=>{video.pause();video.currentTime=r.t;select(i)};
 $(id).append(b);
 }
});
$("filter").onchange=e=>Array.from($("list").children).forEach((b,i)=>b.style.display=e.target.checked&&!rows[i].spots.length?"none":"grid");
video.ontimeupdate=()=>{
 $("time").textContent="原片 "+(cfg.start+video.currentTime).toFixed(2)+" s";
 select(Math.floor((video.currentTime-2)/2));
};
video.onloadedmetadata=()=>{const r=hits[0]||rows[0];video.currentTime=r.t;select(rows.indexOf(r))};
if(video.readyState>0)video.onloadedmetadata();
</script></html>"""
