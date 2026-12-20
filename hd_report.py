"""Portable HD review with matched full-frame snapshots."""
import csv
from fractions import Fraction
import json
from pathlib import Path
from hd_run import ROOT,HERE,LABELS


def load(f):return json.loads(f.read_text(encoding='utf8'))


def build(out=ROOT):
    out=Path(out)
    docs=[load(f) for f in out.glob('*/hd.json')]
    if not docs:raise ValueError('无已完成的高清片段')
    docs.sort(key=lambda d:(not d['name'].startswith('pfMl'),d['name']))
    cards=[]
    rows=[]
    paired=all(d['group']=='ATLAS' for d in docs)
    for d in docs:
        name=d['name']
        windows=[]
        rate=float(Fraction(d['rate']))
        matched=d['group']=='ATLAS'
        old=load(HERE/'v4_results'/name/'v4.json')['windows'] if matched else []
        if matched and len(old)!=len(d['windows']):raise ValueError('归档窗口数不一致')
        for i,r in enumerate(d['windows']):
            if matched and abs(old[i]['source_s']-r['source_s'])>1/rate:raise ValueError('时间窗错位')
            prev=old[i]['status'] if matched else None
            frame=r['frame']
            for path in ('review.mp4',f'raw_{frame}.jpg',f'marked_{frame}.jpg'):
                if not (out/name/path).is_file():raise FileNotFoundError(path)
            label=LABELS[r['status']]
            if r['seconds']:label=f"{r['seconds']} 秒 · "+label
            windows.append(dict(frame=frame,t=r['t'],stamp=r['source_s'],label=label,old=LABELS.get(prev,'—'),
                                tracks=r['tracks'],mask=f"{r['detail']['mask_fraction']:.1%}",
                                peaks=' / '.join(str(s['bpm']) for s in r['spots']) or '—'))
            rows.append([name,d['rate'],frame,r['source_s'],prev,r['status'],r['seconds'],r['tracks'],
                         r['detail']['mask_fraction'],len(r['spots'])])
        label=d['source']
        if matched:
            label=('半结肠切除' if name.startswith('pfMl') else '食管切除')+' · '+name
        w,h=d['size']
        if d['group']=='合成测试':label=f'合成测试 · {w}×{h} · 78 次/分'
        detail=''
        if d.get('geometry'):
            detail=f"低分辨率配准 {d['dis_size'][0]} × {d['dis_size'][1]}，{d['pairs']} 对相邻帧中 {d['warped_pairs']} 对触发大位移预配准。原图卷积区域（左、上、右、下）为 {d['phase_rect_xyxy']}，含周边留量。"
        cards.append(dict(name=name,title=label,windows=windows,geometry=d.get('geometry',False),
                     meta=f"{w} × {h}　{rate:.3f} fps　{d['frames']} 帧　原片起点 {d['start']:.3f} 秒　参考心率 {d['hr'] or '未提供'}",
                     details=detail+f"原图复 Morlet 波长 {'、'.join(map(str,d['phase_waves']))} px，卷积步长 {d['phase_stride']} px，运动网格 {d['grid'][1]} × {d['grid'][0]}。搜索区域 {d['roi']}。"))
    with (out/'windows.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['name','fps','frame','source_s','v4','hd','seconds','tracks','excluded_fraction','spots'])
        writer.writerows(rows)
    passed=lambda x: x in ('quiet','candidate')
    summary=f"{len(cards)} 段　{sum(d['frames'] for d in docs)} 帧　高清通过 {sum(passed(r[5]) for r in rows)} / {len(rows)} 窗　{sum(r[-1]>0 for r in rows)} 窗出圈"
    note=''
    if paired:
        note=f"这批 ATLAS 胃肠外科片段只用于工程测试。V4 在同一时间范围通过 {sum(passed(r[4]) for r in rows)} 窗。两版的采样、滤波和追踪也有差异，不能仅归因于分辨率。"
    if any(d['group']=='合成测试' for d in docs):
        parts=[]
        for group in ['ATLAS','合成测试']:
            rr=[r for d in docs if d['group']==group for r in d['windows']]
            parts.append(f"{group}　通过 {sum(passed(r['status']) for r in rr)} / {len(rr)} 窗，{sum(bool(r['spots']) for r in rr)} 窗出圈")
        summary='　｜　'.join(parts)
        note='ATLAS 为胃肠外科录像，框选区域仅用于工程测试。合成测试为人工纹理和已知位移。没有原生高清肾门录像或隐藏动脉真值。V4 归档使用全画面，不能与局部结果直接比较检出率。'
    controls=''
    if (out/'controls.json').exists():
        data=load(out/'controls.json')
        controls='<section><h2>独立展示 · 人工微动对照</h2><p>在同一张 1080p 手术静帧上模拟镜头平移，叠加每分钟 78 次的局部位移。按中心误差 ≤60 个原图像素、频差 ≤6 次/分统计命中。未输入参考心率。</p>'
        for x in data:
            result='命中' if x['hit'] else ('未命中' if x['amplitude'] else LABELS[x['status']])
            detail='，'.join(f'误差 {e:.1f} px，频率 {b:.0f} 次/分' for e,b in x['peaks'])
            controls+=f"<p>{x['amplitude']} px　{result}　{detail}</p>"
        controls+='<a href="controls.json">对照数据</a></section>'
    page=PAGE.replace('@summary',summary).replace('@note',note).replace('@controls',controls)
    page=page.replace('@clips',json.dumps(cards,ensure_ascii=False).replace('<',r'\u003c'))
    (out/'index.html').write_text(page,encoding='utf8')


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V5 高清画面复核</title>
<style>
*{box-sizing:border-box}body{background:#ecf1f3;color:#193949;font:15px/1.7 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1270px;margin:auto;padding:18px}section,header{padding:22px 28px;background:white;border-radius:12px;margin:14px 0}
header{background:#123846;color:white}header p{color:#ffdf9d}h1,h2,p{margin:0 0 9px}h1{font-size:26px}h2{font-size:20px}
a{color:#046666;text-underline-offset:3px}strong{color:#9eebda;font-size:18px}
video,img{width:100%;display:block}video{max-height:68vh;background:#111;border-radius:5px}
#canvas{position:relative}#cover{position:absolute;inset:0;clip-path:inset(0 0 0 50%)}
#bar{position:absolute;left:50%;width:2px;top:0;bottom:0;background:white}
input{display:block;width:100%;accent-color:#08746c;margin:14px 0}
.flex{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:10px 0}.push{margin-right:auto}
select,button{font:inherit;background:white;border:1px solid #b7c9cc;color:#124757;border-radius:6px;padding:5px 11px;max-width:100%;cursor:pointer}
table{width:100%;border-collapse:collapse;text-align:left;white-space:nowrap}th,td{border-bottom:1px solid #dce6e8;padding:9px}
th{background:#edf3f5}tbody tr{cursor:pointer}tr.active,tbody tr:hover{background:#fff0d1}.scroll{overflow:auto}
@media(max-width:680px){main{padding:6px}header,section{padding:14px}}
</style><main><header><h1>V5　高清组织运动复核</h1><strong>@summary</strong>
<p>仅供离线研究。黄圈表示局部周期运动，不能确认或排除动脉，不可用于手术决策。</p></header>
<section><div class="flex"><select id="pick" class="push" aria-label="片段"></select><a id="mp4">打开高清录像</a>
<a id="json">本片数据</a><a href="windows.csv">全部窗口 CSV</a></div>
<div id="geometry" hidden><a id="png">无损标记图 PNG</a>　<a id="lines" download>逐帧轮廓 JSONL.GZ</a>　<a id="pulse">搏动轨迹 CSV</a>
<p>青框为手动选区，粉线为模型预测轮廓，粉色填充为实际排除区。轮廓已映射至原图坐标，器械模型的输入为 256 × 144。</p></div>
<p id="meta"></p><video id="film" controls muted playsinline preload="metadata"></video>
<p>点击下方时间窗，查看对应中心帧的原图和标记。粉色为预测器械排除区。未通过检查的窗口不能解读为无搏动。</p>
<div class="scroll"><table><thead><tr><th>原片秒数</th><th>V5 高清</th><th>V4 归档</th><th>轨迹</th><th>排除占比</th><th>频率 / 分</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section><h2 id="stamp"></h2><div class="flex"><a id="rawLink" class="push" target="_blank">左侧 · 打开原图</a><a id="markLink" target="_blank">右侧 · 打开标记图</a></div>
<div id="canvas"><img id="original" alt="原始画面"><img id="cover" alt="预测标记"><div id="bar"></div></div>
<input id="slider" type="range" min="0" max="100" value="50" aria-label="拖动对比原图与器械排除"><p>拖动滑块对照同一帧。中心静帧保留源尺寸，以 JPEG 保存。</p></section>
@controls<section><h2>处理方式与限制</h2><p id="details"></p>
<p>小波在原尺寸灰度帧上卷积，粗配准使用宽 320 像素的图像，器械模型输入为 256 × 144。每个原始帧都参与相邻帧跟踪或边缘回放。仅轨迹信号在低通后按 20 Hz 做频谱评分。边缘没有完整分析窗时只显示器械区域。</p>
<p>@note</p></section></main><script>
const clips=@clips;
const by=x=>document.getElementById(x),pick=by('pick'),film=by('film'),rows=by('rows');
let clip;
function inspect(i){
 const r=clip.windows[i],base=clip.name+'/';
 by('png').href=base+'overlay_'+r.frame+'.png';
 by('stamp').textContent='中心帧对照　·　原片 '+r.stamp.toFixed(3)+' 秒';
 by('original').src=by('rawLink').href=base+'raw_'+r.frame+'.jpg';
 by('cover').src=by('markLink').href=base+'marked_'+r.frame+'.jpg';
 Array.from(rows.rows).forEach((row,k)=>row.classList.toggle('active',k===i));
 if(film.readyState>=1)film.currentTime=r.t;
}
function selectClip(){
 clip=clips[Number(pick.value)];
 by('geometry').hidden=!clip.geometry;
 by('lines').href=clip.name+'/contours.jsonl.gz';by('pulse').href=clip.name+'/pulse.csv';
 by('meta').textContent=clip.meta;by('details').textContent=clip.details;
 film.src=by('mp4').href=clip.name+'/review.mp4';by('json').href=clip.name+'/hd.json';
 rows.replaceChildren();
 clip.windows.forEach((r,i)=>{
  const row=rows.insertRow(),b=document.createElement('button');
  row.insertCell().appendChild(b);b.textContent=r.stamp.toFixed(3);row.onclick=()=>inspect(i);
  [r.label,r.old,r.tracks,r.mask,r.peaks].forEach(t=>row.insertCell().textContent=t);
 });
 film.onloadedmetadata=()=>inspect(0);inspect(0);
}
by('slider').oninput=e=>{let pos=e.target.value+'%';by('bar').style.left=pos;by('cover').style.clipPath='inset(0 0 0 '+pos+')';};
clips.forEach((c,i)=>pick.add(new Option(c.title,i)));pick.onchange=selectClip;selectClip();
</script></html>"""


if __name__=='__main__':build()
