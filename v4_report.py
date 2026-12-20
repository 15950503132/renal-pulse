"""Offline V4 clip review and paired comparison. No network or server required."""
import csv
import json
import os
import hashlib
from collections import Counter
from html import escape
from pathlib import Path
from v4_run import HERE,BASE,OUT,STATUS,CLIPS


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def usable(r):
    return r['status'] in ('quiet','candidate')


def table(head,rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in head)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)
            +'</tr>' for row in rows)+'</tbody></table></div>')


def controls(folder):
    if not (folder/'controls.json').exists():
        return ''
    data=load(folder/'controls.json')
    rows=[]
    for key,label in [('stress','大幅镜头运动'),('texture','公开手术静帧')]:
        pos=[r for r in data if r['group']==key and r['amp']]
        neg=[r for r in data if r['group']==key and not r['amp']]
        for method,title in [('v3','V3'),('unmasked','V4 无器械排除'),('v4','V4')]:
            rows.append([label,title,f"{sum(r[method]['hit'] for r in pos)} / {len(pos)}",
                         sum(not usable(r[method]) for r in pos),
                         f"{sum(r[method]['n']>0 for r in neg)} / {len(neg)}",
                         sum(not usable(r[method]) for r in neg)])
    misses=[[r['name'],r['amp'],'是' if r['center_masked'] else '否',
             f"{r['nearby_mask_fraction']:.0%}",r['v4']['distance'] if r['v4']['n'] else '无圈']
             for r in data if r['group']=='texture' and r['unmasked']['hit'] and not r['v4']['hit']]
    return """<section><h2>人工信号恢复测试</h2>
    <p>大幅镜头运动组在四组合成纹理上叠加非刚性形变与平移，注入 0.55 和 1.15 px 的局部运动，频率为每分钟 60、78、96、120 次。静帧组对七张手术图像做模拟形变，注入 0.35 和 1 px，每分钟 78 次。每种背景另设零振幅对照。</p>
    <p>命中要求中心误差 ≤20 px 且频率误差 ≤6 次/分。分母包含弃判。定位以 640 像素宽画面中的标称中心为准。人工形变无法模拟真实深度、组织传导和遮挡。</p>""" + table(
        ['输入','方法','注入命中','注入弃判','零振幅出圈','零振幅弃判'],rows)+"""
    <h3>开启器械排除后丢失的命中</h3>
    <p>中心及周边覆盖率取注入视频第 60 帧（从 0 计），周边为 7 × 7 个网格。即使中心未被遮挡，排除附近轨迹也可能改变运动估计和评分。</p>""" +table(
        ['纹理来源','振幅 px','中心在排除区','周边覆盖率','中心误差 px'],misses)+"""
    <p><a href="controls.csv">下载全部对照记录</a>　<a href="stress.mp4">播放 0.55 px 合成压力测试</a></p></section>"""


def build(out=OUT):
    out=Path(out).resolve()
    docs=[load(f) for f in out.glob('*/v4.json')]
    if not docs:
        raise ValueError('找不到已完成的 V4 片段')
    if len({d['model'] for d in docs})!=1:
        raise ValueError('不能合并不同器械权重的结果')
    docs.sort(key=lambda d:(d['name']!='robot_fat',d['group']=='ATLAS',d['start']))
    def link(p):
        if not p.is_file():
            raise FileNotFoundError(p)
        try:
            return Path(os.path.relpath(p,out)).as_posix()
        except ValueError:
            return p.as_uri()
    titles={n:t for n,_,_,_,t in CLIPS}
    rows=[r for d in docs for r in d['windows']]
    paired=all('v3' in r for r in rows)
    if not paired and any('v3' in r for r in rows):
        raise ValueError('单片和批量报告应分别生成')
    methods=[('v2','V2 光流 + VIP20K'),('v3','V3 局部相位')] if paired else []
    methods.extend([('unmasked','V4 关闭器械排除'),('v4','V4 开启器械排除')])
    def item(r,key):
        return r if key=='v4' else r[key]
    def summary(k,title):
        valid=[item(r,k) for r in rows if usable(item(r,k))]
        return [title,sum(x['seconds']==6 for x in valid),sum(x['seconds']==4 for x in valid),
                f'{len(valid)} / {len(rows)}',f'{len(valid)/len(rows):.1%}',sum(bool(item(r,k)['spots']) for r in rows)]
    main=table(['方法','6 秒','4 秒探索','通过 / 总窗','通过率','出圈窗'],[summary(*m) for m in methods])
    if paired:
        groups=[]
        for group in dict.fromkeys(d['group'] for d in docs):
            sub=[d for d in docs if d['group']==group]
            rr=[r for d in sub for r in d['windows']]
            groups.append([group,len(sub),len(rr)]+[sum(usable(item(r,k)) for r in rr) for k,_ in methods])
        main+='<h3>各组通过窗口数</h3>'+table(['来源','片段','窗口','V2','V3','V4 关闭排除','V4 开启排除'],groups)
        gains=sum(usable(r) and not usable(r['v3']) for r in rows)
        losses=sum(not usable(r) and usable(r['v3']) for r in rows)
        main+=f'<p>逐窗配对后，V4 相对 V3 新增通过 {gains} 窗，另有 {losses} 窗从通过转为弃判。V2 和 V3 取相同片段的归档结果。ATLAS 片段用于测试复杂运动。</p>'
    rejected=Counter(STATUS[r['status']] for r in rows if not usable(r))
    if rejected:
        main+='<p>V4 弃判原因包括'+'、'.join(f'{k} {v} 窗' for k,v in rejected.most_common())+'。</p>'
    extra=''
    if paired:
        annotated=[r['mask_counts'] for r in rows if 'mask_counts' in r]
        if annotated and hashlib.sha256((BASE/'best.pt').read_bytes()).hexdigest()==docs[0]['model']:
            test=load(BASE/'test.json')
            a,b,c=map(sum,zip(*annotated))
            extra=f"""<section><h2>器械排除的局限</h2>
            <p>在 ATLAS 留出的 9 个视频共 432 帧上，器械分割的像素 Dice 为 {test['dice']:.3f}，精确率 {test['precision']:.1%}，召回率 {test['recall']:.1%}。本批另有 {len(annotated)} 张可配对中心帧，原始预测的 Dice 为 {2*a/(b+c):.3f}。视频内的粉色区域还经过时序筛选和扩张。</p>
            <p>模型可能漏掉器械，也可能排除正常组织或界面文字。这些分数只评价器械分割，无法衡量动脉定位。</p>"""
            if any(r.get('audit')==[False,True,True] for r in rows):
                extra+=f"""<p>历史误圈复查中，V4 覆盖了两个器械圈心，未覆盖肠系膜圈心。V3 最终版已因多区域同频弃判该窗，无法据此推断误报率下降。</p>
                <a href="{link(HERE/'phase_results/candidate.png')}">历史三圈</a>　<a href="Vbcmx6eCqko_clip_0004/sample.jpg">V4 同一时刻</a>"""
            extra+='</section>'
        extra+=controls(out)+f"""<section><h2>数据与复现</h2><p>公开手术视频由
        <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12002879/">Alotibi 等（CC BY-NC 4.0）</a>和
        <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12974973/">Langbo 等（CC BY 4.0）</a>提供。
        已截取、缩放、移除音频并叠加研究标记。仅作本地非商业研究。</p>
        <a href="{link(HERE/'public_eval/index.html')}">公开素材及来源</a>　<a href="https://github.com/TimJaspers0801/ATLAS">ATLAS 标注</a>　<a href="{link(HERE/'README.md')}">实验说明</a></section>"""
    clips=[]
    with (out/'windows.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['group','clip','source_s','time_s','mask_fraction']+
                        [k+'_'+c for k,_ in methods for c in ('status','seconds','tracks','spots')])
        for d in docs:
            name=d['name']
            files={'V4':link(out/name/'review.mp4')}
            if paired:
                public=d['group']=='公开肾切除'
                folder=HERE/('public_eval' if public else 'phase_review')/name
                files['V3']=link(folder/'phase.mp4')
                files['V2']=link((folder/'flow' if public else HERE/'fusion_results'/name)/'review.mp4')
            data=[]
            for r in d['windows']:
                mask=r['detail']['masked_fraction']
                line=[d['group'],name,r['source_s'],r['t'],mask]
                cells=[]
                for k,_ in methods:
                    x=item(r,k)
                    n=len(x['spots']) if k=='v4' else x['spots']
                    line.extend([x['status'],x['seconds'],x['tracks'],n])
                    cells.append((str(x['seconds'])+' 秒 · ' if usable(x) else '')+STATUS[x['status']]+(f' × {n}' if n else ''))
                writer.writerow(line)
                data.append(dict(t=r['t'],source=r['source_s'],cells=cells,mask=f'{mask:.1%}',tracks=r['tracks'],
                                 valid=usable(r),peaks=[s['bpm'] for s in r['spots']]))
            label=titles.get(name,name if paired else d['source'])
            clips.append(dict(title=d['group']+' · '+label,files=files,rows=data,
                              info=f"{name}　原片起点 {d['start']:.2f} 秒　参考心率 {d['hr'] or '未提供'}　搜索区域 {d['roi']}",
                              detail=link(out/name/'v4.json')))
    payload=json.dumps(dict(clips=clips,methods=[t for _,t in methods]),ensure_ascii=False).replace('<',r'\u003c')
    stats=[(len(docs),'片段'),(sum(d['frames'] for d in docs),'分析帧'),(f'{sum(map(usable,rows))} / {len(rows)}','V4 通过窗口'),
           (sum(bool(r['spots']) for r in rows),'V4 出圈窗口')]
    cards=''.join(f'<div><strong>{n}</strong>{s}</div>' for n,s in stats)
    html=PAGE.replace('@cards',cards).replace('@main',main).replace('@extra',extra).replace('@data',payload)
    (out/'index.html').write_text(html,encoding='utf8')


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>组织周期运动复核 · V4</title>
<style>
*{box-sizing:border-box}body{background:#eef3f5;color:#153543;margin:0;font:15px/1.7 "Microsoft YaHei",sans-serif}
main{max-width:1170px;padding:22px;margin:auto}section,header{padding:24px 30px;background:white;margin:16px 0;border-radius:14px}
header{background:#113745;color:white}h1,h2,h3,p{margin:0 0 12px}h3{margin-top:21px}h1{font-size:29px}
small{letter-spacing:2px;color:#92e5d5}a{color:#006e74;text-underline-offset:4px}p{max-width:95ch}header p{color:#ffdb99}
#cards{display:grid;grid-template-columns:repeat(4,1fr);margin-top:20px;color:#b9d6dd;gap:12px}
strong{display:block;font-size:28px;line-height:1.25;color:white;font-weight:600;font-variant-numeric:tabular-nums}
.scroll{overflow:auto;margin:10px 0 18px}table{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:10px 14px;border-bottom:1px solid #e2e9eb}th{background:#eaf1f4;color:#385766;font-size:14px}
select,button{font:inherit;border:1px solid #b6c9ce;border-radius:7px;background:white;padding:6px 13px;color:#143b48;cursor:pointer;max-width:100%}
button:hover,button.sel{background:#075c60;color:white}video{display:block;width:100%;max-height:510px;background:#101d22;border-radius:7px}
.flex{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:10px 0}.flex select{margin-right:auto}
#info,#note{color:#4f6d78;overflow-wrap:anywhere;font-size:14px}#grid tr{cursor:pointer}#grid tr:hover,#grid tr.now{background:#fff0cf}
#grid button{padding:2px 9px}#grid .ok{color:#006d61;font-weight:600}#grid{max-height:335px}#grid th{position:sticky;top:0}
@media(max-width:720px){main{padding:6px}header,section{padding:15px}#cards{grid-template-columns:repeat(2,1fr)}td,th{padding:8px}h1{font-size:24px}}
</style><main><header><small>V4　/　离线研究</small><h1>组织周期运动复核</h1>
<p>黄圈仅代表局部周期运动。无圈不能排除动脉。尚未使用隐藏动脉位置真值验证，不可用于手术决策。</p>
<div id="cards">@cards</div></header>
<section><h2>逐窗回放</h2>
<div class="flex"><select id="clip" aria-label="片段"></select><div class="flex" id="methods"></div></div>
<p id="info"></p><video id="film" controls muted playsinline preload="metadata"></video>
<div class="flex"><span id="note"></span><a id="detail">本片数据</a> <a href="windows.csv">全部窗口 CSV</a></div>
<div class="scroll" id="grid"><table><thead id="head"></thead><tbody id="body"></tbody></table></div>
<p>点选行跳转到原片对应时间。切换版本时保留进度。粉色为 V4 预测的器械排除区，占比按整个 6 秒窗计算。关闭排除仅提供逐窗统计。</p></section>
<section><h2>通过质量检查的窗口</h2>@main
<p>每 2 秒取一个 6 秒窗，必要时退回中间 4 秒。通过包含无候选和有候选两种情况，不包括弃判。窗口相互重叠，不能当作独立病例。通过率衡量算法可分析的范围，不能推算动脉检出率。</p></section>
@extra</main>
<script>
const data=@data;
const id=x=>document.getElementById(x),film=id('film'),pick=id('clip');
let clip,version;
data.clips.forEach((c,i)=>pick.add(new Option(c.title,i)));
function cell(row,tag,text){
 const e=document.createElement(tag);e.textContent=text;row.appendChild(e);return e;
}
const head=id('head').insertRow();
['原片秒数',...data.methods,'V4 轨迹','排除区占比','周期频率 / 分'].forEach(x=>cell(head,'th',x));
function show(k,t=0){
 version=k;
 const play=!film.paused;
 film.onloadedmetadata=()=>{film.currentTime=Math.min(t,film.duration);if(play)film.play().catch(()=>{});};
 film.src=clip.files[k];
 for(const b of id('methods').children)b.classList.toggle('sel',b.textContent===k);
 id('note').textContent=k+' 回放　·　'+clip.rows.filter(r=>r.valid).length+' / '+clip.rows.length+' 窗通过 V4 检查';
}
function update(){
 clip=data.clips[Number(pick.value)];id('methods').replaceChildren();id('body').replaceChildren();
 id('info').textContent=clip.info;id('detail').href=clip.detail;
 for(const k of Object.keys(clip.files)){
  const b=cell(id('methods'),'button',k);b.onclick=()=>show(k,film.currentTime);
 }
 for(const r of clip.rows){
  const row=id('body').insertRow();cell(cell(row,'td',''),'button',r.source.toFixed(2));
  row.onclick=()=>{film.currentTime=r.t;};
  r.cells.forEach((x,i)=>{const c=cell(row,'td',x);if(i===r.cells.length-1&&r.valid)c.className='ok';});
  [r.tracks,r.mask,r.peaks.join(' / ')||'—'].forEach(x=>cell(row,'td',x));
 }
 show('V4',clip.rows[0].t);
}
film.ontimeupdate=()=>{if(clip)clip.rows.forEach((r,i)=>id('body').rows[i].classList.toggle('now',
  film.currentTime>=r.t-1&&film.currentTime<r.t+1));};
pick.onchange=update;update();
</script></html>"""


if __name__=='__main__':
    build()
