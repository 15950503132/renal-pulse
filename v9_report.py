"""Portable numeric report. No source images, video or local paths."""
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'v9_results'
def read(f):return json.loads((OUT/f).read_text(encoding='utf8'))
def table(fields,rows):
    return '<div class="wrap"><table><tr>'+''.join('<th>'+s+'</th>' for s in fields.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{s}</td>' for s in row)+'</tr>' for row in rows)+'</table></div>'

def build():
    a=read('reference.json')
    rows=read('scores.json')
    stats=read('summary.json')
    data=read('blind.json')
    guided=read('guided.json')
    values=[]
    for idx,label in [(0,'V8 保守融合'),(1,'V9 关闭周期筛选'),(2,'V9 相干盲检'),(5,'V8 无点时尝试 V9')]:
        z=stats['all'][idx]
        values.append([label,z['hit'],stats['weak'][idx]['hit'],z['extra'],z['controls'],z['error']])
    comparison=[]
    for key,shift,title in [('baseline',0,'V6.1 同频参考'),('guided',0,'V9 同频参考'),('guided',-4,'V9 参考偏低 4 次/分'),('guided',4,'V9 参考偏高 4 次/分'),('union',0,'V6.1 无点时补用 V9')]:
        z=[v for v in a if v['method']==key and v['delta']==shift]
        pos=[s for s in z if s['amp']]
        neg=[s for s in z if not s['amp']]
        comparison.append([title,sum(s['hit'] for s in pos),sum(s['hit'] for s in pos if s['amp']<1),
             sum(s['count']>0 and not s['hit'] for s in pos),sum(s['count']>0 for s in neg) if neg else '—'])
    panels=''
    for n in ('curve_B3','curve_B2','curve_A1','curve_C4'):
        gold=read(n+'.json')['curve']
        s=guided[n]['guided'][0]
        line=s['line']
        r=next(q for q in rows if q['method']=='guided' and q['name']==n)
        def xy(pt):return [(x+.5)*3-.5 for x in pt]
        def poly(pts,color):
            text=' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)
            return f'<polyline points="{text}" stroke="{color}" stroke-width="6" fill="none"/>'
        x,y=xy([s['x'],s['y']])
        track=[xy(p) for p in line['points']]
        points=gold+track+[[x,y]]
        xx,yy=zip(*points)
        size=max(320,max(xx)-min(xx)+60,max(yy)-min(yy)+60)
        bounds=f'{(max(xx)+min(xx)-size)/2} {(max(yy)+min(yy)-size*.72)/2} {size} {size*.72}'
        if max(yy)-min(yy)+50>size*.72:bounds=f'{min(xx)-30} {min(yy)-30} {size} {size}'
        panels+=f"""<article><b>{n}　{r['amp']} px　{'联合命中' if r['line_hit'] else '未通过联合判据'}</b>
        <svg viewBox="{bounds}">{poly(gold,'#4adabd')}{poly(track,'#ffbe52')}<circle cx="{x}" cy="{y}" r="8" fill="white"/></svg>
        中心误差 {r['error']:.1f} px　·　轴向误差 {r['axis_error_deg']:.1f}°　·　覆盖 {r['coverage']:.0%}</article>"""
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V9 周期运动与走向复核</title><style>
body{{margin:auto;background:#eef3f7;color:#132e42;font:16px/1.8 system-ui,sans-serif;max-width:1080px;padding:2vw}}
section,header{{padding:clamp(15px,3vw,32px);margin-bottom:20px;background:white;border-radius:12px}}header,svg{{background:#102c40;color:#effbff}}header b{{color:#77e1c6}}h1,h2{{line-height:1.3}}.wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}}td,th{{padding:10px;border-bottom:1px solid #dce9eb}}td:first-child,th:first-child{{text-align:left}}th{{background:#e0f0f0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(380px,100%),1fr));gap:18px}}svg{{display:block;width:100%;height:240px;border-radius:8px;margin:8px 0}}article{{font-size:14px}}a{{color:#00796e}}</style>
<header><b>RENAL PULSE　/　V9　·　离线研究</b><h1>相干累积能否找出微弱搏动及其走向？</h1>
<p>在 18 组亚像素位移模拟中，V9 盲检命中 2 组，给定注入频率后命中 8 组。同条件下 V6.1 命中 9 组。现有证据不足以用 V9 替换旧算法。真实肾动脉定位尚未验证，禁止用于指导手术。</p></header>
<section><h2>01　首选点定位</h2><p>40 组既有高清输入全部复跑，与 V8 保存结果一致。另用其中三段原手术背景生成 15 组曲线运动。共 50 组注入、5 组零注入。人工位移的已知中心距首选点 ≤60 个 1080p 像素且频差 ≤6 次/分记为命中。</p>
{table('盲检方法|命中 / 50|亚像素命中 / 18|出点未命中|零注入出点 / 5|命中误差中位数 px',values)}
<p>亚像素指人工位移峰值小于 1 个源像素。盲检增加了大量偏离注入位置的候选。关闭周期筛选的对照仍有同频局部相位测量。中位误差仅统计命中组，零注入画面可能存在自然运动。</p></section>
<section><h2>02　给定参考频率后的公平比较</h2>
{table('方法|命中 / 50|亚像素命中 / 18|出点未命中|零注入出点 / 16',comparison)}
<p>V9 以参考频率筛选实测频谱峰。参考值为已知模拟频率。对每个零注入背景重放对应的所有模拟频率，共 16 次，来自 5 段录像。±4 对照仅在注入组运行。组合方法在旧算法完全无候选时补用 V9，新增一次命中，同时增加一次零注入出点。</p></section>
<section><h2>03　连续走向与失败案例</h2><p>15 组曲线实验中，盲检有 3 组通过中心和走向联合判据，已知频率时有 5 组通过。除要求首选点命中，还要求方向误差 ≤20°、预测折线采样点到注入曲线的距离中位数 ≤30 像素、至少一半参考曲线在预测线 30 像素以内。</p>
<p>下图采用已知频率结果。绿色为模拟曲线，橙色为运动走向，白点为首选中心。各图独立缩放。方向接近时，整条线仍可能发生平移。</p><div class="grid">{panels}</div></section>
<section><h2>04　真实视频的证据边界</h2><p>9 段肾手术原片的 128 个重叠窗中有 40 窗通过运动检查，31 窗有候选，20 窗首选点产生了运动折线。没有同步心率或经过可靠配准的隐藏血管标注。线条表示组织运动在图像上的分布，不能确定血管类型、深度或真实走向。</p>
<p>22 个非肾手术可见动脉对照中 4 个可分析，3 个出点，首选点均在标注外。两个延迟标注片段均未通过运动检查，之前的 95 个标注区特征点也无法可靠回推。当前可计算隐藏肾动脉定位精度的病例数为 0。</p>
<p><a href="scores.csv">逐组评分</a>　<a href="reference.json">同频对照</a>　<a href="../V9_RESEARCH.md">复现说明</a>　<a href="detector.json">算法指纹与判据</a></p></section></html>"""
    (OUT/'index.html').write_text(page,encoding='utf8')
if __name__=='__main__':build()
