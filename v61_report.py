import csv
import statistics
from v6_benchmark import *
from v61 import merge


def fusion():
    rows=load(OUT/'comparison.json')
    for key in 'ABC':
        doc=load((STUDY if key=='C' else ROOT)/key/'source.json')
        for code,hr,amp in trials(key):
            case=key+code
            folder=OUT/case
            v5=load(folder/'fov.json')
            items=[r for r in rows if r['case']==case and r['method'] in ['blind','reference','wrong']]
            for r in items:
                ref=r['reference']
                filename=r['method']+(str(ref) if ref else '')
                new=load(folder/(filename+'.json'))
                final=merge(v5,new,ref,np.float32([3,3]))
                result,_=evaluate(key,code,hr,amp,doc,final)
                result.update(method='fusion_'+r['method'],reference=ref)
                rows.append(result)
                save(folder/('fusion_'+filename+'.json'),final)
    return rows

TITLES=dict(zip(MODES,NAMES))
TITLES.update(fusion_blind='V6.1 融合盲检',fusion_reference='V6.1 给定频率',fusion_wrong='V6.1 错频对照')


def summarize(rows,group):
    lines=''
    for key,method in TITLES.items():
        subset=[r for r in rows if r['key'] in group and r['method']==key]
        pos=[r for r in subset if r['amplitude']]
        neg=[r for r in subset if not r['amplitude']]
        hits=[r for r in pos if r['hit']]
        med=f"{statistics.median(r['selected']['error'] for r in hits):.2f}" if hits else '—'
        counts=[sum(r['hit'] for r in pos if r['amplitude']==a) for a in AMPS]
        control=f"{sum(r['count']>0 for r in neg)} / {len(neg)}" if neg else '—'
        cells=[method,*counts,f'{len(hits)} / {len(pos)}',med,sum(r['extra'] for r in pos),control]
        print(group,*cells)
        lines+='<tr>'+''.join(f'<td>{x}</td>' for x in cells)+'</tr>'
    return '<div class="scroll"><table><tr>'+''.join('<th>'+h+'</th>' for h in [
        '方法','0.75 px','2.25 px','5 px','总命中','中位误差 px','多余候选','零注入出圈'])+'</tr>'+lines+'</table></div>'


def build():
    freeze()
    rows=fusion()
    save(OUT/'all.json',rows)
    with (OUT/'all.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['case','method','ref','amplitude','frequency','outcome','total_spots','unmatched','injected_x','injected_y','x','y','measured_rate','error_px','trajectory_median','p95','all_candidates'])
        for r in rows:
            p=r['selected'] or {}
            writer.writerow([r[k] for k in ['case','method','reference','amplitude','frequency','state','count','extra']]+
                            (r['target'] or [None,None])+[p.get(k) for k in ['x','y','bpm','error','median','p95']]+
                            [json.dumps(r['candidates'])])
    doc=PAGE.replace('@original',summarize(rows,'AB')).replace('@challenge',summarize(rows,'C')).replace('@total',summarize(rows,'ABC'))
    (OUT/'index.html').write_text(doc,encoding='utf8')


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V6 • 运动信号复核</title><style>
*{box-sizing:border-box}body{font:15px/1.8 "Microsoft YaHei",sans-serif;color:#123948;background:#eaf1f3;margin:0}main{padding:16px;max-width:1210px;margin:auto}
header,section{padding:22px 28px;margin:12px 0;background:white;border-radius:12px}header{background:#0c2130;color:white}header p{color:#ffdfad}
h1,h2,p{margin:0 0 10px}a{color:#006c72}video{width:100%;max-height:650px;background:#102b38}button{font:inherit;color:#0f5757;border:1px solid #89b9b6;border-radius:6px;padding:6px 14px;cursor:pointer;background:#eff7f6;margin:3px}
table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right; font-variant-numeric:tabular-nums}th,td{padding:7px 11px;border-bottom:1px solid #e0e9eb}tr:first-child{background:#eaf1f4}td:first-child,th:first-child{text-align:left}tr:nth-child(7){background:#e3f4ec}.scroll{overflow:auto;margin:10px 0 14px}summary{cursor:pointer;font-weight:bold}
</style><main><header><h1>V6 / V6.1　微弱周期运动检测</h1>
<p>以 3 段真实手术录像为背景模拟表面微动。仅供工程复核，不具备肾动脉识别或排除能力。</p></header>
<section><h2>30 秒视频对照 · V5 与 V6.1</h2>
<video id="v" src="fusion.mp4" controls playsinline muted poster="fusion_B05.jpg"></video>
<button onclick="jump(0)">00 秒　黑边对照</button><button onclick="jump(6)">06 秒　中等振幅</button>
<button onclick="jump(12)">12 秒　微弱信号</button><button onclick="jump(18)">18 秒　强信号补回</button><button onclick="jump(24)">24 秒　参考频率干扰</button>
<p>青色十字为注入位置，黄色为检测候选。上排是全景，下排是同一位置的局部放大。录像采用 25 fps 排版回放，算法使用各自原始帧率。锁相参考来自实验设定，没有同步心电。</p>
<a href="fusion.mp4">V6.1 对照录像</a>　<a href="comparison.mp4">冻结版 V6</a>　<a href="../semi_results/demo.mp4">V5 原片与注入</a>　<a href="../semi_results/index.html">V5 逐组报告</a>　<a href="all.csv">下载全部结果</a>　<a href="all.json">完整数据</a></section>
<section><h2>原始两段 · 开发集</h2>
<p>A 脾切除和 B 半结肠切除各使用 60、78、108 次/分与三档振幅的组合，每档共 6 组。V5 使用与前一轮一致的未标记输入，已逐组核对候选位置和频率。</p>@original
<h2>第三段 · 冻结版 V6 复核</h2>
<p>C 为食管切除，原片 aTSG2tm6baY 自约 155 秒起的连续 6 秒，采用 72、90、120 次/分，每档 3 组。V6 在该片检测前固定了阈值。V6.1 的融合规则是在看到本片漏检后增加的，表中 V6.1 数值属于回顾性结果。</p>@challenge
<details><summary>三段合并 · 探索性汇总</summary>@total</details>
<p>振幅列为命中数。中心帧误差不超过 60 px 且同一候选频差不超过 6 次/分判为命中。误差中位数仅统计命中组。多余候选指注入组中没有与目标配对的圈。每段只有一个零注入视频，给定频率时用 3 个参考值分别检查。错频对照循环使用同片下一档频率，仅在有注入时运行。</p></section>
<section><h2>版本差异与使用限制</h2>
<p>视野筛选取跨帧灰度中位图，剔除外围暗区并留出边缘余量。无法保证去掉亮色字幕、静态界面或全部反光。V6 在原尺寸复小波轨迹上做双尺度空间差分和时间带通，检查邻域同相性、三段相位稳定性和多区域同频。锁相分支用给定频率做正交解调，候选频率仍来自实测峰值。这里没有模拟逐搏心率波动。</p>
<p>V6.1 额外保留视野内 V5 拟合度至少 0.75、支持轨迹至少 8 条的候选；相邻候选去重。输入参考频率时要求补回的候选也在 ±6 次/分以内。参考值可能增加背景候选，建议先查看盲检结果。</p>
<p>所有幅度均指原图像素中的人工单侧峰值。每段仅一个注入点，重复使用同一背景，结果不能解释为患者层面的准确率。没有真实隐藏血管位置标注。</p>
<a href="challenge/frozen.json">冻结版参数与代码指纹</a>　<a href="comparison.csv">冻结版逐组对照</a></section></main>
<script>function jump(t){const v=document.getElementById('v');v.currentTime=t;v.play()}</script></html>"""

if __name__=='__main__':build()
