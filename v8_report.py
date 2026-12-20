from v8_inputs import OUT,INPUT,OLD,load,np,cv
from v7_report import table

def build():
    rows=load(OUT/'scores.json')
    overlap=np.array(load(OUT/'tool_overlap.json'))
    gates=load(OUT/'gate.json')
    labels=dict(base='V6.1 局部相位融合',motion='V8 单独拟合',fused='V8 拟合 + VIP20K',paired='V8 保守融合 · 原始公式',
                aligned='V8 保守融合 · 对齐像素中心',opposed='V7 双侧反向运动',radial='V8 双侧扩张 · 事后探索')
    def summary(group):
        data=[]
        for method,label in labels.items():
            cases=[r for r in rows if r['method']==method and r['name'][0] in group]
            pos=[r for r in cases if r['amp']]
            zero=[r for r in cases if not r['amp']]
            hits=[r['distance'] for r in pos if r['hit']]
            data.append([label,f'{len(hits)} / {len(pos)}',round(float(np.median(hits)),2) if hits else '—',
                         sum(r['count'] and not r['hit'] for r in pos),f"{sum(bool(r['count']) for r in zero)} / {len(zero)}"])
        return table('方法|首选点命中|命中误差中位数 / px|出点但未命中|零注入出点',data)
    details=[]
    for name in [k+str(j) for k in 'DF' for j in range(1,5)]:
        group={r['method']:r for r in rows if r['name']==name}
        b=group['base']
        def describe(k):
            z=group[k]
            if not z['count']:return '未出点'
            return f"{z['distance']:.1f}"+(' ✓' if z['hit'] else ' ×')
        details.append([name,'整体位移' if b['shape']=='shift' else '双侧扩张',b['rate'],b['amp'],*[describe(k) for k in ('base','fused','aligned','radial')]])
    audit=load(OUT/'bridges.json')
    bridges=table('录像|标注内初始点|抵达前窗|往返误差 ≤3 px|周围组织往返通过',
        [[r['name'],r['initial'][0],r['reached'][0],r['cycle'][0],str(r['cycle'][1])+' / '+str(r['initial'][1])] for r in audit])
    counts=overlap.sum(0)
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V8 运动源拟合与真实视频复核</title><style>
*{{box-sizing:border-box}}body{{background:#edf3f5;color:#173749;font:16px/1.8 "Microsoft YaHei",sans-serif;margin:0}}main{{max-width:1120px;padding:2vw;margin:auto}}header,section{{background:white;padding:clamp(16px,3vw,34px);border-radius:15px;margin:18px 0}}header{{background:#0e2d41;color:#e7f6fc}}header b{{color:#8cebd9}}header strong{{color:#ffdb95}}h1,h2{{line-height:1.3;margin:.5em 0}}h1{{font-size:clamp(25px,4vw,35px)}}h2{{font-size:22px}}a{{color:#047775}}video,img{{display:block;width:100%;border-radius:10px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font:14px/1.6 "Microsoft YaHei",sans-serif;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:10px 12px;text-align:right;border-bottom:1px solid #dfebee}}th{{background:#e7f3f4}}td:first-child,th:first-child{{text-align:left}}summary{{cursor:pointer;color:#087c79;margin-top:16px}}small{{color:#4f6a77}}p:last-child{{margin-bottom:0}}</style>
<main><header><b>RENAL PULSE　 /　V8　 ·　离线研究</b><h1>对同一片运动，两种算法能否找到同一中心？</h1>
<p>真实肾手术第 219 秒，两法首选点相距 16.5 像素。两秒后增至 49.9 像素。配对复核未得到可用的隐藏血管位置标注。<strong>不能将圆圈解释为肾动脉或安全操作边界。</strong></p></header>
<section><h2>01　真实录像 · 无注入</h2>
<video controls playsinline preload="metadata" src="review.mp4" poster="219.jpg"></video>
<p><a href="review.mp4">播放 8 秒原速对照</a>　·　<a href="219.jpg">219 秒</a>　·　<a href="221.jpg">221 秒</a>　·　<a href="../v7_results/index.html">V7 复核</a></p>
<p>黄圈为局部相位首选点，紫圈为局部运动源拟合首选点，绿色为 VIP20K 预测经器械掩膜排除后剩余的轮廓。前 4 秒对应 216–222 秒分析窗，后 4 秒对应 218–224 秒窗。每个窗只在中心帧计算两点间距，标签在整个播放段保持。分析窗切换会改变首选点。两窗重叠 4 秒。</p>
<p>两种方法在两个窗口均分别测得 104、106 次/分。没有同步心电。按原生 848 × 480 坐标，两法相距 ≤20 像素且频差 ≤6 次/分时允许合并。第 221 秒虽然频率相同，位置分歧较大，保留原始候选供复核。</p>
<p>视频中累计 {counts[0]:,} 个像素帧被 VIP20K 判为血管，其中 {counts[1]:,} 个与预测器械掩膜重合（{counts[1]/counts[0]:.1%}）。第 221 秒的 {overlap[120,0]} 个预测像素全部落入器械掩膜。第 219 秒右上方仍可见疑似器械表面的绿色轮廓，器械排除存在遗漏。重合率衡量两个模型的分歧，无法据此计算分割准确率。</p>
<small>原片来自 <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12974973/">Langbo 等机器人肾手术视频</a>，<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。本地节选、静音与叠加。24 帧/秒，未扩大原始分辨率。</small></section>
<section><h2>02　既有 1080p 半合成实验</h2>
<p>3 段非肾手术背景，每段注入 9 种频率与振幅组合并保留零注入对照。未输入心率。首选点距离注入中心 ≤60 个原始像素且频差 ≤6 次/分记作命中。没有输出或拒判均按未命中计。误差只统计命中项。零注入仅代表没有额外的人工运动。</p>
{summary('ABC')}
<p>按高清管线修正半像素换算后的保守融合，保留了原有 19 组命中。12 组误差减小、3 组增大、4 组不变，逐组误差差值的中位数为 −1.07 像素。分别计算的两组中位数为 7.87 与 5.82 像素。各组合共享背景，不能视为独立病例。</p>
<small>原融合公式采用 x × 3，修正后采用 (x + 0.5) × 3 − 0.5。修正发生在首轮结果查看之后。两种版本均列出。单独拟合命中更少，仅凭命中误差中位数不能比较不同命中集合的优劣。</small></section>
<section><h2>03　新增 1080p 测试 · 更换运动方向和空间形状</h2>
{summary('DF')}
<p>新增 2 段背景，D 为新视频来源，F 与旧 B 使用同一视频的不同时间段。F 替代无法全程跟踪的 E 段。每段组合两种运动形状与两对频率、振幅，并设一组零注入。低振幅与低频同时变化，不能分离两者影响。双侧扩张支路是事后加入的探索性对照。</p>
{table('组别|运动形状|次/分|振幅 px|V6.1|V8 拟合|对齐融合|扩张支路',details)}
<p>表中为首选点到注入中心的原始像素距离。✓ 表示同时通过位置和频率判据。4 组较弱注入在保守融合中全部漏检。D4 上扩张支路把距离降至约 18 像素，但 D3 同频候选远离已知中心。当前结果不足以支持用拟合模型替换基线。</p>
<p><a href="scores.csv">下载全部 40 组逐方法结果</a>　·　<a href="challenge_protocol.json">初始测试记录</a>　·　<a href="followup_protocol.json">替补片段记录</a>　·　<a href="replay.json">高清重跑结果</a></p></section>
<section><h2>04　真实录像可以提供哪些验证？</h2>
<p>在 9 段肾手术片段的 128 个初筛窗中，40 窗通过原有质量检查。V8 单独拟合在 9 窗给出 13 个候选。22 个 ATLAS 可见动脉对照中 4 个通过质量检查，V8 单独拟合均未出点。不能把未出点当作已排除血管。</p>
<p>在 {len(gates)} 个中心帧输入中，给可见血管先验最高 25% 的排序加权，只改变了 hand_140 的首选点。器械排除后，该结果仍然成立。没有证据表明可见血管先验提高了隐藏血管定位率。</p>
{bridges}
<p>延迟标注录像中，采用金字塔 LK 从标注帧向前追踪，并反向返回。每一步要求双向误差小于 1 像素、灰度误差小于 20，整段返回误差不超过 3 像素。标注区 95 个点均未通过。无法回推的位置不计入准确率。</p>
<details><summary>展开标注帧与前窗的追踪对照</summary><p>左侧为较晚的参考帧，绿色为动脉标注，黄色为标注内特征点，蓝色为周边组织点。右侧为前窗中心，仅显示完成往返的点。</p><img src="D01.jpg"><p>D01</p><img src="D03.jpg"><p>D03</p></details></section>
<section><h2>05　实现与研究边界</h2><p>延续复数小波局部相位和非刚性补偿。在相位一致的轨迹附近，从周期位移中移除局部仿射运动，再拟合多种宽度的局部高斯位移场。扩张支路额外搜索八个方向的双侧反向运动。VIP20K 只改变排序。保守融合保留原算法输出，匹配时对两个中心取均值，未匹配时回退原坐标。拟合描述的是二维表面运动，不能确定深部血管位置。</p>
<p>下一项验证需要连续、已脱敏的肾门暴露前后原速视频，配套同步心率与独立位置参照。应预先固定判据，按患者分组，分开报告首选点误差、漏检、误报、拒判和无法配准的比例。</p>
<small>研究背景　<a href="https://pubmed.ncbi.nlm.nih.gov/25977157/">复数小波局部相位</a> · <a href="https://pubmed.ncbi.nlm.nih.gov/28692857/">径向扩张与压缩模型</a> · <a href="https://github.com/TimJaspers0801/ATLAS">ATLAS</a>。本地算法独立实现。<a href="../V8_RESEARCH.md">实验复现说明</a></small></section></main></html>"""
    (OUT/'index.html').write_text(page,encoding='utf8')
if __name__=='__main__':build()
