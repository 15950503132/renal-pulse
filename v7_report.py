"""Summarise blind runs separately from retrospective sensitivity checks."""
from v7_collect import CACHE,OUT,load,save,cv,np,renal
import csv,html
from collections import Counter

def doc(name):return load(OUT/name/'blind.json')
def usable(w):return w['status'] in ('quiet','candidate')

def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{s}</th>' for s in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'

def build():
    raw=[doc(n) for n,*_ in renal()]
    atlas=[doc(f'V{i:02d}') for i in range(1,23)]
    data=raw+atlas+[doc('D01'),doc('D03')]
    rescans=[doc('robot_fat_24_'+str(k)) for k in [640,848]]
    priority=[]
    controls=[]
    with (OUT/'windows.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow('clip video nominal_s status seconds method rank x y cycles_min repeats distance_to_mask_px'.split())
        for d in data+rescans:
            name=d['name']
            if name.startswith('V'):
                mask=cv.imread(str(CACHE/name/'labels.png'),0)==3
                dt=cv.distanceTransform((~mask).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
            for w in d['windows']:
                cols=[name,d['video'],w['source_s'],w['status'],w['seconds']]
                if not w['spots']+w['opposed']:out.writerow(cols+['']*7)
                for method in ['spots','opposed']:
                    for i,s in enumerate(w[method]):
                        x,y=s['x'],s['y']
                        dist=''
                        if name.startswith('V'):
                            dist=round(float(dt[round(y),round(x)]),2)
                            controls.append([name,method,i+1,s['bpm'],dist])
                        out.writerow(cols+[method,i+1,round(x,2),round(y,2),s['bpm'],s['repeat'],dist])
                if d in raw:
                    for a in w['spots']:
                        for b in w['opposed']:
                            separation=np.hypot(a['x']-b['x'],a['y']-b['y'])
                            if a['repeat'] and b['repeat'] and separation<=40 and abs(a['bpm']-b['bpm'])<=6:
                                priority.append([name,int(w['source_s']),a['bpm'],b['bpm'],round(separation,1)])
    def summary(d):
        w=d['windows']
        return [d['title'],str(d['start'])+'–'+str(int(d['start']+d['n']/20)), '×'.join(map(str,d['source_size'])),len(w),sum(map(usable,w)),*(sum(len(r[k]) for r in w) for k in ('spots','opposed'))]
    coverage=[summary(d) for d in raw]
    totals=np.array([r[3:] for r in coverage]).sum(0).tolist()
    coverage.append(['合计','原始分析','4 个来源',*totals])
    trials=[]
    base=doc('robot_fat')
    for i in [-2,-1]:
        for k,title in [('spots','局部相位'),('opposed','双侧反向运动')]:
            pts=[]
            for d in [base,*rescans]:
                s=d['windows'][i][k][0]
                pts.append((np.array([s['x'],s['y']])+.5)*[640,360]/d.get('analysis_size',[640,360])-.5)
            trials.append([int(base['windows'][i]['source_s']),title,*(f'({p[0]:.1f}, {p[1]:.1f})' for p in pts),*(round(float(np.linalg.norm(p-pts[0])),2) for p in pts[1:])])
    lk=load(OUT/'lk.json')
    spectra=[[f"{int(s['start'])}–{int(s['end'])}",'近区' if s['region']=='local' else '远区',s['median_spectrum_peak'],f"{s['near105']} / {s['count']}",round(s['amplitude105'],2)] for s in lk['stats']]
    a=np.load(OUT/'lk.npz')
    z=abs(a['peak']-105)<=6
    pts=a['pos'][z]
    spans=np.ptp(pts,axis=0).astype(int)
    audits=[]
    for i in range(1,5):
        name=f'D{i:02d}'
        d=load(CACHE/name/'label.json')
        audits.append([name,d['src'],d['end_exclusive']-1,d['ref'],d.get('invalid','前窗追踪不稳定，无法回推')])
    status=Counter(d['windows'][0]['status'] for d in atlas)
    save(OUT/'summary.json',dict(renal_totals=totals,priority=priority,sensitivity=trials,visible=status,distances=controls,delayed=audits))
    assert totals==[128,40,4,45] and len(priority)==2 and len(controls)==4 and all(s[-1]>0 for s in controls)
    assert sum(usable(d['windows'][0]) for d in atlas)==4 and z.sum()==299
    body=f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V7｜真实术野中的周期运动与定位误差</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f5f7;color:#192f44;font:16px/1.75 "Microsoft YaHei",sans-serif}}main{{max-width:1110px;margin:auto;padding:3vw 2vw}}article,header{{background:white;padding:clamp(16px,3vw,36px);margin-bottom:22px;border-radius:16px}}header{{background:#11293b;color:#eef8ff}}h1,h2{{line-height:1.35;margin:8px 0 16px}}h1{{font-size:clamp(24px,4vw,36px)}}h2{{font-size:23px}}small,footer{{font-size:14px;color:#516a7e}}header small{{color:#79e6d1;letter-spacing:1px}}strong{{color:#087965}}header strong{{color:#ffda90}}video,img{{display:block;width:100%;border-radius:8px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}}th,td{{padding:9px;border-bottom:1px solid #dde5ed}}th{{background:#edf6f7}}a{{color:#006a88}}.row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr));gap:12px}}p:last-child{{margin-bottom:0}}details{{margin:16px 0}}summary{{cursor:pointer;color:#006a88}}
</style><main><header><small>RENAL PULSE　 /　V7　 ·　离线回顾研究</small>
<h1>能圈出重复运动的区域，能定位隐藏血管吗？</h1>
<p>在 4 个肾手术视频的 9 段原片中，找到 1 处值得复核的周期运动。没有与隐藏血管配准的位置标注，也没有同步心电。<strong>目前无法证明信号源是肾动脉，不能据此决定手术操作。</strong></p></header>
<article><h2>01　原片和检测结果并排回放</h2>
<video controls playsinline preload="metadata" poster="poster.jpg" src="kidney_review.mp4"></video>
<p><a href="kidney_review.mp4">直接打开 8 秒视频</a>　·　<a href="poster.jpg">查看第 220 秒</a>　·　<a href="windows.csv">下载全部窗口与坐标</a></p>
<p>画面来自 <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12974973/">Langbo 等公开的机器人肾手术录像</a>，第 216–224 秒。左侧保留原画面，右侧标出原始分辨率下局部相位首选点（黄）、双侧反向运动首选点（紫）和同频光流轨迹（青）。圆圈仅用于辨认中心。播放到第 4 秒时切换分析窗，紫圈跳动来自候选排序变化。青点用完整 8 秒计算，全部结果为离线回放。</p>
<small>848 × 480，24 帧/秒。未注入模拟信号。原片 <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>，本地节选、静音并叠加标记。原片播放时间未与生理时间校准。</small></article>
<article><h2>02　局部运动可复测，来源仍待确认</h2>
<p>从原片灰度图重新运行金字塔 LK 光流，不复用复数小波的位移估计。以第 220 秒为中心双向跟踪，扣除每帧所有合格轨迹的中位位移，排除预测器械区、边缘和往返误差超限的点。保留 {lk['tracked']} / {lk['total']} 条轨迹。按局部相位两个窗口在第 220 秒的平均坐标 (574, 289) 定义近区 ≤40 像素、远区 ≥120 像素。</p>
{table('片段 / 秒|范围|中位频谱峰 / 次每分|主频在 99–111 次/分|105 次/分振幅中位数 / 像素',spectra)}
<p>完整 8 秒内，近区的 105 次/分运动振幅约为远区的 <strong>3.2 倍</strong>。同频轨迹共 {len(pts)} 条，横纵跨度 {spans[0]} × {spans[1]} 像素，覆盖一片组织。即使频率稳定，也无法从运动强弱直接确定血管中心、深度或类别。</p>
<small>采用去均值的帧间差分、汉宁窗和 45–150 次/分频谱，按差分频率响应折算位移。1 次/分是扫描步长。时间窗短，峰值精度有限。两段 4 秒使用同一批完整轨迹。位置和频带经观察后选定，轨迹空间相关，样本量不能按轨迹数计算。远区也可能包含搏动或牵拉。</small></article>
<article><h2>03　改变采样方式后，首选点会偏移多少？</h2>
<p>重跑完整 36 秒片段。A 为 640 × 360、20 帧/秒，B 为 640 × 360、24 帧/秒，C 为原生 848 × 480、24 帧/秒。所有坐标按像素中心换算到 640 × 360。每窗只比较各自排序第一的候选。</p>
{table('中心秒|方法|A 坐标|B 坐标|C 坐标|A 到 B / px|A 到 C / px',trials)}
<p>局部相位首选点对这两种处理较稳定。双侧反向运动在原分辨率下选中了其他位置，偏移约 51–87 像素。固定像素间隔在不同尺寸下对应不同组织范围。<strong>这些是算法间或处理方式间的偏移，无法据此计算相对血管的定位误差。</strong></p></article>
<article><h2>04　可见动脉对照中，候选中心均在标注外</h2>
<p>ATLAS 非肾手术对照按动脉标注覆盖程度选片，每个来源取一窗。22 窗中 4 窗可分析，2 窗没有候选，2 窗出现 4 个双侧反向运动候选。V6.1 没有候选。绿色为中心帧动脉标注，紫圈为候选中心，白线连接最近的标注像素。</p>
<div class="row"><div><img src="V07/distance.png">V07　阑尾切除录像</div><div><img src="V12/distance.png">V12　结肠切除录像</div></div>
{table('窗口|算法|排名|频率 / 次每分|到标注最近距离 / px',controls)}
<p>以上距离在 640 × 360 上计算。没有候选中心落入标注，不能从中估计隐藏肾动脉的准确率。器械遮挡、标注范围和传导运动均可能影响比较。质量检查未通过的 18 窗另计，不能算作无搏动。</p>
<details><summary>查看 4 段延迟标注视频的审核记录</summary><p>从 88 个连续片段抽查 4070 帧标注，筛出 4 段标注晚出现的录像，逐帧检查参考帧之前约 6 秒的标注。缺少标注不能证实遮挡。通过标注核查的两个前窗均未通过运动质量检查，没有可用于定位验证的配对。</p>
{table('编号|源文件|前窗末帧|参考帧|结果',audits)}
<p><a href="D01/contact.jpg">D01 前后帧</a>　<a href="D03/contact.jpg">D03 前后帧</a></p></details></article>
<article><h2>05　筛查范围与复核规则</h2>
<p>原视频共 292 秒，统一至 640 × 360、20 帧/秒。6 秒窗每次前进 2 秒，跟踪不足时可缩至中间 4 秒。128 窗中 40 窗可分析，覆盖率 31.3%。计数包含重叠窗，不能按独立病例解读。</p>
{table('片段|原片时间 / 秒|原始尺寸|总窗数|可分析|V6.1 候选|反向运动候选',coverage)}
<p>用 DIS 光流补偿、复数小波局部相位和器械排除提取组织运动。V6.1 对运动信号评分。V7 在四个方向寻找两侧相反的周期位移，同时检查频谱拟合、分段稳定性和邻域支持。两条路线共享底层运动数据。</p>
<p>事后复核规则要求两条路线各自在相邻窗重复，重叠时段轨迹中位距离 ≤20 像素、频差 ≤6 次/分。再要求同一中心帧两路线相距 ≤40 像素、频差 ≤6 次/分。由此选出下列两窗，时间重叠 4 秒。</p>
{table('来源|中心秒|局部相位频率|反向运动频率|两点间距 / px',priority)}
<small>首次筛查只采用低分辨率运动场与 V6.1 评分，不等同于既有高清管线。本次只对选中片段做原帧率和原尺寸复查。</small></article>
<article><h2>06　下一步怎样验证隐藏动脉</h2><p>在独立、已脱敏的肾门连续视频中，保留遮挡期与暴露后的同一视野，尽量配套同步心电或脉搏记录。先冻结算法，在前窗盲检，再由独立专家标注暴露后的动脉与静脉，利用可对应组织标志核验配准，单独报告配准误差。无可靠对应时保留为不可评价，不能把后续位置直接平移到前窗。</p>
<p>以患者为单位分组，按预先约定的容差报告首选点命中率、到血管掩膜和中心线的距离分布、每分钟误报及拒判比例。单独纳入器械牵拉、镜头抖动和无目标片段。同步心率只能辅助核查频率，解剖位置还需独立参照。</p>
<footer>相关研究　<a href="https://pubmed.ncbi.nlm.nih.gov/25977157/">局部相位与术野血管搏动</a> · <a href="https://www.sciencedirect.com/science/article/abs/pii/S1361841517300968">径向扩张模型</a><br>
视频与标注　<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12002879/">Alotibi 等，CC BY-NC 4.0</a> · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12974973/">Langbo 等，CC BY 4.0</a> · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11551323/">机器人手术</a> · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC6397929/">肾手术教学</a> · <a href="https://github.com/TimJaspers0801/ATLAS">ATLAS</a>。本地非商业研究复核，原始资料按各自授权使用。</footer></article></main></html>"""
    (OUT/'index.html').write_text(body,encoding='utf8')
    print(totals,priority,status)
if __name__=='__main__':build()
