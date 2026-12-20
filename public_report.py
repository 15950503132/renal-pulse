"""Offline comparison report for public supplements. Run after public_run and public_controls."""
import json,csv,subprocess,hashlib
from pathlib import Path
import imageio_ffmpeg as ff
from detector import STATUS
from phase_report import PAGE
from public_run import ROOT,CLIPS,HERE


def verify(movie,count):
    probe=Path(ff.get_ffmpeg_exe()).with_name('ffprobe.exe')
    props=subprocess.check_output([str(probe),'-v','error','-select_streams','v:0',
        '-show_entries','stream=nb_frames,avg_frame_rate','-of','json',str(movie)])
    stream=json.loads(props)['streams'][0]
    assert int(stream['nb_frames'])==count and stream['avg_frame_rate']=='20/1',movie


def report():
    clips=[]
    protocol=json.loads((ROOT/'protocol_bundled.json').read_text(encoding='utf8'))
    assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in protocol['sha256'].items())
    for name,pmc,start,dt,label in CLIPS:
        source=ROOT/name
        doc=json.loads((source/'phase.json').read_text(encoding='utf8'))
        assert doc['start']==start and doc['frames']==dt*20 and len(doc['windows'])==dt//2-2
        assert doc['hr'] is None
        for movie in [source/'phase.mp4',source/'flow/review.mp4']:
            verify(movie,doc['frames'])
        doc.update(clip=name,pmc=pmc,title=label)
        clips.append(doc)
    clips.sort(key=lambda c: (c['clip']!='robot_fat',c['pmc'],c['start']))
    rows=[r for c in clips for r in c['windows']]
    usable=lambda r:r['status'] in ('candidate','quiet')
    with (ROOT/'paired.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow(['来源','片段','内容','原片中心秒','相位状态','相位秒数','相位轨迹','相位圈数','光流状态','光流秒数','光流轨迹','光流圈数'])
        for c in clips:
            for r in c['windows']:
                writer.writerow(['PMC'+c['pmc'],c['clip'],c['title'],r['source_s']]+
                            [v for method in (r,r['flow']) for v in (STATUS[method['status']],method['seconds'],method['tracks'],len(method['spots']))])
    def line(title,items):
        ok=[r for r in items if usable(r)]
        cells=[title,len(items),sum(r['seconds']==6 for r in ok),sum(r['seconds']==4 for r in ok),
               len(items)-len(ok),sum(bool(r['spots']) for r in items)]
        return '<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>'
    table=line('复数小波相位',rows)+line('非刚性光流 + VIP20K',[r['flow'] for r in rows])
    counts=[sum((usable(r),usable(r['flow']))==pair for r in rows) for pair in ((True,True),(True,False),(False,True),(False,False))]
    note='同一中心时刻下，双方均可判读 {} 窗，仅相位法可判读 {} 窗，仅光流法可判读 {} 窗，双方均无法判读 {} 窗。'.format(*counts)
    detail="""<section><h2>原始录像 · 按片段统计</h2><table><thead><tr><th>内容</th><th>原片秒数</th><th>总窗</th><th>相位可判读</th><th>光流可判读</th></tr></thead><tbody>"""
    for c in clips:
        w=c['windows']
        fields=[c['title'],f"{c['start']}–{int(c['start']+c['frames']/20)}",len(w),sum(usable(r) for r in w),sum(usable(r['flow']) for r in w)]
        detail+='<tr>'+''.join(f'<td>{s}</td>' for s in fields)+'</tr>'
    detail+="""</tbody></table>
    <p>两篇病例报告的手术录像均经过编辑，片内速度未确认。第一段为腹腔镜根治性肾切除，第二段为单孔机器人肾切除。按手术阶段预选 7 个时段，再用固定算法处理，未根据检测结果调整参数。四秒与六秒窗口共享中心时刻，每两秒一次。两算法采用同一片段和频带，判读时长可能不同。无同步心率或隐藏肾动脉逐帧真值。无候选既不能证明局部没有动脉，也不能用于估计灵敏度和误报率。</p>
    <p><a href="protocol_bundled.json">选段与代码校验记录</a>　<a href="paired.csv">逐窗 CSV</a></p></section>
    <section><h2>单独对照 · 真实静帧上加入人工位移</h2>
    <p>从每个片段的时间中点提取一帧，叠加相机平移和缓慢变形，在画面中央加入每分钟 78 次的局部位移。真实视频中的器械运动、遮挡、剪辑和组织变化没有被完整模拟。此组只测信号恢复，不属于真实血管定位结果。</p>
    <table><thead><tr><th>方法</th><th>0.35 px 命中</th><th>1.0 px 命中</th><th>合计命中</th><th>无局部位移时出圈</th></tr></thead><tbody>"""
    controls=json.loads((ROOT/'controls.json').read_text())
    for key,method in [('phase','相位'),('flow_no_prior','非刚性光流 · 无静脉先验')]:
        rs=[r for r in controls if r['method']==key]
        assert len(rs)==21
        a,b=[sum(r['hit'] for r in rs if r['amplitude']==amp) for amp in (.35,1.)]
        f=sum(r['count']>0 for r in rs if not r['amplitude'])
        detail+=f'<tr><td>{method}</td><td>{a}/7</td><td>{b}/7</td><td>{a+b}/14</td><td>{f}/7</td></tr>'
    detail+="""</tbody></table>
    <p>沿用之前的判定规则，中心帧相距标称中心不超过 20 px、主频差不超过 6 次/分才算命中。光流关闭静脉先验，输入视频不提供频率提示。两个接近界值的结果分别偏离 20.024 px 和 20.175 px，均按未命中处理。样本仅有 7 个背景，来自 2 次手术，不可视为独立临床样本。</p>
    <a href="controls.csv">人工位移对照明细</a></section>
    <section><h2>视频来源及使用说明</h2>
    <p>Abdullah Naser A. Alotibi 等，<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12002879/">Radical laparoscopic nephrectomy for a huge left renal mass in situs inversus totalis</a>，原附件 mmc1.mp4，<a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC</a>。仅作非商业研究。</p>
    <p>William A. Langbo 等，<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12974973/">SP Retroperitoneal Robotic Nephrectomy via Lower Anterior Approach for Xanthogranulomatous Pyelonephritis in a Horseshoe Kidney</a>，原附件 1677-6119-ibju-52-01-e20250383-m01.mp4，<a href="https://creativecommons.org/licenses/by/4.0/">CC BY</a>。</p>
    <p>以上素材由 PMC 开放数据存储库提供。已按片段截取、等比缩放、重采样至 20 fps、移除音频并叠加本地算法标记。作者未对本算法提供背书。另检索的 <a href="https://zenodo.org/records/4836161">Ayala 等的夹闭前后研究视频</a>因下载不完整未纳入。</p></section>"""
    page=PAGE.replace('复数小波 · 局部相位搏动复核','公开肾切除录像 · 独立复测').replace('局部相位 · 搏动复核','公开录像复测')
    page=page.replace('comparison.csv','paired.csv').replace('__SUB__','2 段新录像　/　7 个片段　/　206 秒　/　89 个重叠窗口')
    page=page.replace('__NOTE__',note).replace('__ROWS__',table).replace('__DETAIL__',detail)
    page=page.replace("clip.clip+'/phase.mp4':'../fusion_results/'+clip.clip+'/review.mp4'","clip.clip+'/phase.mp4':clip.clip+'/flow/review.mp4'")
    page=page.replace('names[clip.clip]||clip.clip','clip.title').replace('names[x.clip]||x.clip','x.title')
    page=page.replace('__PAYLOAD__',json.dumps([clips,STATUS],ensure_ascii=False))
    (ROOT/'index.html').write_text(page,encoding='utf8')
    print(note,table)

if __name__=='__main__':
    report()
