"""Produce an annotated data reference and a local report of completed runs."""
from pathlib import Path
from collections import Counter
import csv
import json
import sys
from PIL import Image, ImageDraw, ImageFont
import cv2 as cv
import numpy as np
from pipeline import encode, decode, STATUS, FPS

out = Path(__file__).resolve().parent/'ATLAS_results'
root = Path(sys.argv[1])
data = root/'annotations/train/hemicolectomy/5YDMlxTl0k8/clip_0062'


def reference():
    header = Image.new("RGB",(640,48),"#102730")
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",15)
    draw=ImageDraw.Draw(header)
    draw.text((12,12),"ATLAS 原标注  /  非算法检测结果",fill="white",font=font)
    labels = [(32,"肾脏",(54,240,176)),(3,"大动脉",(255,92,88)),(2,"大静脉",(70,187,255))]
    for j,(_,label,c) in enumerate(labels):
        draw.text((345+98*j,12),"● "+label,fill=c,font=font)
    base=14579
    raw = root/'raw_data/hemicolectomy/5YDMlxTl0k8.mp4'
    frames=decode(raw,["-ss",str(base/25)],["-vf","fps=20,scale=640:-2","-t","10.36"])
    next(frames)
    offsets=[]
    cv.setNumThreads(3)
    with encode(out/"reference.mp4",(640,408)) as send:
        for k,packet in enumerate(frames):
            # Sample the corresponding native frame at the output frame midpoint.
            idx=base+int((k+.5)*25/FPS)
            m=np.array(Image.open(data/'masks'/f'frame_{idx:06d}.png'))
            m=cv.resize(m,(640,360),interpolation=cv.INTER_NEAREST)
            frame=cv.resize(cv.imread(str(data/'images'/f'frame_{idx:06d}.jpg')),(640,360),
                            interpolation=cv.INTER_AREA)
            offsets.append(cv.absdiff(frame,np.frombuffer(packet,np.uint8).reshape(frame.shape)).mean())
            for key,_,color in labels:
                binary=(m==key).astype(np.uint8)
                edges,_=cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
                cv.drawContours(frame,edges,-1,color[::-1],2,cv.LINE_AA)
            result=np.vstack((frame,np.asarray(header)[:,:,::-1]))
            send(result)
            if k==201:
                cv.imwrite(str(out/'reference.jpg'),result)
    print("reference frames, median raw vs paired MAE", len(offsets),np.median(offsets))


def report():
    main={r["clip"]:r for r in csv.DictReader((out/'main/selection.csv').open(encoding="utf-8-sig"))}
    stats=Counter()
    more=Counter()
    records=[]
    for group in ("main","control","supplement"):
        for p in sorted((out/group).glob('*/analysis.json')):
            info=json.loads(p.read_text(encoding='utf-8'))
            cfg=info["config"]
            name=p.parent.name
            label="额外对照 · 主动脉" if group=="control" else "独立补充 · 肾手术"
            if group=="main":
                r=main[name]
                label="半结肠切除 · 大动脉"
                if int(r["kidney_frames"]):
                    label="肾脏及大动脉同框" if int(r["both_frames"]) else "肾脏可见"
            elif name.startswith(("pfMl","Vbcm")):
                label="额外对照 · 大动脉"
            counts=Counter(r["status"] for r in info["windows"])
            (more if group=="supplement" else stats).update(counts)
            summary="，".join(f"{STATUS[k]} × {v}" for k,v in counts.items())
            priority=0 if name.endswith("_62") or name.endswith("_22") else 1 if counts['quiet'] else 2
            if group=="supplement": priority=3
            start=cfg["start"]
            records.append((priority,label,name,round(start,3),cfg["duration"],len(info["windows"]),
                            summary,p.parent.relative_to(out).as_posix()+'/index.html'))
    print("ATLAS",stats,"Supplement",more)
    records.sort()
    with (out/"all_clips.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["分组","片段","起点秒","时长秒","窗口数","判读状态","报告"])
        wr.writerows(r[1:] for r in records)
    rows="".join(f'<tr><td>{label}</td><td><a href="{path}">{name}</a></td><td>{s:.2f} – {s+d:.2f}</td><td>{n}</td><td>{summary}</td></tr>'
                 for _,label,name,s,d,n,summary,path in records)
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>ATLAS-120K 组织运动复核</title>
    <style>body{{background:#f4f7f7;color:#183839;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:3% auto;padding:0 18px;max-width:1160px}}
    h1{{font-size:26px}}h2{{font-size:19px}}a{{color:#006c68}} section{{display:flex;gap:20px;flex-wrap:wrap}}
    article{{flex:1;min-width:300px;background:white;padding:16px;border-radius:12px}} video{{width:100%;background:#13262b}}
    aside{{background:#fff1d8;border-left:5px solid #f7aa34;padding:12px}}
    table{{border-collapse:collapse;width:100%;font-size:14px;background:white}} td,th{{padding:9px;border-bottom:1px solid #dee8e8;text-align:left}}
    th{{background:#163e43;color:white}}.table{{overflow:auto}}small{{color:#466267}}</style>
    <h1>ATLAS-120K　组织运动复核</h1>
    <p>20 个片段　/　{sum(stats.values())} 个重叠窗口　/　{stats['quiet']} 个可分析但未达条件　/　{stats['candidate']} 个候选窗</p>
    <aside>本批没有可靠的搏动圈选。{stats['unstable']} 个窗跟踪不稳，{stats['frozen']} 个窗包含连续近静止帧。无法判读或没有圈均不能排除血管。仅限离线研究，不能用于手术决策。</aside>
    <h2>重点片段　5YDMlxTl0k8 · clip_0062</h2>
    半结肠切除术，原片 583.16–593.52 秒。259 帧中有 34 帧同时标注肾脏与通用大动脉类别。片尾字幕指认了右肾、右胃网膜动脉和中结肠动脉，没有标明肾动脉。两段视频均按 20 fps 输出。
    <section><article><b>数据集原有标注</b>　<small>仅供区分解剖类别</small>
    <video controls muted preload="metadata" poster="reference.jpg" src="reference.mp4"></video>
    绿色为肾脏，红色为大动脉，蓝色为大静脉。第 10 秒可看到三类标注。原有轮廓与搏动算法独立。</article>
    <article><b>运动检测输出</b>　<small>本片无可用圈选</small>
    <video controls muted preload="metadata" poster="main/5YDMlxTl0k8_62/preview.png" src="main/5YDMlxTl0k8_62/overlay.mp4"></video>
    在截取片段约 0.10、3.95、4.95、6.00、6.95 秒，相邻帧前后向光流检查通过率低于 30%。按此标准，最长连续区间约 3.85 秒，短于分析所需的 6 秒。</article></section>
    <h2>逐片结果　<small>点击片段编号回看窗口与视频　·　<a href="all_clips.csv">下载汇总表</a></small></h2>
    <p>先按本机 priority_frames.csv 筛选三段半结肠切除术录像中含肾脏或大动脉标注且满 6 秒的连续片段，共 14 段。另选 6 段有血管标注的对照。末两行是本机另外两段肾手术教学视频，单列且不计入 ATLAS 统计。</p>
    <div class="table"><table><thead><tr><th>筛选依据</th><th>片段编号</th><th>原片起止秒</th><th>窗口</th><th>结果</th></tr></thead>{rows}</table></div>
    <h2>如何解读</h2>
    <p>采用本地原视频的时间轴，未确认剪辑前的采集速度，无同步心率。逐帧双向光流跟踪，以相邻帧相似变换和邻域运动中位数补偿背景，要求至少 60 点且占原始角点 12% 以上全窗存活。每 2 秒运行一个 6 秒窗。若中央区域连续约 1 秒相邻帧平均灰度差低于 0.12，则标记近静止。规则为研究用初值。通过质量检查也不表示具备完整的血管可见性。</p>
    <p>两个可分析窗中心分别是 pfMlLui0jhA 的 49.12 秒和 Vbcmx6eCqko 的 88.75 秒。可通过上表查看。这些资料无法用来估计隐藏肾动脉的检出率或误报率。</p>
    <small>数据来源　<a href="https://github.com/TimJaspers0801/ATLAS">Jaspers 等 · ATLAS-120K</a>　标注 CC BY-NC-SA 4.0，已缩放并绘制轮廓。原视频权利归原作者。补充片段 hand 来自 icu-60-99-s001.wmv，robot 来自 mmc1.mp4。</small></html>"""
    (out/"index.html").write_text(page,encoding="utf-8")


if __name__=="__main__":
    if not (out/"reference.mp4").exists():
        reference()
    report()
