"""Locked paired evaluation on open-access surgical supplements. Local only."""
import json,hashlib
from pathlib import Path
import cv2 as cv
from vip_frames import HERE,VIP,prepare
from wave_phase import PhaseBank
from fusion_run import process
from phase_run import run_clip
from fusion_video import render

ROOT=HERE/'public_eval'
# Windows chosen from the source video overviews before algorithm execution.
CLIPS=[
('lap_lower', '12002879',100,40,'下方入路与组织游离'),
('lap_upper', '12002879',166,24,'上极供血血管处理'),
('lap_pole', '12002879',194,24,'下极供血血管处理'),
('lap_pedicle', '12002879',226,14,'肾蒂处理'),
('robot_early','12974973',108,28,'机器人早期组织剥离'),
('robot_fat','12974973',188,36,'机器人脂肪与周围组织分离'),
('robot_vessel','12974973',302,40,'机器人血管周围操作')]
MD5={'12002879':'165892266a9f44d70ec5dbf43ae005a2','12974973':'356a7b22fe50f2cd46a8091578085f8d'}
FILES=['detector.py','deform.py','wave_phase.py','phase_run.py','fusion_run.py','vip_frames.py','pipeline.py']


def evaluate():
    cv.setNumThreads(4)
    manifest=dict(clips=CLIPS,md5=MD5,sha256={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in FILES})
    lock=ROOT/'protocol_bundled.json'
    payload=json.dumps(manifest,ensure_ascii=False,indent=2)
    if lock.exists():
        assert lock.read_text(encoding='utf8')==payload
    else:
        lock.write_text(payload,encoding='utf8')
    for n,digest in MD5.items():
        assert hashlib.md5((ROOT/'sources'/(n+'.mp4')).read_bytes()).hexdigest()==digest
    vip=VIP()
    bank=PhaseBank()
    for name,pmc,t,duration,label in CLIPS:
        src=ROOT/'sources'/(pmc+'.mp4')
        path=ROOT/name
        path.mkdir(exist_ok=True)
        print(name,label,flush=True)
        cache=path/'vip.npz'
        prepare(vip,src,t,duration,cache)
        flow=path/'flow'
        if not (flow/'metrics.json').exists():
            process(flow,name,src,t,duration,cache)
        baseline=json.loads((flow/'metrics.json').read_text(encoding='utf8'))
        render(flow,cache)
        if not (path/'phase.json').exists():
            tmp=path/'phase_run'
            run_clip(bank,src,tmp,t,duration,baseline=baseline,progress=lambda s:print(s,flush=True))
            for f in ('phase.mp4','phase.json'):
                (tmp/f).rename(path/f)
            tmp.rmdir()


if __name__=='__main__':
    evaluate()
