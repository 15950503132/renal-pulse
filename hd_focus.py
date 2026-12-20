"""Verify ROI analysis, contours and trajectory export on real and synthetic input."""
import csv
import gzip
import time
from fractions import Fraction
import json
import numpy as np
import cv2 as cv
from hd_check import check_frames,BASE
from hd_run import HERE,process
from hd_report import load,build

OUT=HERE/'hd_focus'
ROI=(.375,.2,.425,.55)


def validate_output(folder):
    doc=load(folder/'hd.json')
    assert doc['local_phase'] and doc['geometry']
    w,h=doc['size']
    count=doc['frames']
    fps=Fraction(doc['rate'])
    synthetic=doc['group']=='合成测试'
    check_frames(folder/'review.mp4',((w,h),fps,count),synthetic)
    raw=masks=total=dots=0
    with gzip.open(folder/'contours.jsonl.gz','rt',encoding='utf8') as f:
        for i,line in enumerate(f):
            entry=json.loads(line)
            assert i==entry['frame'] and entry['size']==[w,h]
            raw+=bool(entry['predicted'])
            masks+=bool(entry['excluded'])
            total+=1
            dots+=len(entry['spots'])
            for ring in entry['predicted']+entry['excluded']:
                xy=np.array(ring['xy'])
                assert (xy>=0).all() and (xy<[w,h]).all()
    assert total==count
    with (folder/'pulse.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
        assert len(data)==dots
    for row in doc['windows']:
        im=cv.imdecode(np.fromfile(str(folder/('overlay_%s.png'%row['frame'])),np.uint8),1)
        assert im.shape==(h,w,3)
    res=dict(name=doc['name'],size=[w,h],frames=count,rows=total,rate=str(fps),predicted_frames=raw,
             excluded_frames=masks,points=dots,phase_rect=doc['phase_rect_xyxy'],warped=doc['warped_pairs'],
             pairs=doc['pairs'],states=[r['status'] for r in doc['windows']])
    if synthetic:
        truth=load(BASE/f'{w}_{fps}'/'truth.json')
        peaks=[(round(float(np.linalg.norm(np.array([s['x'],s['y']])-truth)),2),s['bpm']) for s in doc['windows'][0]['spots']]
        res.update(peaks=peaks,hit=any(d<=w/32 and abs(b-78)<=6 for d,b in peaks))
    print(res,flush=True)
    return res


def run(out=OUT):
    tasks=[]
    for w,fps in [(3840,25),(1920,30)]:
        tasks.append((f'test_{w}',BASE/f'{w}_{fps}'/'source.mp4',0,6,'合成测试'))
    for name in ['pfMlLui0jhA_clip_0001','aTSG2tm6baY_clip_0001','aTSG2tm6baY_clip_0004']:
        c=load(HERE/'fusion_results'/name/'metrics.json')['config']
        tasks.append((name,c['source'],c['start'],c['duration'],'ATLAS'))
    records=[]
    for name,src,start,duration,kind in tasks:
        folder=out/name
        if not (folder/'hd.json').is_file():
            process(src,folder,start,duration,roi=ROI,name=name,kind=kind)
        records.append(validate_output(folder))
        (out/'verification.json').write_text(json.dumps(records,indent=1))
    build(out)


if __name__=='__main__':run()
