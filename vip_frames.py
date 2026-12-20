"""Local VIP20K inference on the same time base as motion analysis."""
import argparse
import csv
import hashlib
import importlib.util
import json
from contextlib import closing
from pathlib import Path

import cv2 as cv
import numpy as np
from pipeline import decode, FPS, WIDTH

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent/'VIP20K_seg_V2'
ATLAS = Path.home()/'Documents/Codex/2026-12-12/e-o-c/outputs/ATLAS-120K'
PREVIOUS = HERE/'ATLAS_results'
CACHE = HERE/'vip_cache'


def cohort(root=ATLAS):
    with (PREVIOUS/'main/selection.csv').open(encoding='utf-8-sig') as f:
        main = {r['clip']:float(r['seconds']) for r in csv.DictReader(f)}
    extra = {v+'_'+c:(sub,dt) for sub,v,c,_,dt,*_ in
             json.loads((HERE/'atlas_review/extra.json').read_text())}
    for folder in sorted(PREVIOUS.glob('*/*/analysis.json')):
        name = folder.parent.name
        info = json.loads(folder.read_text(encoding='utf-8'))
        cfg = info['config']
        if name in ('hand','robot'):
            src = root.parent/'VesselV3/renal'/('mmc1.mp4' if name=='robot' else 'icu-60-99-s001.wmv')
            duration = cfg['duration']
        else:
            if name in main:
                sub,duration='hemicolectomy',main[name]
            else:
                sub,duration=extra[name]
            src = root/'raw_data'/sub/(name[:11]+'.mp4')
        yield name,src,cfg['start'],duration,info


def video(src,start,duration):
    args=['-ss',str(start)] if start else []
    params=['-vf',f'fps={FPS},scale={WIDTH}:-2','-threads','2']
    if duration is not None:
        params.extend(['-t',str(duration)])
    with closing(decode(src,args,params)) as stream:
        meta=next(stream)
        w,h=meta['size']
        if not 12<=meta.get('fps',0)<=240 or w!=WIDTH or not 160<=h<=1280:
            raise ValueError('输入帧率或画幅不受支持')
        for raw in stream:
            yield np.frombuffer(raw,np.uint8).reshape(h,w,3)


class VIP:
    def __init__(self, model=MODEL):
        import torch
        self.torch=torch
        spec=importlib.util.spec_from_file_location('vip20k_segformer',model/'model.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        weights=model/'best.pt'
        self.sha=hashlib.sha256(weights.read_bytes()).hexdigest()
        self.net=module.SegFormer()
        self.net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.net.eval().to(self.device)
        print('VIP20K',self.device,self.sha,flush=True)

    def __call__(self, frames):
        torch=self.torch
        # train.py consumes BGR, normalized to [-1,1].
        x=np.stack([cv.resize(f,(640,384),interpolation=cv.INTER_AREA) for f in frames])
        h,w=frames[0].shape[:2]
        with torch.inference_mode(),torch.cuda.amp.autocast(enabled=self.device=='cuda'):
            inp=torch.from_numpy(x).to(self.device).permute(0,3,1,2).float()/127.5-1
            logits=self.net(inp).float()
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite model output')
            scores=torch.nn.functional.interpolate(logits,(h//2,w//2),mode='bilinear',align_corners=False)
            return (scores.sigmoid()*255).round().byte().cpu().numpy()[:,0]


def prepare(net,src,start,duration,dest):
    src=src.resolve()
    meta=dict(name=src.name,mtime=src.stat().st_mtime_ns,size=src.stat().st_size,
              sha256=net.sha,start=start,duration=duration,fps=FPS,width=WIDTH)
    if dest.exists():
        with np.load(dest) as data:
            if json.loads(str(data['meta']))==meta:
                return
        raise ValueError('Cache mismatch, specify a fresh output path')
    batch,output=[],[]
    for frame in video(src,start,duration):
        batch.append(frame)
        if len(batch)==4:
            output.append(net(batch))
            batch=[]
    if batch:
        output.append(net(batch))
    if not output or sum(map(len,output))<6*FPS:
        raise ValueError('视频片段不足 6 秒，请核对起点或时长')
    scores=np.concatenate(output)
    temp=dest.with_suffix('.part.npz')
    np.savez_compressed(temp,prob=scores,meta=json.dumps(meta))
    temp.replace(dest)
    print(dest.stem,len(scores),round(float((scores>=128).mean()),5),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--atlas',type=Path,default=ATLAS)
    opt=p.parse_args()
    cv.setNumThreads(3)
    net=VIP()
    CACHE.mkdir(exist_ok=True)
    for name,src,start,duration,info in cohort(opt.atlas):
        prepare(net,src,start,duration,CACHE/(name+'.npz'))
