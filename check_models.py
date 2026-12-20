"""Validate bundled checkpoint identities and run both networks on an artificial test frame."""
import hashlib
import json
import numpy as np
import torch
from pathlib import Path
from instrument import Instruments
from vip_frames import VIP,MODEL

ROOT=Path(__file__).resolve().parent

def check():
    manifest=json.loads((ROOT/'reproduction/manifest.json').read_text(encoding='utf8'))
    for name in ('instrument_model/best.pt','VIP20K_seg_V2/model.py','VIP20K_seg_V2/best.pt'):
        digest=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if digest!=manifest['sha256']['../'+name]:raise ValueError('Unexpected digest: '+name)
    if MODEL.resolve()!=(ROOT/'VIP20K_seg_V2').resolve():raise ValueError('Unexpected VIP model source')
    torch.set_num_threads(min(4,torch.get_num_threads()))
    frame=np.random.default_rng(42).integers(0,256,(360,640,3),dtype=np.uint8)
    for model,shape in [(Instruments(),(1,144,256)),(VIP(),(1,180,320))]:
        out=model([frame])
        if out.shape!=shape or out.dtype!=np.uint8:raise ValueError('Unexpected output')
        print(type(model).__name__,model.device,shape,'OK')
if __name__=='__main__':check()
