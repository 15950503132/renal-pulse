"""Post hoc mask audit for the unfiltered candidate. Never used during detection."""
import json
import csv
import numpy as np
from PIL import Image
from vip_frames import ATLAS,HERE

NAME='Vbcmx6eCqko_clip_0004'


def audit(out):
    flow=json.loads((HERE/'fusion_results'/NAME/'metrics.json').read_text(encoding='utf8'))
    first=json.loads((HERE/'phase_results'/NAME/'phase.json').read_text(encoding='utf8'))
    candidates=first['windows'][0]
    assert candidates['t']==flow['windows'][0]['t']
    frame=flow['windows'][0]['mask']['index']
    folder=next((ATLAS/'annotations').glob('*/hemicolectomy/Vbcmx6eCqko/clip_0004/masks'))
    with Image.open(folder/f'frame_{frame:06d}.png') as im:
        labels=np.asarray(im)
    h,w=labels.shape
    y,x=np.mgrid[:h,:w]
    with (out/'audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','id','x','y','radius','bpm','center_label','artery_fraction','tool_fraction'])
        for i,s in enumerate(candidates['spots'],1):
            a,b=s['x'],s['y']
            region=(x*640/w-a)**2+(y*360/h-b)**2<s['radius']**2
            writer.writerow([frame,i,a,b,s['radius'],s['bpm'],labels[round(b*h/360),round(a*w/640)],
                             (labels[region]==3).mean(),(labels[region]==1).mean()])


if __name__=='__main__':
    audit(HERE/'phase_review')
