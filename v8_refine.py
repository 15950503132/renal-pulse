"""Pixel-center aligned refinement of V6.1 coordinates, with separate uncertainty flags."""
import numpy as np
import cv2 as cv
from v61 import analyze as baseline
from v8_source import analyze,rank
from v8_consensus import pair
from hybrid import mask_grid

def corrected(base,points,scale=(1.,1.)):
    scale=np.array(scale)
    # The locked pilot used x*scale. Match hd_run.as_native's (x+.5)*scale-.5 convention.
    adjusted=[]
    for p in points:
        shifted=np.array([p['x'],p['y']])+.5-.5/scale
        adjusted.append(dict(p,x=shifted[0],y=shifted[1]))
    return pair(base,adjusted,scale)

def center_window(data,center_bgr,vip):
    """Single full-field 6s cache from HD (or Hybrid). No segmentation-derived point creation."""
    h,w=center_bgr.shape[:2]
    gh,gw=data['raw'].shape[1:3]
    grid=(gw*8,gh*8)
    scale=np.array([w,h])/grid
    coarse=baseline(data,scale)
    fit=analyze(data)
    prior=vip([center_bgr])[0]
    k=len(data['scores'])//2
    tool=mask_grid(data['scores'][k-1:k+2],(gw,gh))[1]
    exclude=cv.resize(tool.astype('uint8'),prior.shape[::-1],interpolation=cv.INTER_NEAREST)
    shortlist=rank(fit['spots'],grid=grid)
    gated=rank(shortlist,prior*(1-exclude),grid)
    result=corrected(coarse['spots'],gated,scale)
    rows=[]
    for s,b in zip(result,coarse['spots']):
        x,y=(np.array([s['x'],s['y']])+.5)/scale
        if s['paired'] and tool[int(y//8),int(x//8)]:
            s=dict(b,paired=False)
        rows.append({k:s[k] for k in ['x','y','bpm','paired']})
    return dict(status=coarse['status'],centers=rows,fit_status=fit['status'],
                model_sha=vip.sha,grid=grid,scope='research_only')
