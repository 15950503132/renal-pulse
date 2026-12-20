"""Post-hoc fusion. V6's thresholds remain frozen for reporting on C."""
import numpy as np
from hd_phase import assess
from hd_run import as_native
from v6_phase import paths_for,features,candidates
from detector import Result


def merge(v5,v6,hr,scale):
    result=dict(v6)
    kept=[]
    if v6['status'] not in ('candidate','quiet'):return result
    # V5 may locate a strong signal even if V6 suppresses widespread same-rate
    # motion. Only restore high-fit, spatially supported groups inside the FOV.
    for spot in v5['spots']:
        if spot['fit']<.75 or spot['support']<8:continue
        if hr is not None and abs(spot['bpm']-hr)>6:continue
        kept.append(dict(spot,method='V5'))
    for spot in v6['spots']:
        if any(np.hypot((spot['x']-s['x'])/scale[0],(spot['y']-s['y'])/scale[1])<66 for s in kept):continue
        kept.append(dict(spot,method='phase' if hr is None else 'lock'))
    result.update(spots=kept[:3],status='candidate' if kept else 'quiet')
    return result


def analyze(data,scale,hr=None,roi=(0,0,1,1),bounds=None):
    fps=float(data['fps'])
    def native(result,sec,diag):
        return as_native(result,len(data['scores'])//2/fps,scale,sec,fps,diag)
    info,reason=paths_for(**data)
    if info is None:return native(Result(reason),0,{})
    if info['valid'].sum()<60:return native(Result('coverage'),0,{})
    r=candidates(features(info),info,hr,roi,bounds)
    new=native(r,info['seconds'],dict(removed=int((~info['valid']).sum())))
    old=native(*assess(data['raw'],data['scores'],data['changes'],fps,None,roi,bounds))
    def valid(s):
        x,y=np.floor((np.array(s['xy'])+.5)/(8*scale)).astype(int).T
        return info['fov'][y,x].all()
    old['spots']=[s for s in old['spots'] if valid(s)]
    return merge(old,new,hr,scale)
