"""Exploratory paired refinement. Preserve baseline coverage. No labels here."""
import numpy as np

def pair(base,fit,scale=(1,1)):
    result=[]
    for b in base:
        a=np.array([b['x'],b['y']])
        eligible=[s for s in fit if abs(b['bpm']-s['bpm'])<=6 and np.linalg.norm(a/scale-[s['x'],s['y']])<=20]
        if not eligible:
            result.append(dict(b,paired=False))
            continue
        s=eligible[0]
        pt=(a+np.array([s['x'],s['y']])*scale)/2
        # The consensus estimate is a center-frame statistic only.
        result.append(dict(x=float(pt[0]),y=float(pt[1]),bpm=b['bpm'],paired=True))
    return result
