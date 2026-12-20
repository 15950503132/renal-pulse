"""Experimental adjacent-frame tracking for deformable surgical scenes."""
import cv2 as cv
import numpy as np
from detector import similarity, WINDOW


def sequential(frames, ref):
    h, w = frames[0].shape
    mid = WINDOW//2
    paths = np.empty((WINDOW, len(ref), 2), np.float32)
    paths[mid] = ref
    valid = np.ones(len(ref), dtype=bool)
    # Exclude common title, watermark and subtitle zones in the ATLAS clips.
    valid &= (ref[:, 1] > h*.08) & (ref[:, 1] < h*.84)
    valid &= (ref[:, 0] > w*.10) & (ref[:, 0] < w*.90)
    params = dict(winSize=(21, 21), maxLevel=2, criteria=(3, 20, .01))
    for step in (1, -1):
        for k in range(mid+step, WINDOW if step==1 else -1, step):
            idx = np.flatnonzero(valid)
            if len(idx) < max(60, sequential.min_fraction*len(ref)):
                return None
            old, new = frames[k-step], frames[k]
            p = paths[k-step, idx]
            q, ok, err = cv.calcOpticalFlowPyrLK(old, new, p, None, **params)
            back, ok2, _ = cv.calcOpticalFlowPyrLK(new, old, q, None, **params)
            x,y = np.rint(q).astype(int).T
            good = ((ok.ravel()>0) & (ok2.ravel()>0) & (err.ravel()<18)
                    & (np.linalg.norm(p-back, axis=1)<.85)
                    & (x>12) & (x<w-12) & (y>12) & (y<h-12))
            gray = new[y.clip(0,h-1), x.clip(0,w-1)]
            good &= (gray>20) & (gray<240)
            paths[k,idx] = q
            valid[idx] = good
    if valid.sum()<max(60,sequential.min_fraction*len(ref)):
        return None
    paths = paths[:,valid]
    ref = ref[valid]
    # Estimate camera motion from adjacent steps; subtract local median flow
    # to discount respiratory motion and bulk traction.
    delta = np.diff(paths,axis=0)
    for k in range(WINDOW-1):
        matrix, mask = similarity(paths[k],paths[k+1])
        if matrix is None or mask.mean()<.58 or not .95<np.linalg.norm(matrix[0,:2])<1.05:
            return None
        if np.any(np.ptp(paths[k,mask], axis=0)<[.20*w, .20*h]):
            return None
        delta[k] = paths[k+1] - cv.transform(paths[k,:,None,:],matrix)[:,0]
    r2 = ((ref[:,None]-ref[None])**2).sum(axis=2)
    r2[r2<35**2] = np.inf
    neighbors = np.argpartition(r2, 23, axis=1)[:,:24]
    context = np.median(delta[:,neighbors],axis=2)
    d = np.zeros_like(paths)
    d[1:] = (delta-context).cumsum(axis=0)
    return paths, d, ref


sequential.min_fraction = .12
