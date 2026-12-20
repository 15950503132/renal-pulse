"""Offline, window-centred motion analysis. All coordinates use analysis pixels."""
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

FPS = 20
WINDOW, STEP = 6 * FPS, 2 * FPS
LOW, HIGH = 45, 150
TOLERANCE = 8
STATUS = {
    "candidate": "疑似周期运动",
    "quiet": "未达筛选条件",
    "texture": "可跟踪纹理不足",
    "unstable": "画面变化过大",
    "coverage": "有效轨迹不足",
    "diffuse": "大范围同步运动",
    "edge": "缺少完整时间窗",
    "frozen": "连续近静止帧",
    "shared": "多区域同频，暂不判读",
}


@dataclass
class Spot:
    xy: np.ndarray  # T x 2, tracks in original (unstabilized) analysis frames
    radius: int
    bpm: float
    amplitude: float
    fit: float
    support: int
    trace: np.ndarray


@dataclass
class Result:
    status: str
    tracks: int = 0
    spots: list = field(default_factory=list)


def features(gray):
    mask = cv.inRange(gray, 25, 235)
    mask = cv.erode(mask, np.ones((7, 7), np.uint8))
    mask[:12] = mask[-12:] = 0
    mask[:, :12] = mask[:, -12:] = 0
    points = cv.goodFeaturesToTrack(gray, 1200, 0.004, 10, mask=mask, blockSize=7)
    return None if points is None else points.reshape(-1, 2)


def similarity(p, q):
    """Two-point RANSAC for q = a*p + b in the complex plane."""
    z = p[:, 0].astype(float) + 1j*p[:, 1]
    target = q[:, 0].astype(float) + 1j*q[:, 1]
    i, j = np.random.default_rng(73).integers(len(z), size=(2, 48))
    keep = abs(z[i] - z[j]) > 60
    i, j = i[keep], j[keep]
    if not len(i):
        return None, None
    scales = (target[i]-target[j]) / (z[i]-z[j])
    offsets = target[i] - scales*z[i]
    votes = abs(scales[:, None]*z + offsets[:, None] - target) < 1.6
    mask = votes[votes.sum(axis=1).argmax()]
    for _ in range(2):
        if mask.sum() < 12:
            return None, None
        src, dst = z[mask], target[mask]
        u = src - src.mean()
        a = np.vdot(u, dst-dst.mean()) / np.vdot(u, u)
        b = dst.mean() - a*src.mean()
        mask = abs(a*z + b - target) < 1.6
    return np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag]]), mask


def tracks(frames, ref):
    # Direct reference matches avoid the accumulation of integration drift.
    base = frames[WINDOW // 2]
    h, w = base.shape
    kwargs = dict(winSize=(21, 21), maxLevel=2, criteria=(3, 20, 0.01))
    paths = np.empty((WINDOW, len(ref), 2), np.float32)
    residual = np.empty_like(paths)
    valid = np.ones(len(ref), bool)
    for k, gray in enumerate(frames):
        q, ok, err = cv.calcOpticalFlowPyrLK(base, gray, ref, None, **kwargs)
        back, ok2, _ = cv.calcOpticalFlowPyrLK(gray, base, q, None, **kwargs)
        x, y = np.rint(q).astype(int).T
        good = ((ok.ravel() > 0) & (ok2.ravel() > 0) & (err.ravel() < 18)
                & (np.linalg.norm(back - ref, axis=1) < 0.85)
                & (x >= 8) & (x < w - 8) & (y >= 8) & (y < h - 8))
        value = gray[y.clip(0, h-1), x.clip(0, w-1)]
        good &= (value > 20) & (value < 240)
        if good.sum() < max(35, 0.5 * len(ref)):
            return None
        matrix, inliers = similarity(ref[good], q[good])
        if matrix is None or inliers.mean() < 0.58:
            return None
        anchors = ref[good][inliers.ravel() > 0]
        if np.any(np.ptp(anchors, axis=0) < [0.45*w, 0.45*h]):
            return None
        if not 0.90 < np.linalg.norm(matrix[0, :2]) < 1.10:
            return None
        paths[k] = q
        residual[k] = cv.transform(q[:, None], cv.invertAffineTransform(matrix))[:, 0] - ref
        valid &= good
    return paths[:, valid], residual[:, valid], ref[valid]


def spectrum(displacement):
    """Dominant vector sinusoid, explained power and agreement of both halves."""
    t = np.arange(len(displacement)) / FPS
    # Suppress slow drift. Gain at the low end of the search band is not unity.
    slow = cv.GaussianBlur(displacement, (1, 41), 0, sigmaY=0.32 * FPS,
                           borderType=cv.BORDER_REFLECT)
    v = displacement - slow
    v -= v.mean(axis=0)
    # Search outside the accepted band too, to reject stronger competing peaks.
    nfft = 600
    f = np.fft.rfftfreq(nfft, 1 / FPS)
    bins = np.where((f >= 0.4) & (f <= 5))[0]
    ft = np.fft.rfft(v * np.hanning(len(v))[:, None, None], n=nfft, axis=0)[bins]
    peak = f[bins[np.sum(abs(ft)**2, axis=2).argmax(axis=0)]]
    phasor = np.exp(-2j * np.pi * t[:, None] * peak)
    a, b = (2 * z.mean(axis=0) for z in np.split(v * phasor[..., None], 2))
    z = (a + b) / 2
    amp = np.linalg.norm(z, axis=1)
    fit = np.minimum(1, 0.5 * amp**2 / (np.mean(np.sum(v*v, axis=2), axis=0) + 1e-9))
    agreement = (2 * (a * b.conj()).real.sum(axis=1) /
                 ((abs(a)**2 + abs(b)**2).sum(axis=1) + 1e-9))
    for section in np.array_split(v * phasor[..., None], 3):
        part = 2 * section.mean(axis=0)
        consistency = 2 * (part * z.conj()).real.sum(axis=1) / (
            (abs(part)**2 + abs(z)**2).sum(axis=1) + 1e-9)
        agreement = np.minimum(agreement, consistency)
    return 60 * peak, amp, fit, agreement, v


def detect(frames, hr=None, roi=(0, 0, 1, 1), tracker=tracks):
    if len(frames) != WINDOW:
        raise ValueError("需要完整的 6 秒分析窗")
    if hr is not None and not LOW <= hr <= HIGH:
        raise ValueError("参考心率须在 45–150 次/分之间")
    h, w = frames[0].shape
    still = 0
    for prev, curr in zip(frames, frames[1:]):
        diff = cv.absdiff(prev[h//6:5*h//6:3,w//6:5*w//6:3],
                          curr[h//6:5*h//6:3,w//6:5*w//6:3])
        still = still+1 if diff.mean() < .12 else 0
        if still >= FPS:
            return Result("frozen")
    points = features(frames[WINDOW // 2])
    if points is None or len(points) < 60:
        return Result("texture")
    motion = tracker(frames, points)
    if motion is None:
        return Result("unstable")
    paths, d, ref = motion
    x, y, width, height = roi
    inside = np.all((ref >= [x*w, y*h]) & (ref < [(x+width)*w, (y+height)*h]), axis=1)
    count = int(inside.sum())
    if len(ref) < max(40, getattr(tracker, "min_fraction", .30) * len(points)) or count < 12:
        return Result("coverage", count)
    return score_paths(paths, d, ref, inside, hr)


def score_paths(paths, d, ref, inside, hr=None, diagnostics=None, shared_guard=False):
    count = int(inside.sum())
    bpm, amp, fit, agreement, signal = spectrum(d)
    band = (bpm >= LOW) & (bpm <= HIGH)
    if len(paths) < WINDOW:
        band &= bpm * len(paths) / (60 * FPS) >= 4
    if hr is not None:
        band &= abs(bpm - hr) <= TOLERANCE
    floor = max(0.12, 2.5 * np.median(amp))
    periodic = band & (amp >= 0.12) & (fit >= .40) & (agreement >= .70)
    if diagnostics is not None:
        diagnostics.update(floor_px=float(floor),band=int((band & inside).sum()),
                           periodic=int((periodic & inside).sum()),
                           histogram=np.histogram(bpm[inside],np.arange(20,311,10))[0].tolist())
    if periodic.mean() > .30:
        return Result("diffuse", count)
    eligible = (periodic & inside & (amp >= floor) & (amp <= 3.0)
                & (np.linalg.norm(np.diff(d, axis=0), axis=2).max(axis=0) < 2.5))
    strength = amp * fit * np.maximum(0, agreement)
    found = []
    for i in np.argsort(-strength):
        if not eligible[i]:
            continue
        distances = np.linalg.norm(ref - ref[i], axis=1)
        neighbors = np.where(eligible & (distances < 32) & (abs(bpm - bpm[i]) <= 6))[0]
        if len(neighbors) < 4:
            continue
        local = signal[:, neighbors]
        center = signal[:, i:i+1]
        corr = (local * center).sum(axis=(0, 2)) / np.sqrt(
            (local**2).sum(axis=(0, 2)) * (center**2).sum() + 1e-10)
        group = neighbors[corr >= .65]
        if len(group) < 4:
            continue
        xy = np.average(paths[:, group], weights=strength[group], axis=1)
        pos = xy[len(paths) // 2]
        if any(np.linalg.norm(s.xy[len(paths) // 2] - pos) < 66 for s in found):
            continue
        radius = int(np.clip(np.max(np.linalg.norm(ref[group] - pos, axis=1)) + 6, 18, 38))
        mean_signal = signal[:, group].mean(axis=1)
        sx, sy = mean_signal.T
        theta = 0.5 * np.arctan2(2*(sx*sy).sum(), (sx*sx-sy*sy).sum())
        axis = np.array([np.cos(theta), np.sin(theta)])
        found.append(Spot(xy, radius, np.median(bpm[group]), np.median(amp[group]),
                          np.median(fit[group]), len(group), (mean_signal*axis).sum(axis=1)))
        if len(found) == 3:
            break
    if shared_guard and found:
        kept,rejected=[],[]
        for s in found:
            veto,fraction,parts=shared_peak(ref,bpm,s.bpm,amp)
            if veto:
                rejected.append(dict(bpm=float(s.bpm),fraction=fraction,quadrants=parts,
                                     xy=s.xy[len(paths)//2].round(2).tolist(),radius=s.radius))
            else:
                kept.append(s)
        if diagnostics is not None:
            diagnostics['rejected']=rejected
        if not kept:
            return Result('shared',count)
        found=kept
    return Result("candidate" if found else "quiet", count, found)


def shared_peak(ref,peaks,bpm,amp):
    """Conservative veto for a dominant frequency spread over the field."""
    halves=ref>=np.median(ref,axis=0)
    quadrants=halves[:,0].astype(int)+2*halves[:,1]
    # Do not count numerical phase noise in nearly motionless background.
    same=(np.abs(peaks-bpm)<=6)&(amp>=.12)
    parts=sum(1 for q in range(4) if (quadrants==q).sum()>=12
              and same[quadrants==q].mean()>=.40)
    fraction=float(same.mean())
    return fraction>=.50 and parts>=3,fraction,parts
