"""A non-anatomical, textured motion phantom with known displacement."""
import cv2 as cv
import numpy as np

from detector import FPS

W, H = 640, 360


def generate(seconds=12, bpm=78, amplitude=1.15, mode="local", seed=55, stop=None,
             deformation=0.):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:H, :W].astype(np.float32)
    surface = np.full((H, W), 123., np.float32)
    for scale, contrast in ((2, 10), (6, 14), (20, 17), (50, 12)):
        grid = rng.normal(size=(H//scale, W//scale)).astype(np.float32)
        surface += contrast * cv.resize(grid, (W, H), interpolation=cv.INTER_CUBIC)
    # One circular deformation field, spatially separate from global camera jitter.
    envelope = np.exp(-((x-395)**2 + (y-169)**2) / (2*27**2))
    # Spatially smooth, independent of the pulse and global translation.
    warp_x = np.sin((x-395)/92) * np.cos((y-169)/110)
    warp_y = np.sin((y-169)/86) * np.cos((x-395)/120)
    if mode == "global":
        envelope = np.ones_like(x)
    if mode == "diffuse":
        envelope = np.sin(x/40)
    if mode == "light":
        envelope = np.zeros_like(x)
    for k in range(round(seconds * FPS)):
        t = k / FPS
        dx = 4*np.sin(1.7*t) + 0.75*np.cos(7.5*t)
        dy = 3*np.sin(1.6*t)
        pulse = amplitude*np.sin(2*np.pi*bpm/60*t)
        if (mode == "transient" and t > 2.4) or (stop is not None and t >= stop):
            pulse = 0
        ax, ay = x - dx - 0.42*pulse*envelope, y - dy - pulse*envelope
        if deformation:
            ax -= deformation * np.sin(t*2.1) * warp_x
            ay -= deformation * np.cos(t*2.4) * warp_y
        gray = cv.remap(surface, ax, ay, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
        if mode == "light":
            gray += 12*pulse
        gray += rng.normal(0, 1.2, size=gray.shape).astype(np.float32)
        color = cv.merge((gray*.83, gray, gray*1.27))
        yield np.clip(color, 0, 255).astype(np.uint8), (395+dx+.42*pulse, 169+dy+pulse)
