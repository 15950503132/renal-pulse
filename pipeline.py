"""Bounded-memory local video processing and research overlays."""
import csv
import json
import math
import os
import shutil
from fractions import Fraction
from contextlib import contextmanager, closing
from functools import lru_cache
from pathlib import Path
import subprocess

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from detector import detect, tracks, Result, STATUS, FPS, WINDOW, STEP, LOW, HIGH
from report import write_report

WIDTH = 640
PAD = (WINDOW - STEP) // 2
GOLD = (20, 205, 255)


def decode(path, args, params):
    """Check process status and close both ends of the decoder pipe."""
    # ASF input seeks can land on the next keyframe, causing fps to pad
    # several seconds with a frozen image. Decode from zero and trim instead.
    if Path(path).suffix.lower() in ('.wmv','.asf') and '-ss' in args:
        seek=args.index('-ss')
        start=float(args[seek+1])
        args=args[:seek]+args[seek+2:]
        params=list(params)
        vf=params.index('-vf')+1
        params[vf]=params[vf].replace(',scale=',f',trim=start={start},setpts=PTS-STARTPTS,scale=')
    exe = Path(ff.get_ffmpeg_exe())
    probe = exe.with_name("ffprobe" + exe.suffix)
    if not probe.is_file():
        probe = shutil.which("ffprobe")
    if not probe:
        # Some standalone imageio-ffmpeg wheels only ship the ffmpeg executable.
        yield from ff.read_frames(str(path), pix_fmt="bgr24",
                                  input_params=args, output_params=params)
        return
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    raw = subprocess.check_output(
        [str(probe), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate", "-of", "json", str(path)],
        creationflags=flags)
    info = json.loads(raw)["streams"]
    if not info:
        raise ValueError("找不到视频流")
    src = info[0]
    try:
        fps = float(Fraction(src["avg_frame_rate"]))
    except (ValueError, ZeroDivisionError, KeyError):
        raise ValueError("视频帧率未知，请检查文件")
    h = 2 * round(src["height"] * WIDTH / (2 * src["width"]))
    yield {"fps": fps, "size": (WIDTH, h)}
    opts = list(params)
    opts[1] = opts[1].replace(":-2", f":{h}")
    cmd = [str(exe), "-nostdin", "-v", "error", "-xerror", *args, "-noautorotate",
           "-i", str(path), "-map", "0:v:0", *opts, "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    size = WIDTH * h * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, creationflags=flags) as proc:
        try:
            while True:
                frame = proc.stdout.read(size)
                if not frame:
                    break
                if len(frame) != size:
                    raise OSError("解码得到不完整的视频帧")
                yield frame
            if proc.wait():
                raise OSError("FFmpeg 解码失败，请检查原片")
        finally:
            if proc.poll() is None:
                proc.terminate()


@contextmanager
def encode(path, size):
    w, h = size
    args = [ff.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
            "-i", "-", "-an", "-vcodec", "libx264", "-threads", "4", "-preset", "veryfast",
            "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    p = subprocess.Popen(args, stdin=subprocess.PIPE,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        def send(frame):
            if frame.shape != (h, w, 3) or frame.dtype != np.uint8:
                raise ValueError("编码尺寸错误")
            p.stdin.write(frame.tobytes())
        yield send
    finally:
        try:
            p.stdin.close()
        finally:
            code = p.wait()
    if code:
        raise OSError("FFmpeg 编码失败，请检查磁盘空间及 libx264 支持")


def validate(start, duration, hr, roi):
    if not math.isfinite(start) or start < 0:
        raise ValueError("起始时间应为非负秒数")
    if duration is not None and (not math.isfinite(duration) or duration < WINDOW/FPS):
        raise ValueError("分析时长至少 6 秒")
    if hr is not None and not LOW <= hr <= HIGH:
        raise ValueError("参考心率仅支持 45–150 次/分")
    x, y, w, h = roi
    if not (0 <= x < x+w <= 1 and 0 <= y < y+h <= 1):
        raise ValueError("ROI 为相对左上角坐标及宽高，范围 0–1，且不能超出画面")


@lru_cache(None)
def banner(status, synthetic):
    im = Image.new("RGB", (WIDTH, 44), "#102730")
    draw = ImageDraw.Draw(im)
    fontfile = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    if fontfile.exists():
        font = ImageFont.truetype(str(fontfile), 16)
        label = "合成测试" if synthetic else "离线研究"
        draw.text((14, 10), label + "   /   " + STATUS[status], font=font,
                  fill="#ffcd14" if status == "candidate" else "#dfefed")
        draw.text((391, 10), "仅示运动  ·  不用于手术决策", font=font, fill="#dce9eb")
    else:
        draw.text((12, 15), ("SYNTHETIC" if synthetic else "OFFLINE") + " / " + status.upper()
                  + "     MOTION ONLY - NO CLINICAL USE", fill="white")
    return cv.cvtColor(np.array(im), cv.COLOR_RGB2BGR)


def overlay(image, result, k, synthetic):
    out = np.vstack([image, banner(result.status, synthetic)])
    for idx, spot in enumerate(result.spots, 1):
        x, y = np.rint(spot.xy[k]).astype(int)
        r = spot.radius
        for color, pen in [((20, 38, 40), 4), (GOLD, 2)]:
            cv.circle(out, (x, y), r, color, pen, cv.LINE_AA)
        tx, ty = min(x+r, WIDTH-73), max(22, y-r+4)
        cv.rectangle(out, (tx, ty-18), (tx+69, ty+4), (23, 39, 45), -1)
        cv.putText(out, f"{idx} | {spot.bpm:.0f}", (tx+4, ty), cv.FONT_HERSHEY_SIMPLEX,
                   .45, GOLD, 1, cv.LINE_AA)
    return out


def describe(t, result):
    data = dict(t=t, status=result.status, tracks=result.tracks, spots=[])
    for spot in result.spots:
        x, y = spot.xy[len(spot.xy)//2]
        data["spots"].append(dict(x=round(float(x), 1), y=round(float(y), 1),
                                  radius=spot.radius, bpm=round(float(spot.bpm), 1),
                                  amplitude=round(float(spot.amplitude), 3),
                                  fit=round(float(spot.fit), 3), support=spot.support,
                                  trace=[round(float(v), 4) for v in spot.trace]))
    return data


def analyze(path, out, start=0., duration=None, hr=None, roi=(0, 0, 1, 1),
            synthetic=False, progress=print, tracker=tracks):
    validate(start, duration, hr, roi)
    path, out = Path(path), Path(out)
    if not path.is_file():
        raise FileNotFoundError(path)
    cv.setNumThreads(4)
    args = ["-ss", str(start)] if start else []
    params = ["-vf", f"fps={FPS},scale={WIDTH}:-2", "-threads", "2"]
    if duration is not None:
        params.extend(["-t", str(duration)])
    reader = decode(path.resolve(), args, params)
    with closing(reader):
        meta = next(reader)
        if not 12 <= meta.get("fps", 0) <= 240:
            raise ValueError("无法确认帧率或帧率不在支持范围 12–240 fps")
        w, h = meta["size"]
        if w != WIDTH or not 160 <= h <= 1280:
            raise ValueError("不支持该画幅比例")
        out.mkdir(parents=True, exist_ok=False)
        records, buffer, grays = [], [], []
        config = dict(start=start, hr=hr, roi=roi, width=w, height=h, fps=FPS,
                      source_fps=meta["fps"], synthetic=synthetic, window_s=WINDOW/FPS,
                      step_s=STEP/FPS, analysis_version="1.0", tracker=tracker.__name__)
        edge = Result("edge")
        preview = None
        with encode(out/"overlay.mp4", (w, h+44)) as send:
            for i, raw in enumerate(reader):
                frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                buffer.append(frame)
                grays.append(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))
                if i < PAD:
                    send(overlay(frame, edge, 0, synthetic))
                if len(buffer) < WINDOW:
                    continue
                result = detect(grays, hr, roi, tracker=tracker)
                t = (i + 1 - WINDOW//2)/FPS
                records.append(describe(t, result))
                progress(f"{start+t:.2f} s    {STATUS[result.status]}    {len(result.spots)}")
                for k in range(PAD, PAD+STEP):
                    marked = overlay(buffer[k], result, k, synthetic)
                    if k == WINDOW//2 and (preview is None or (not preview and result.spots)):
                        cv.imencode(".png", marked)[1].tofile(str(out/"preview.png"))
                        preview = bool(result.spots)
                    send(marked)
                del buffer[:STEP], grays[:STEP]
            if not records:
                raise ValueError("所选片段不足 6 秒，请核对起点和视频长度")
            for frame in buffer[PAD:]:
                send(overlay(frame, edge, 0, synthetic))
        config["duration"] = (i+1)/FPS
    (out/"analysis.json").write_text(json.dumps(dict(config=config, windows=records),
                                                indent=2), encoding="utf-8")
    with (out/"windows.csv").open("w", encoding="utf-8-sig", newline="") as f:
        keys = ["x", "y", "radius", "bpm", "amplitude", "fit", "support"]
        writer = csv.writer(f)
        writer.writerow(["source_center_s", "clip_center_s", "status", "tracks", "id"] + keys)
        for r in records:
            for j, s in enumerate(r["spots"] or [{}], 1):
                writer.writerow([round(start+r["t"], 3), r["t"], r["status"], r["tracks"],
                                 j if s else ""] + [s.get(key, "") for key in keys])
    write_report(out, config, records)
    return records
