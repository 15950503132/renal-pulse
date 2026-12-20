"""Strict native-pixel, constant-cadence FFmpeg I/O for V5."""
import json
import shutil
import subprocess
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
import numpy as np
import imageio_ffmpeg as ff

FFMPEG=ff.get_ffmpeg_exe()
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)


def probe(src,start=0,duration=None):
    exe=Path(FFMPEG)
    probe=exe.with_name('ffprobe'+exe.suffix)
    if not probe.is_file():
        probe=shutil.which('ffprobe')
    if not probe:raise RuntimeError('高清模式需要 ffprobe，请使用 super 环境')
    def read(*options):
        return subprocess.check_output([str(probe),'-v','error','-select_streams','v:0',
                                        *options,'-of','json',str(src)],creationflags=FLAGS)
    streams=json.loads(read('-show_entries','stream=width,height,r_frame_rate,avg_frame_rate,start_time,nb_frames:stream_side_data=rotation'))['streams']
    if not streams:raise ValueError('未发现视频流')
    meta=streams[0]
    w,h=meta['width'],meta['height']
    if w<1920 or h<1080:
        raise ValueError(f'当前原片 {w}×{h}，高清模式要求至少 1920×1080，不会放大低清片。可选择 V4。')
    if w%2 or h%2 or max(w,h)>4096 or h>w or w/h>3:
        raise ValueError('当前高清模式支持偶数边长的横屏 1080p 至 4K，最长边 4096')
    if any(d.get('rotation',0)!=0 for d in meta.get('side_data_list',[])):
        raise ValueError('请使用已正确旋转的横屏原片')
    try:
        rate=Fraction(meta['r_frame_rate'])
        if not 20<=rate<=60:rate=Fraction(meta['avg_frame_rate'])
    except (KeyError,ValueError,ZeroDivisionError):
        raise ValueError('无法确定拍摄帧率')
    if not 20<=rate<=60:raise ValueError('高清模式支持 20 至 60 帧/秒恒定帧率')
    fps=float(rate)
    origin=float(meta.get('start_time',0))
    # Sort presentation timestamps to account for B-frame reordering.
    end='' if duration is None else str(origin+start+duration+1)
    interval=['-read_intervals',f'{max(0,origin+start-1)}%{end}'] if start or duration is not None else []
    expected=int(meta.get('nb_frames',0)) if not interval else 0
    for attempt in range(3):
        packets=json.loads(read(*interval,'-show_entries','packet=pts_time'))['packets']
        if not expected or len(packets)==expected:break
        time.sleep(.2)
    else:
        raise ValueError('视频声明的帧数与实际时间戳数量不符')
    t=np.sort(np.array([float(p['pts_time'])-origin for p in packets if 'pts_time' in p]))
    t=t[t>=start-1e-6]
    if duration is not None:t=t[t<start+duration-1e-6]
    if len(t)<2*round(fps*3):raise ValueError('此起点后没有完整的 6 秒窗口')
    if t[0]-start>1.1/fps or np.max(np.abs((t-t[0])*fps-np.arange(len(t))))>.12:
        raise ValueError('时间戳不连续或帧率可变，高清模式拒绝插帧，请选用连续恒帧率原片')
    return (w,h),rate,float(t[0]),len(t)


def frames(src,size,start,count):
    w,h=size
    cmd=[FFMPEG,'-nostdin','-v','error','-xerror','-ss',str(max(0,start-.00001)),
         '-threads','3','-noautorotate','-i',str(src),'-map','0:v:0','-an',
         '-frames:v',str(count),'-vsync','0','-pix_fmt','bgr24','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,creationflags=FLAGS) as p:
        try:
            for i in range(count):
                raw=p.stdout.read(w*h*3)
                if len(raw)!=w*h*3:raise OSError(f'原片解码在第 {i} 帧提前结束')
                yield np.frombuffer(raw,np.uint8).reshape(h,w,3)
            if p.wait():raise OSError('FFmpeg 原片解码失败')
        finally:
            if p.poll() is None:p.terminate()


@contextmanager
def encode(path,size,rate,count):
    w,h=size
    cmd=[FFMPEG,'-nostdin','-loglevel','error','-xerror','-n','-f','rawvideo','-pix_fmt','bgr24',
         '-s',f'{w}x{h}','-r',str(rate),'-i','pipe:0','-frames:v',str(count),'-an','-vcodec','libx264','-threads','4',
         '-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,creationflags=FLAGS) as p:
        def send(f):
            if f.shape!=(h,w,3) or f.dtype!=np.uint8:raise ValueError('回放画幅或类型不匹配')
            data=f.tobytes()
            if p.stdin.write(data)!=len(data):raise OSError('编码器没有收到完整帧')
        try:
            yield send
        finally:
            p.stdin.close()
        if p.wait():raise OSError('高清回放编码失败')
