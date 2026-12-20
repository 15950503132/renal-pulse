"""Screen paired ATLAS hemicolectomy clips with kidney or major artery labels."""
import argparse
import csv
import itertools
from collections import Counter
from pathlib import Path
import json
import subprocess
import imageio_ffmpeg as ff
from fractions import Fraction
from pipeline import analyze
from atlas_tracker import sequential
from detector import tracks


def clips(root):
    with (root/'priority_frames.csv').open(encoding='utf-8-sig') as f:
        table = list(csv.DictReader(f))
    for (vid, clip), group in itertools.groupby(table, lambda row: (row["video"], row["clip"])):
        rows = list(group)
        src = root/'raw_data'/'hemicolectomy'/(vid+'.mp4')
        kidney, artery = [[int(row[key] or 0)>0 for row in rows] for key in ("kidney_pixels","artery_pixels")]
        if not (any(kidney) or any(artery)) or not src.exists() or len(rows)<150:
            continue
        metadata = subprocess.check_output([str(Path(ff.get_ffmpeg_exe()).with_name("ffprobe.exe")),
            "-loglevel","error","-select_streams","v:0","-show_entries","stream=avg_frame_rate",
            "-of","default=nw=1:nk=1",str(src)])
        fps = float(Fraction(metadata.decode().strip()))
        interval = max(1,int(fps/15))
        ids = [int(row["index"]) for row in rows]
        if len(rows)*interval/fps < 6 or ids!=list(range(ids[0],ids[-1]+1)):
            continue
        name = vid+'_'+str(int(clip.split('_')[-1]))
        yield src,name,ids[0]*interval/fps,len(rows)*interval/fps,sum(kidney),sum(artery),sum(k and a for k,a in zip(kidney,artery))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--adjacent",action="store_true")
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=False,parents=True)
    with (opt.out/"selection.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow("clip start_s seconds kidney_frames artery_frames both_frames windows unstable coverage quiet diffuse candidate frozen texture".split())
        for src,name,start,duration,k,a,b in clips(opt.root):
            rows=analyze(src,opt.out/name,start,duration,tracker=sequential if opt.adjacent else tracks,
                         progress=lambda s:None)
            counts=Counter(r["status"] for r in rows)
            print(name,len(rows),counts,flush=True)
            writer.writerow([name,start,duration,k,a,b,len(rows)]+[counts[key] for key in ("unstable","coverage","quiet","diffuse","candidate","frozen","texture")])
            f.flush()
