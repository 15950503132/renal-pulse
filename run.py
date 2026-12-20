"""Command line entry point."""
import argparse
from datetime import datetime
from pathlib import Path

from pipeline import analyze, encode
from phantom import W, H, generate


def demo(out, progress=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    source = out/"phantom.mp4"
    with encode(source, (W, H)) as send:
        for frame, _ in generate(16, stop=8):
            send(frame)
    folder = out/"review"
    rows = analyze(source, folder, synthetic=True, hr=78, progress=progress)
    return folder, rows


def main():
    p = argparse.ArgumentParser(description="离线研究用局部周期运动检测")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="生成并检测合成测试片")
    mode.add_argument("--video", type=Path, help="原速视频路径")
    p.add_argument("--out", type=Path, help="新建输出目录")
    p.add_argument("--hr", type=float, help="片段对应的参考心率（次/分）")
    p.add_argument("--start", type=float, default=0, help="起始秒数")
    p.add_argument("--duration", type=float, help="分析秒数，默认至结尾")
    p.add_argument("--roi", type=float, nargs=4, default=(0, 0, 1, 1),
                   metavar=("X", "Y", "W", "H"), help="归一化搜索范围")
    args = p.parse_args()
    out = args.out or Path("results")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.demo:
        out, rows = demo(out)
    else:
        rows = analyze(args.video, out, args.start, args.duration, args.hr, args.roi)
    print(out.resolve()/"index.html", len(rows), "windows")


if __name__ == "__main__":
    main()
