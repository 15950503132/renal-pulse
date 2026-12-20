"""Local desktop launcher. Analysis runs in a background thread."""
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from datetime import datetime
from pathlib import Path

from pipeline import analyze, validate

ROOT = Path(__file__).resolve().parent


def main():
    win = tk.Tk()
    win.title("组织搏动复核 · 离线研究")
    win.option_add("*Font", ("Microsoft YaHei UI", 10))
    box = ttk.Frame(win, padding=22)
    box.grid(sticky="nsew")
    win.columnconfigure(0, weight=1)
    box.columnconfigure(1, weight=1)
    ttk.Label(box, text="组织搏动复核", font=("Microsoft YaHei UI", 17, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(box, text="仅用于离线研究。黄圈仅示运动，不能确认或排除动脉，不可用于手术决策。",
              foreground="#8a4b06").grid(row=1, column=0, columnspan=3, pady=(5, 14), sticky="w")
    values = []
    for i, (label, initial) in enumerate([("原速视频", ""), ("起始秒数", "0"),
            ("时长（秒）", "16"), ("参考心率", ""), ("搜索区域", "0 0 1 1")], 2):
        ttk.Label(box, text=label).grid(row=i, column=0, pady=5, padx=(0, 12), sticky="w")
        var = tk.StringVar(value=initial)
        values.append(var)
        ttk.Entry(box, textvariable=var, width=50).grid(row=i, column=1, sticky="ew")
    def browse():
        name = filedialog.askopenfilename(title="选择已脱敏的连续原速视频",
            filetypes=[("视频", "*.mp4 *.mkv *.avi *.mov *.m4v"), ("全部", "*.*")])
        if name:
            values[0].set(name)
    ttk.Button(box, text="选择文件", command=browse).grid(row=2, column=2, padx=(8, 0))
    for i, tip in enumerate(["≥ 6，空为全部", "次/分，可空"], 4):
        ttk.Label(box, text=tip).grid(row=i, column=2, padx=(8, 0))
    def pick_region():
        try:
            from hd_picker import show
            show(win,values[0].get().strip(),float(values[1].get()),values[4])
        except Exception as err:
            messagebox.showerror("高清选区",str(err))
    ttk.Button(box,text="高清框选肾门",command=pick_region).grid(row=6,column=2,padx=(8,0))
    ttk.Label(box, text="左、上、宽、高均为 0–1 比例。默认全图，换片后请重新框选。结果保存在 results。").grid(
        row=7, column=0, columnspan=3, pady=8, sticky="w")
    state = tk.StringVar(value="V5 需要至少 1920×1080 的恒帧率原片。较低分辨率可选择 V4。")
    ttk.Label(box, textvariable=state, foreground="#086358").grid(
        row=8, column=0, columnspan=3, pady=8, sticky="w")
    messages = queue.Queue()
    mode = ttk.Combobox(box,state="readonly",values=["复数小波 · 局部相位","非刚性光流 + VIP20K","原始光流",
                                                     "V4 · 大运动补偿 + 局部相位 + 器械排除",
                                                     "V5 · 高清相位分析（原片 ≥ 1080p）",
                                                     "V6.1 · 实验性融合（空心率为盲检）"])
    mode.current(4)
    mode.bind("<<ComboboxSelected>>",lambda e:state.set(
        "V6.1 需 ≥1080p。参考心率留空为盲检，输入后启用锁相，可能增加误圈。" if mode.current()==5 else
        "V5 需要至少 1920×1080 的恒帧率原片。较低分辨率可选择 V4。" if mode.current()==4 else "请选择文件。"))
    mode.grid(row=9,column=1,sticky="ew",padx=8)
    def worker(path, folder, options, method):
        try:
            def progress(text):
                messages.put(("status", text))
            if method==5:
                from v61_run import single
                progress("V6.1 · 相位增强、有效视野与融合")
                single(path,folder,*options,progress=progress)
            elif method==4:
                from hd_run import single
                progress("V5 · 核查原片尺寸与时间戳")
                single(path,folder,*options,progress=progress)
            elif method==3:
                from v4_run import single
                progress("V4 · 估计组织位移与器械遮挡")
                single(path,folder,*options,progress=progress)
            elif method==0:
                from phase_run import single
                progress("复数小波 · 局部相位")
                single(path,folder,*options,progress=progress)
            elif method==1:
                from fusion_run import single
                single(path,folder,*options,progress=progress)
            else:
                analyze(path, folder, *options, synthetic=path.resolve()==(ROOT/"synthetic/phantom.mp4").resolve(),
                        progress=progress)
            messages.put(("done", folder))
        except Exception as err:
            messages.put(("error", str(err)))
    def poll():
        while not messages.empty():
            kind, value = messages.get()
            if kind == "status":
                state.set("正在分析    " + value)
                continue
            run.config(state="normal")
            if kind == "done":
                state.set("已完成    results / "+value.name)
                os.startfile(str(value/"index.html"))
            else:
                state.set("分析未完成")
                messagebox.showerror("检查输入", value)
            return
        win.after(150, poll)
    def start():
        video, seconds, length, bpm, area = [v.get().strip() for v in values]
        try:
            path = Path(video)
            if not path.is_file():
                raise ValueError("请先选择一个本地视频文件")
            options = (float(seconds), float(length) if length else None,
                       float(bpm) if bpm else None, tuple(map(float, area.split())))
            validate(*options)
        except ValueError as err:
            messagebox.showerror("检查输入", str(err))
            return
        folder = ROOT/"results"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        state.set("正在解码，请保持本窗口打开…")
        run.config(state="disabled")
        threading.Thread(target=worker, args=(path, folder, options, mode.current())).start()
        poll()
    ttk.Button(box, text="查看合成示例", command=lambda: os.startfile(
        str(ROOT/"synthetic/review/index.html"))).grid(row=9, column=0, pady=5)
    run = ttk.Button(box, text="开始分析", command=start)
    run.grid(row=9, column=2)
    ttk.Button(box,text="查看相位与光流对照报告",command=lambda: os.startfile(
        str(ROOT/"phase_review/index.html"))).grid(row=10,column=0,columnspan=2,pady=6)
    ttk.Button(box,text="光流报告",command=lambda: os.startfile(
        str(ROOT/"fusion_results/index.html"))).grid(row=10,column=2,pady=6)
    ttk.Button(box,text="查看 V4 运动补偿、器械排除与压力测试",command=lambda: os.startfile(
        str(ROOT/"v4_results/index.html"))).grid(row=11,column=0,columnspan=3,pady=6,sticky="ew")
    ttk.Button(box,text="查看 V5 高清报告与原始画面对照",command=lambda: os.startfile(
        str(ROOT/"hd_review/index.html"))).grid(row=12,column=0,columnspan=3,pady=6,sticky="ew")
    ttk.Button(box,text="查看 1080p / 4K 局部分析与轮廓导出",command=lambda: os.startfile(
        str(ROOT/"hd_focus/index.html"))).grid(row=13,column=0,columnspan=3,pady=6,sticky="ew")
    ttk.Button(box,text="查看 V6 / V6.1 检测视频与实验对照",command=lambda: os.startfile(
        str(ROOT/"v6_results/index.html"))).grid(row=14,column=0,columnspan=3,pady=6,sticky="ew")
    win.mainloop()


if __name__ == "__main__":
    main()
