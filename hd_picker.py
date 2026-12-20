"""Tk rectangle picker on the first window centre. Never infers renal anatomy."""
import tkinter as tk
from tkinter import ttk
from contextlib import closing
from pathlib import Path
from PIL import Image,ImageTk
import cv2 as cv
from hd_video import probe,frames


def preview(src,start,max_size):
    if not Path(src).is_file():raise ValueError('请先选择本地高清原片')
    if not 0<=start<float('inf'):raise ValueError('请检查起始秒数')
    size,rate,t,n=probe(src,start,6.2)
    stamp=t+round(3*float(rate))/float(rate)
    with closing(frames(src,size,stamp,1)) as reader:
        frame=next(reader)
    ratio=min(max_size[0]/size[0],max_size[1]/size[1],1)
    w,h=[round(v*ratio) for v in size]
    thumb=cv.resize(frame,(w,h),interpolation=cv.INTER_AREA)
    return Image.fromarray(cv.cvtColor(thumb,cv.COLOR_BGR2RGB)),stamp,size


def show(parent,src,start,var):
    im,t,size=preview(src,start,(min(1100,int(.84*parent.winfo_screenwidth())),int(.70*parent.winfo_screenheight())))
    win=tk.Toplevel(parent)
    win.title('V5 · 手动选择肾门研究区域')
    win.transient(parent)
    win.grab_set()
    ttk.Label(win,text=f'原片 {size[0]} × {size[1]}　{t:.3f} 秒　拖动框选研究区域，建议为组织移动留出余量。').pack(pady=8)
    w,h=im.size
    canvas=tk.Canvas(win,width=w,height=h,highlightthickness=0,cursor='crosshair')
    canvas.pack()
    photo=ImageTk.PhotoImage(im,master=win)
    canvas.photo=photo
    canvas.create_image(0,0,anchor='nw',image=photo)
    box=canvas.create_rectangle(0,0,w,h,outline='#4efbff',width=3)
    try:
        x,y,rw,rh=map(float,var.get().split())
        canvas.coords(box,x*w,y*h,(x+rw)*w,(y+rh)*h)
    except ValueError:pass
    coords=tk.StringVar()
    def read():
        x,y,u,v=canvas.coords(box)
        return min(x,u),min(y,v),abs(x-u),abs(y-v)
    def note():
        x,y,a,b=read()
        coords.set(f'原图选区　左上 ({round(x*size[0]/w)}, {round(y*size[1]/h)})　宽 {round(a*size[0]/w)}　高 {round(b*size[1]/h)} px')
    anchor=[0,0]
    def begin(e):
        anchor[:]=[e.x,e.y]
        draw(e)
    def draw(e):
        canvas.coords(box,*anchor,min(w,max(0,e.x)),min(h,max(0,e.y)))
        note()
    def accept():
        x,y,a,b=read()
        if min(a,b)<2:
            coords.set('请拖出矩形选区')
            return
        # Round inward so a box touching the border always remains valid.
        import math
        var.set(' '.join(str(math.floor(v*1000000)/1000000) for v in (x/w,y/h,a/w,b/h)))
        win.destroy()
    def reset():
        canvas.coords(box,0,0,w,h)
        note()
    canvas.bind('<Button-1>',begin)
    canvas.bind('<B1-Motion>',draw)
    canvas.bind('<ButtonRelease-1>',draw)
    note()
    bar=ttk.Frame(win,padding=8)
    bar.pack(fill='x')
    ttk.Label(bar,textvariable=coords).pack(side='left')
    for label,fn in [('使用选区',accept),('取消',win.destroy),('恢复全图',reset)]:
        ttk.Button(bar,text=label,command=fn).pack(side='right',padx=4)
    win.bind('<Escape>',lambda event:win.destroy())
