#!/usr/bin/env python3
"""封面：八个竖条并排，从最小的弦到最大的宇宙网，每条取一帧正中附近的几列。不放片名。
  python films/duishi/cover/cover.py --peek                    打印要先渲的八帧的命令，4K
  python films/duishi/cover/cover.py                           拼图，写到 out/cover/：16:9 与 4:3，各有 4K 和 1080p，各存 PNG 和 JPG
  python films/duishi/cover/cover.py --frames 目录 --out 目录 --size 3840x2160,1920x1080
只依赖 numpy 和 pillow。改镜头、取景或明暗，只改下面的 STRIPS。"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image
FILM=Path(__file__).resolve().parent.parent
# 镜头，段内第几秒，亮度倍数，竖条中心离画面正中多少像素（按 3840 宽算，向右为正）：16:9 用前一个，4:3 的竖条窄些，用后一个
STRIPS=[('foam_storm', 5.4,  1.25,   0,   0),   # 弦
        ('electrons',  6.539, .95,   0,   0),   # 碳原子的电子云
        ('rods',       3.347, .92,   0,   0),   # 视杆细胞
        ('migration',  3.671, 1.,  -30, -30),   # 鲸母子，胸鳍要完整
        ('earth',      2.242, 1.35,  0,   0),   # 夜里的地球
        ('oort',       1.356, .95,   0, -20),   # 太阳和日球层
        ('galaxy',     3.764, 1.1,  90, 150),   # 银河系，左半边的旋臂，亮核贴着右缘
        ('web',        .635,  1.08,  0,   0)]   # 宇宙网
TONE={'electrons':(.10,1.18,1.12)}              # 压暗部、提反差：减去多少，乘多少，再取几次方
SIZES='3840x2160,1920x1080,2880x2160,1440x1080'
def name(k,s): return f'{k}_{s:05.2f}.png'      # 与 render.py --peek 的文件名一致
def load(d,k,s,ev):
    m=np.asarray(Image.open(d/name(k,s)).convert('RGB'),np.float32)/255
    if k in TONE: a,b,g=TONE[k]; m=np.clip((m-a)*b,0,1)**g
    return np.clip(m**2.2*ev,0,1)**(1/2.2)
def cover(F,aspect):
    """按原帧的高度拼一张，宽高比 aspect"""
    H,W=F[0].shape[:2]; e=[round(H*aspect*i/8) for i in range(9)]; o=[]
    for m,(k,s,ev,wide,narrow),a,b in zip(F,STRIPS,e,e[1:]):
        x=W//2+round((wide if aspect>1.5 else narrow)*W/3840)-(b-a)//2; o.append(m[:,x:x+b-a])
    return Image.fromarray((np.concatenate(o,1)*255+.5).clip(0,255).astype(np.uint8))
if __name__=='__main__':
    ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__)
    ap.add_argument('--frames',type=Path,default=FILM/'out'/'cover_4k'/'peek',help='八帧整幅 PNG 所在的目录'); ap.add_argument('--out',type=Path,default=FILM/'out'/'cover'); ap.add_argument('--size',default=SIZES); ap.add_argument('--peek',action='store_true',help='只打印渲这八帧的命令'); a=ap.parse_args()
    cmd='python films/duishi/render.py --peek '+' '.join(f'{k}@{s}' for k,s,*_ in STRIPS)+' --res 3840x2160 --gpu auto --out films/duishi/out/cover_4k'
    if a.peek: print(cmd); sys.exit()
    miss=[name(k,s) for k,s,*_ in STRIPS if not (a.frames/name(k,s)).exists()]
    if miss: sys.exit(f"{a.frames} 里缺 {'、'.join(miss)}。先渲这八帧：\n{cmd}")
    F=[load(a.frames,k,s,ev) for k,s,ev,*_ in STRIPS]; a.out.mkdir(parents=True,exist_ok=True); done={}
    if len({m.shape for m in F})>1: sys.exit('八帧的尺寸不一致，请用同一个 --res 重渲')
    for z in a.size.split(','):
        w,h=map(int,z.split('x')); q=round(w/h,4)
        if q not in done: done[q]=cover(F,w/h)
        im=done[q] if done[q].size==(w,h) else done[q].resize((w,h),Image.LANCZOS); f=a.out/f'cover_{w}x{h}'
        im.save(f'{f}.png',optimize=True); im.save(f'{f}.jpg',quality=95,subsampling=0); print(f'{f}.png',f'{f}.jpg',flush=True)
