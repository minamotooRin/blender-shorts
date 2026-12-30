#!/usr/bin/env python3
"""量画面里的噪点：一格一换、眼睛看着在跳的那种细碎起伏，单位 0-255 的标准差。同一时刻分别量三样，就分得清噪点从哪来：
  层帧（没有颗粒，没压过）→ 渲染本身的噪点；加上颗粒 → 后期加的；成片解码出来 → 压制又加了或抹掉了多少
  python films/duishi/tools/scan_noise.py --layers out/1920x1080_60fps --fps 60 --film out/duishi_1920x1080_60fps.mp4
做法：取相邻两格，按时间表把后一格缩放到前一格的画面宽，只留细纹（高斯 1.6 像素以下）相减，除以根号二。画面里在动的东西也会留下差，所以每张分成 48×27 块，取安静的那三成块的中位数。
60 帧时颗粒两格才换一次，取换颗粒的那一对（隔两格）。"""
import argparse, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, cv2
from scan_pops import Film, HERE, looks, video
def fine_(a): a=a[...,1].astype(np.float32)*255; k=a.shape[1]/1920; return a-cv2.GaussianBlur(a,(0,0),1.6*k)
def pair(F,a,b,ta,tb): # 相邻两格细纹之差：安静的三成块的中位数，和全部块的中位数；另给这张的亮度中位数。背景里的星空不一定跟着画面缩小，所以逐块取几种对法里最合得上的一种
    h,w=a.shape[:2]; z=F.width(ta)/F.width(tb); A=fine_(a); E_=[]
    for q in (1.,z,z**.5,z**.25,z**.75): # 不动、完全跟着缩、只跟一部分（远处的星移得慢）
        m=cv2.warpAffine(b.astype(np.float32),np.float32([[q,0,(1-q)*(w-1)/2],[0,q,(1-q)*(h-1)/2]]),(w,h),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE); d=(A-fine_(m))/np.sqrt(2); E_.append(np.sqrt(cv2.resize(d*d,(48,27),interpolation=cv2.INTER_AREA)))
    e=np.min(E_,0)[2:-2,3:-3]; g=cv2.resize(a[...,1],(48,27),interpolation=cv2.INTER_AREA)[2:-2,3:-3]*255; o=np.sort(e.ravel()); return float(np.median(o[:len(o)*3//10])),float(np.median(o)),float(np.median(g))
def job(x):
    from shortkit import grade
    cv2.setNumThreads(1); t,fps,lay,film=x; F=Film(HERE); st=max(int(round(fps/30)),1); f=int(t*fps)//st*st+st-1; g=f+1; key=F.layers(t)[0][0]; r=[t,key]      # f 与 g 分属两份颗粒
    if lay:
        p=[Path(lay)/key/f'{i:06d}.exr' for i in (f,g)]
        if not all(q.exists() and q.stat().st_size for q in p): return None
        L=looks(F,key); t0=F.key[key]['t0']; I=[np.nan_to_num(grade.load(str(q))) for q in p]; T=[(i+.5)/fps for i in (f,g)]
        for k in (0.,grade.GRAIN): r+=pair(F,*[grade.grade(im.copy(),seed=int(u*30+1e-6),**{**L(u-t0),'grain':k}) for im,u in zip(I,T)],*T)[:3 if not k else 2]
    if film:
        c=cv2.VideoCapture(film); w,h=int(c.get(3)),int(c.get(4)); c.release(); it=video(film,w,h,f,fps); a,b=next(it).copy(),next(it).copy(); it.close(); r+=pair(F,a,b,(f+.5)/fps,(g+.5)/fps)[:2 if lay else 3]
    return r
def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__); ap.add_argument('--layers'); ap.add_argument('--film'); ap.add_argument('--fps',type=float,default=60); ap.add_argument('--step',type=float,default=2.); ap.add_argument('--range',default='1-306'); ap.add_argument('--jobs',type=int,default=os.cpu_count()); ap.add_argument('--out'); a=ap.parse_args(); u,v=map(float,a.range.split('-'))
    with ProcessPoolExecutor(a.jobs) as ex: R=[r for r in ex.map(job,[(float(t),a.fps,a.layers,a.film) for t in np.arange(u,v,a.step)]) if r]
    H=['秒','镜头']+(['渲染·安静处','渲染·全幅','亮度','加颗粒·安静处','加颗粒·全幅'] if a.layers else [])+(['成片·安静处','成片·全幅'] if a.film else [])+([] if a.layers else ['亮度']); L=[','.join(H)]+[','.join([f'{r[0]:.1f}',r[1],*[f'{x:.2f}' for x in r[2:]]]) for r in R]; print('\n'.join(L)); a.out and Path(a.out).write_text('\n'.join(L),encoding='utf-8-sig')
if __name__=='__main__': main()
