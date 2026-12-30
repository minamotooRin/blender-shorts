#!/usr/bin/env python3
"""跟踪画面里的星点：拉远时它们只该越缩越小、从四边进来新的，不该有哪颗在画面里原地消失，也不该有哪颗原地冒出来。读层帧（没有颗粒，没压过）
  python films/duishi/tools/scan_stars.py out/640x360_30fps --fps 30 --range 216-273 --out 星点.csv
每一格量四样：亮点有几个；背景（画面中位数）多亮，0-255；这一格的亮点，隔 --gap 秒照画面宽的变化缩过去，还找得到的占几成；隔 --gap 秒后的亮点，放大回来原处本来就有光的占几成"""
import argparse, os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np, cv2
from scan_pops import Film, HERE, looks
@lru_cache(2)
def load(lay,f,fps): # 调过色的亮度，和减去四周以后的亮点
    from shortkit import grade
    F=Film(HERE); t=(f+.5)/fps; key=F.layers(t)[0][0]; p=Path(lay)/key/f'{f:06d}.exr'
    if not p.exists() or not p.stat().st_size: return None
    g=grade.grade(np.nan_to_num(grade.load(str(p))),**{**looks(F,key)(t-F.key[key]['t0']),'grain':0.}).mean(-1).astype(np.float32)*255
    if g.shape[1]>640: g=cv2.resize(g,(640,640*g.shape[0]//g.shape[1]),interpolation=cv2.INTER_AREA)
    return g,g-cv2.medianBlur(np.clip(g,0,255).astype(np.uint8),21).astype(np.float32)
def peaks(h,th=40.): y,x=np.nonzero((h>=cv2.dilate(h,np.ones((5,5))))&(h>th)); return x,y
def kept(h,x,y,r,th): # 这些位置附近 r 像素里有没有亮过 th 的
    m=cv2.dilate(h,np.ones((2*r+1,2*r+1))); i,j=np.round(y).astype(int),np.round(x).astype(int); ok=(i>2)&(j>2)&(i<h.shape[0]-3)&(j<h.shape[1]-3); return float((m[i[ok],j[ok]]>th).mean()) if ok.any() else np.nan
def job(a):
    cv2.setNumThreads(1); lay,f,n,fps=a; A,B=load(lay,f,fps),load(lay,f+n,fps)
    if A is None: return None
    (g,h),c=A,[(q-1)/2 for q in A[0].shape[::-1]]; x,y=peaks(h); r=[(f+.5)/fps,len(x),float(np.median(g)),float(g.mean()),np.nan,np.nan]
    if B is not None: F=Film(HERE); z=F.width((f+.5)/fps)/F.width((f+n+.5)/fps); u,v=peaks(B[1]); r[4]=kept(B[1],c[0]+(x-c[0])*z,c[1]+(y-c[1])*z,1,12.); r[5]=kept(h,c[0]+(u-c[0])/z,c[1]+(v-c[1])/z,2,8.)
    return r
def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__); ap.add_argument('layers'); ap.add_argument('--fps',type=float,default=30); ap.add_argument('--range',default='216-273'); ap.add_argument('--gap',type=float,default=2.); ap.add_argument('--jobs',type=int,default=os.cpu_count()); ap.add_argument('--out'); a=ap.parse_args(); u,v=map(float,a.range.split('-')); n=int(round(a.gap*a.fps))
    with ProcessPoolExecutor(a.jobs) as ex: R=[r for r in ex.map(job,[(a.layers,f,n,a.fps) for f in range(int(u*a.fps),int(v*a.fps))],chunksize=16) if r]
    if a.out: Path(a.out).write_text('秒,亮点数,背景,平均亮度,缩过去还在,原处本来有光\n'+'\n'.join(','.join(f'{x:.3f}' for x in r) for r in R),encoding='utf-8-sig')
    for r in R[::max(int(a.fps*2),1)]: print(f'{int(r[0]//60)}:{r[0]%60:04.1f}  亮点 {r[1]:5d}  背景 {r[2]:5.1f}  还在 {r[4]*100:3.0f}%  本来有光 {r[5]*100:3.0f}%')
if __name__=='__main__': main()
