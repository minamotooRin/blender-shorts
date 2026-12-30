#!/usr/bin/env python3
"""同一部片子出了另一种画幅、帧率以后，拿它和已经看过的那一版从头到尾比一遍。
  python films/duishi/tools/check_film.py 看过的一版.mp4 新的一版.mp4
两部各自缩小，新的那部把落在同一个三十分之一秒里的几帧取平均，再逐刻比：
1. 明暗、色彩：每一刻平均亮度差多少；缩小以后逐点差多少（按中位数和最大值）；
2. 闪烁：每一帧与前后两帧平均的差。平滑的运动里，帧率高到 k 倍，这个差约小到 k² 分之一；闪烁不会变小，所以比值接近或超过 1 的那一段有东西在闪。
每段一行，要看的标 ←；另列差得最多的二十个时刻。只读不写。"""
import subprocess, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(HERE.parents[1]),str(HERE/'tools')]
from shortkit.stage import Film; from scan_pops import exe
W,H=320,180
def read(p):
    """逐帧送出 (H,W,3)，0-1"""
    q=subprocess.Popen([exe(),'-nostdin','-v','error','-i',str(p),'-an','-fps_mode','passthrough','-vf',f'scale={W}:{H}:flags=area','-f','rawvideo','-pix_fmt','rgb48le','-'],stdout=subprocess.PIPE,bufsize=W*H*6)
    while len(b:=q.stdout.read(W*H*6))==W*H*6: yield np.frombuffer(b,'<u2').reshape(H,W,3).astype(np.float32)/65535
    q.wait()
def rate(p): import cv2; q=cv2.VideoCapture(str(p)); f=q.get(cv2.CAP_PROP_FPS); q.release(); return int(round(f))
def wobble(a,b,c): return float(np.abs(b-(a+c)/2).mean())
def group(p,k): # 每 k 帧一组：平均画面、这一组里的闪烁
    z=[]; keep=[]; w=[]
    for x in read(p):
        keep=(keep+[x])[-3:]; w.append(wobble(*keep) if len(keep)==3 else 0.); z.append(x)
        if len(z)==k: yield sum(z)/k,float(np.median(w)) if k>1 else w[0]; z,w=[],[]
def main():
    A,B=map(Path,sys.argv[1:3]); f0,f1=rate(A),rate(B); k=f1//f0; assert f1==k*f0,(f0,f1); F=Film(HERE); R={}; T=[]; n=0
    for i,((u,a),(v,b)) in enumerate(zip(group(A,1),group(B,k))):
        t=(i+.5)/f0; n=i+1
        if t>=F.seconds: break
        lu,lv=float(u.mean()),float(v.mean()); d=np.abs(u-v).max(-1); r=(lv-lu,float(np.median(d)),float(np.percentile(d,99)),a,b,lu); R.setdefault(F.layers(t)[0][0],[]).append(r); T.append((abs(r[0])*2+r[1],t,r))
    print(f'{A.name}（{f0} 帧）对 {B.name}（{f1} 帧），比了 {n} 个时刻\n{"":14s}亮度差 平均/最大（0-255）   逐点差 中位/99%（0-255）   闪烁之比（平滑运动应当约为 {1/k**2:.2f}，大于 .8 要看）'); bad=[]
    for key in [q['key'] for q in F.shots if q['key'] in R]:
        q=np.array(R[key]); m=q[:,0]*255; w=float(np.median(q[:,4])/max(np.median(q[:,3]),4e-5)); f=abs(m).max()>4 or np.median(q[:,1])*255>3 or (k>1 and w>.8 and np.median(q[:,4])>2e-4); f and bad.append(key)
        print(f'{key:14s}{m.mean():+6.2f} / {m[np.argmax(abs(m))]:+6.2f}          {np.median(q[:,1])*255:5.2f} / {np.median(q[:,2])*255:6.2f}          {w:5.2f}'+('   ←' if f else ''))
    print('要看图判断的：','、'.join(bad) or '没有'); print('差得最多的时刻：'+'  '.join(f'{int(t//60)}:{t%60:05.2f} 亮度 {r[0]*255:+.1f}' for _,t,r in sorted(T,key=lambda q:-q[0])[:20]))
if __name__=='__main__': main()
