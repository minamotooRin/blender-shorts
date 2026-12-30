#!/usr/bin/env python3
"""找“一明一暗来回闪”的东西。scan_pops.py 只找凭空出现、不再变回去的突变，来回闪的会被它抵消掉；新旧代码逐帧相比也看不出来，因为两边闪得一模一样。
  python films/duishi/tools/scan_flicker.py 成片.mp4                  查成片
  python films/duishi/tools/scan_flicker.py out/1920x1080_60fps/cascade   查某一段的层帧（没有颗粒，也没压过，最准）
  python films/duishi/tools/scan_flicker.py out/1920x1080_60fps --jobs 16 逐段查全部层帧
做法：每次取 .8 秒，按时间表把各帧缩放到同一个画面宽，画面里钉住不动的东西就对齐了；先抹掉颗粒，再逐点看明暗随时间的频谱。
物体自己的动作慢，能量随频率一路往下掉；闪烁是一个孤零零的峰。报出每处的频率、幅度（峰到峰，0-255）和峰有多突出。60 帧能看到每秒 30 次以内的，30 帧只能看到 15 次以内的"""
import argparse, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, cv2
import scan_pops as sp; from scan_pops import Film, HERE, video, layers
W,H=480,270; LO=5.5      # 只看每秒 5.5 次以上的；再慢的分不清是闪还是动
def align(I,wid): # 对齐到中间一帧；进出画面的边缘记为 nan
    r=wid[len(wid)//2]/wid; return np.stack([cv2.warpAffine(a,np.float32([[z,0,(1-z)*(W-1)/2],[0,z,(1-z)*(H-1)/2]]),(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=np.nan) for a,z in zip(I,r)])
def window(I,wid,fps): # 返回 [(幅度, 突出, 频率, x, y, 画面占比)]
    n=len(I); O=align(I,wid); bad=np.isnan(O).any(0); O=np.nan_to_num(O); t=np.linspace(-1,1,n); B=np.stack([t**k for k in range(4)],1); O=(O.reshape(n,-1)-B@(np.linalg.pinv(B)@O.reshape(n,-1))); w=np.hanning(n); A=np.abs(np.fft.rfft(O*w[:,None],axis=0))/w.sum()*4; f=np.fft.rfftfreq(n,1/fps); A=A.reshape(-1,H,W); A[:,bad]=0      # A：峰到峰
    P=np.stack([np.maximum(cv2.resize(cv2.blur((a*a).astype(np.float64),(20,20)),(48,27),interpolation=cv2.INTER_AREA),0) for a in A]); k=np.flatnonzero((f>=LO)&(f<=fps/2-.6)); R=[]      # 按 20×20 一块求能量
    for _ in range(4):
        q=P[k]; ref=np.stack([np.minimum(np.median(P[max(j-7,2):j-2],0) if j-2>2 else np.inf,np.inf) for j in k]); hi=np.stack([np.median(P[j+3:j+8],0) if j+3<len(P) else np.zeros(P.shape[1:]) for j in k]); s=np.sqrt(q/(np.maximum(ref,hi)+.02)); z=np.sqrt(q)*np.clip((s-1.6)/2,0,1); i=np.unravel_index(z.argmax(),z.shape)
        if z[i]<=.4: break
        m=z[i[0]]>.5*z[i]; R.append((float(np.sqrt(q[i])),float(s[i]),float(f[k[i[0]]]),(i[2]+.5)/48,(i[1]+.5)/27,float(m.mean()))); y,x=np.mgrid[:27,:48]; P[:,(np.hypot(x-i[2],y-i[1])<7)|m]=0
    return R
def seq(F,it,fps,name,keep): # 依次送入 (帧号, 0-1 的画面)
    n=int(round(.8*fps)); I=[]; G=[]; o=[]
    for f,v in it:
        if G and f!=G[-1]+1: I,G=[],[]
        I.append(cv2.GaussianBlur(cv2.resize(v,(W,H),interpolation=cv2.INTER_AREA)[...,1]*255,(0,0),1.3).astype(np.float32)); G.append(f)
        if len(I)==n:
            wd=np.array([F.width((g+.5)/fps) for g in G]); mid=(G[0]+n/2)/fps
            if keep(mid) and max(wd.max()/wd[n//2],wd[n//2]/wd.min())<1.9: o+=[(mid,name(mid),*r) for r in window(np.stack(I),wd,fps)]
            I,G=I[n//2:],G[n//2:]
    return o
def job(x):
    p,fps,a,b,f0=x; cv2.setNumThreads(1); F=Film(HERE); nm=lambda t:'|'.join(k for k,_ in F.layers(t)); p=Path(p)
    if p.is_dir(): return seq(F,layers(p,F,fps,960,[a,b]),fps,lambda t:p.name,lambda t:True)
    def it():
        for i,v in enumerate(video(p,960,540,a,fps)):
            if a+i>=b: break
            yield f0+a+i,v
    return seq(F,it(),fps,nm,lambda t:True)
def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__); ap.add_argument('src',nargs='+'); ap.add_argument('--fps',type=float,default=60); ap.add_argument('--start',type=float,nargs='*',default=[0.]); ap.add_argument('--range'); ap.add_argument('--jobs',type=int,default=os.cpu_count()); ap.add_argument('--top',type=int,default=40); ap.add_argument('--out'); a=ap.parse_args(); F=Film(HERE); X=[]; fps=a.fps; n=int(round(.8*fps)); rg=[float(x) for x in a.range.split('-')] if a.range else [0.,1e9]
    for i,p in enumerate(map(Path,a.src)):
        if p.is_dir():
            for d in ([p] if any(p.glob('[0-9]*.exr')) else sorted(x for x in p.iterdir() if x.is_dir() and x.name in F.key and any(x.glob('[0-9]*.exr')))):
                g=sorted(int(q.stem) for q in d.glob('[0-9]*.exr')); X+=[(str(d),fps,max(c/fps,rg[0]),min((c+5*n)/fps,rg[1]),0) for c in range(g[0],g[-1]+1,4*n+n//2) if c/fps<rg[1] and (c+5*n)/fps>rg[0]]
        else: q=cv2.VideoCapture(str(p)); N=int(q.get(7)); f0=int(round((a.start+[0.]*99)[i]*fps)); X+=[(str(p),fps,c,min(c+13*n,N),f0) for c in range(0,N,12*n+n//2)]
    with ProcessPoolExecutor(a.jobs) as ex: R=[r for o in ex.map(job,X) for r in o]
    R.sort(key=lambda r:-r[2]*min(r[3]/4,2)); K=[]
    for r in R: # 同一处连着几个窗口都报，合成一条
        q=next((q for q in K if q['name']==r[1] and abs(q['f']-r[4])<2.6 and np.hypot(q['x']-r[5],q['y']-r[6])<.25 and q['a']-1.3<r[0]<q['b']+1.3),None)
        if q: q['a'],q['b']=min(q['a'],r[0]),max(q['b'],r[0])
        else: K.append(dict(a=r[0],b=r[0],name=r[1],amp=r[2],s=r[3],f=r[4],x=r[5],y=r[6],m=r[7]))
    L=[f"{q['a']-.4:7.1f}–{q['b']+.4:5.1f} 秒  {q['name']:<20} 每秒 {q['f']:4.1f} 次  明暗差 {q['amp']:5.1f}/255  峰高出两旁 {q['s']:4.1f} 倍  在 ({q['x']:.2f},{q['y']:.2f})  占画面 {q['m']*100:4.1f}%" for q in K]
    print('\n'.join(L[:a.top])); a.out and Path(a.out).write_text('\n'.join(L),encoding='utf-8')
if __name__=='__main__': main()
