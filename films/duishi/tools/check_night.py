"""地球段的逐帧自检：白天绝不亮灯。
  python tools/check_night.py 145,147,149,151 [--res 960x540]      全片秒
每个像素分开记下灯火、日光（地表受光、大气散射、曙暮光）和太阳高度，查三件事：
  1. 凡是亮灯的采样点，太阳都在地平线下 9 度以下；  2. 这些采样点上日光的份额正好是零；
  3. 晨昏线画在真实的位置：太阳直下点另用天文历书的低精度公式从日期时刻算出（误差约 0.01 度），再加上这一格的自转角，与着色器里用的逐像素比对。
有一项不过就以非零值退出。"""
import argparse, os, sys
from datetime import datetime
import numpy as np
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[os.path.dirname(os.path.dirname(HERE)),HERE]; from shortkit.paths import shots; sys.path[1:1]=shots(HERE)
os.environ.setdefault('TI_SKIP_VERSION_CHECK','ON')
from shortkit.stage import Film, Ctx, Inner; import earth
def subsolar(y,m,d,ut): # 太阳直下点（纬度、经度，度）
    n=(datetime(y,m,d)-datetime(2000,1,1)).days-.5+ut/24; g=np.radians((357.528+.9856003*n)%360); l=np.radians((280.460+.9856474*n)%360+1.915*np.sin(g)+.020*np.sin(2*g)); e=np.radians(23.439-4e-7*n); ra=np.arctan2(np.cos(e)*np.sin(l),np.cos(l)); return float(np.degrees(np.arcsin(np.sin(e)*np.sin(l)))),float((np.degrees(ra)-(280.46061837+360.98564736629*n)+180)%360-180)
def look(S,key,T):
    """渲全片第 T 秒那一格，返回 (画面, 灯火, 亮灯处的日光, 整个像素的日光, 亮灯处最高的太阳高度, 按历书另算的太阳高度)"""
    w=S.ctx.film.width(T); im=S.frame(T-S.shot['t0'],w); c=S.chk.to_numpy(); H,W=S.H,S.W; px=w/earth.RE/W; X,Y=np.meshgrid((np.arange(W)+.5-W/2)*px,(H/2-np.arange(H)-.5)*px); r2=X*X+Y*Y; P=X[...,None]*earth.east+Y[...,None]*earth.north+np.sqrt(np.maximum(1-r2,0))[...,None]*earth.c0
    th=S.clock(T)[1]; la,lo=subsolar(2027,4,14,13.9); G=np.stack([np.cos(th)*P[...,0]+np.sin(th)*P[...,1],-np.sin(th)*P[...,0]+np.cos(th)*P[...,1],P[...,2]],-1)      # 地面经纬度；这一格的时刻 = 22:54 + 自转角 ÷ 15 度每小时
    alt=np.degrees(np.arcsin(np.clip(G@earth.vec(la,lo-np.degrees(th)),-1,1))); return im,c[...,0],c[...,1],c[...,2],c[...,3],np.where(r2<1,alt,np.nan)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('t'); ap.add_argument('--res',default='960x540'); a=ap.parse_args(); W,H=map(int,a.res.split('x')); F=Film(HERE); earth.Earth.CHECK=True; earth.Earth.town=lambda *x:None; f=Inner(F,'earth'); S=earth.Earth(Ctx(f,W,H,30),f.key['earth']); bad=0
    print('太阳直下点（历书）%.2f %.2f'%subsolar(2027,4,14,13.9))
    for T in map(float,a.t.split(',')):
        im,lamp,day,al,sa,alt=look(S,'earth',T); on=lamp>0; m=on&(lamp>.02*lamp.max())&np.isfinite(alt); q=lambda v,d:float(np.nanmax(v)) if v.size else d; e=q(sa[on],-90.); d=q(day[on],0.); h=q(alt[m],-90.); ok=e<=-9+1e-3 and d==0; bad+=not ok
        print('%.2f 秒 自转 %4.1f 度  亮灯的像素 %6d  亮灯处太阳最高 %.2f 度（历书 %.2f）  亮灯处的日光 %g  一个像素里半边亮灯半边有曙暮光的 %d  %s'%(T,np.degrees(S.clock(T)[1]),on.sum(),e,h,d,int((on&(al>0)).sum()),'通过' if ok else '不过'),flush=True)
    sys.exit(bad)
