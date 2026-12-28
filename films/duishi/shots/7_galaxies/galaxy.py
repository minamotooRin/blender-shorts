"""银河：盘面正对镜头。暖金银心、尘埃带、蓝白星团与洋红星云；背景铺满银晕恒星与远方星系。
恒星和气体来自 sims/gal_movie.py 的引力与流体模拟；模拟时刻 610 百万年就是定稿样张里的那个银河。
画面中心始终是太阳，银心在它右下方八千秒差距处；银盘绕着银心慢慢转，银幕 1 秒约 150 万年。"""
import numpy as np
from shortkit import lens; from shortkit.stage import Shot
from gal_disc import Disc; from gal_field import deep, KPC, C
LOOK={'galaxy':{'ev':.3,'contrast':1.13,'sat':1.2}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'}}
GC=(6.885,-4.452)   # 银心相对太阳的投影位置，kpc
S=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
def clock(t): x=np.clip(t/3.,0,1); return 600+1.5*(3.*(x**3-x**4/2)+max(t-3.,0))   # 段内秒 → 模拟时刻（百万年）；开头静止，与“旋臂”相接，随后匀速
class Galaxy(Shot):
    def setup(s): s.d=Disc(s.ctx.cache/'gal_movie.npz'); s.g=deep(s.ctx.cache,-6,-3)
    def paint(s,t,w,bg=1.):
        W,H,K=s.W,s.H,s.K; fw=w/KPC; X,Y=lens.grid(W,H,fw,-GC[0],-GC[1]); px=W/fw; rgb,tau,warm=s.d.render(clock(t),X,Y,px,K)
        if bg>0: veil=.6*np.clip(1-warm.clip(0,1)*1.5,0,1)+.4*np.exp(-tau); o=np.zeros_like(rgb); s.g.paint(o,fw/W); o*=(veil*np.clip(1-warm*3,.0,1))[...,None]; s.d.halos(o,X,Y,px,K,veil); rgb+=o*bg+C(.0030,.0036,.0062)*bg
        b=np.minimum(rgb,6); return rgb+lens.blur(b,9*K)*.07+lens.blur(b,45*K)*.06
    def frame(s,t,w): return s.paint(t,w)
make=Galaxy
