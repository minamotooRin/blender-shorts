"""银河：盘面正对镜头。暖金银心、尘埃带、蓝白星团与洋红星云；背景铺满银晕恒星与远方星系。
恒星和气体来自 sims/gal_movie.py 的引力与流体模拟；模拟时刻 610 百万年就是定稿样张里的那个银河。
画面中心不动，银心在它右下方八千秒差距处；银盘绕着银心慢慢转，银幕 1 秒约 150 万年。转动从星云那一段就开始了，快慢在 spin.py 里统一管。"""
import numpy as np
from shortkit import lens; from shortkit.stage import Shot
from gal_disc import Disc; from gal_field import deep, KPC, C; from spin import Spin, GC
LOOK={'galaxy':{'ev':.3,'contrast':1.13,'sat':1.2}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'}}
S=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
class Galaxy(Shot):
    def setup(s): s.d=Disc(s.ctx.cache/'gal_movie.npz'); s.g=deep(s.ctx.cache,-6,-3); s.sp=Spin(s.ctx.film)
    def paint(s,T,w,bg=1.): # T：全片秒数
        W,H,K=s.W,s.H,s.K; fw=w/KPC; s.d.rot,G=s.sp.at(T); X,Y=lens.grid(W,H,fw,-G[0],-G[1]); px=W/fw; rgb,tau,warm=s.d.render(s.sp.clock(T),X,Y,px,K,fw)
        if bg>0: veil=.6*np.clip(1-warm.clip(0,1)*1.5,0,1)+.4*np.exp(-tau); o=np.zeros_like(rgb); s.g.paint(o,fw/W); o*=(veil*np.clip(1-warm*3,.0,1))[...,None]; s.d.halos(o,X,Y,px,K,veil); rgb+=o*bg+C(.0030,.0036,.0062)*bg
        b=np.minimum(rgb,6); return rgb+lens.blur(b,9*K)*.07+lens.blur(b,45*K)*.06
    def frame(s,t,w): return s.paint(s.ctx.film.real(s.shot['t0']+t),w)
make=Galaxy
