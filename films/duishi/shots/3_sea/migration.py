"""夜里的大迁徙：画面宽 30 到 600 米。母子越来越小，周围的鲸群、海豚、饵球一一从边缘进来；鱼群每次转身都划出一道蓝绿光。"""
import numpy as np, taichi as ti
from shortkit import lens; from shortkit.tix import v3; import nightsea, pelagic, whale_motion as wm
LOOK={'migration':[[0,{'ev':.55,'contrast':1.15,'sat':1.}],[7.8,{'ev':.65,'contrast':1.15,'sat':1.}]]}
SIMS={'whale_wake':{'script':'sims/whale_wake.py','args':['{cache}/whale_wake.npz'],'makes':'whale_wake.npz','deps':['shots/stills/s16_whales.py','shots/2_whale/humpback.py','shots/2_whale/whale_motion.py']}}
@ti.data_oriented
class Migration(nightsea.NightSea):
    @ti.kernel
    def sea(s,px:ti.f32,ox:ti.f32,oy:ti.f32,sub:ti.f32,t:ti.f32,plk:ti.f32):
        for y,x in s.img:
            a=v3(0.,0.,0.)
            for sy in range(s.SS):
                for sx in range(s.SS): u=x+(sx+.5)/s.SS; v=y+(sy+.5)/s.SS; X=u*px-px*s.W/2; Y=px*s.H/2-v*px; a+=s.water(X+ox,Y+oy,px/s.SS,sub,t,plk,1.,u/s.W,v/s.H)
            s.img[y,x]=a/(s.SS*s.SS)
    def frame(s,t,w):
        px=w/s.W; T=s.T0+t; o=pelagic.off(T)-pelagic.off(wm.tref(s.ctx.film)); tau=1.6*t; sub=s.bands(tau,px/s.SS); plk=float(lens.sm(np.log(24.),np.log(70.),np.log(w))); A=s.lights(t,T,tau,w,o,plk,1.); s.sea(px,float(o[0]),float(o[1]),sub,tau,plk); out=s.img.to_numpy()      # 与母子一段套合时荧光从零起，随画面张开渐显
        out=s.paste(out,s.whales(T),w); out=out*(1-A[...,3:])+A[...,:3]; b=np.minimum(out,5); return (out+lens.blur(b,s.W*.006)*.06+lens.blur(b,s.W*.03)*.05).astype(np.float32)
make=Migration
