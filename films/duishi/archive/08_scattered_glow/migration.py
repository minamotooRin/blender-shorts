"""夜里的大迁徙：画面宽 30 到 600 米。母子缩成一团发光的尾迹，浮游动物从深处升到水面，鱼群每次转身都划出一层蓝绿光。"""
import numpy as np, taichi as ti
from shortkit import lens; from shortkit.tix import v3; import nightsea, whale_motion as wm
LOOK={'migration':[[0,{'ev':.55,'contrast':1.15,'sat':1.}],[7.8,{'ev':.65,'contrast':1.15,'sat':1.}]]}
SIMS={'whale_wake':{'script':'sims/whale_wake.py','args':['{cache}/whale_wake.npz'],'makes':'whale_wake.npz','deps':['shots/s16_whales.py','shots/humpback.py','shots/whale_motion.py']}}
@ti.data_oriented
class Migration(nightsea.NightSea):
    @ti.kernel
    def sea(s,px:ti.f32,ox:ti.f32,oy:ti.f32,sub:ti.f32,t:ti.f32,plk:ti.f32):
        for y,x in s.img:
            a=v3(0.,0.,0.)
            for sy in range(s.SS):
                for sx in range(s.SS): X=(x+(sx+.5)/s.SS)*px-px*s.W/2; Y=px*s.H/2-(y+(sy+.5)/s.SS)*px; a+=s.water(X+ox,Y+oy,px/s.SS,sub,t,plk,1.)
            s.img[y,x]=a/(s.SS*s.SS)
    def frame(s,t,w):
        px=w/s.W; T=s.ctx.film.key['whales']['seconds']+t; tr=wm.tref(s.ctx.film); off=(wm.travel(T)-wm.travel(tr))*wm.HEAD; ox,oy=float(off[0]),float(off[1]); tau=1.6*t; sub=s.bands(tau,px/s.SS); g=float(lens.sm(-.5,3.5,t)); s.sea(px,ox,oy,sub,tau,.25+.75*g); out=s.img.to_numpy(); out+=s.lights(t,w,ox*.0,oy*.0,1.)
        im,PW=s.whales(T,w); out=s.paste(out,im,PW,w); b=np.minimum(out,5); return (out+lens.blur(b,s.W*.006)*.06+lens.blur(b,s.W*.03)*.05).astype(np.float32)
make=Migration
