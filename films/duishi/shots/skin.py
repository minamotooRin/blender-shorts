"""鲸皮：从眼睛四周退到半个头，画面单位厘米。鲸的身体、皮肤、眼睛与母子一段是同一个模型、同一套着色（whales.py），眼周的几何与肤色和鲸眼一段是同一套（eyeskin.py），所以没有贴片、没有边框；
这里只添上从皮肤上流下去的薄水和水珠，水珠里的甲藻偶尔闪一下蓝光。藤壶见 barnacles.py。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot, Ctx; from shortkit.tix import *; import whales
LOOK={'skin':[[0,{'ev':.55,'contrast':1.13,'sat':1.08}],[3.5,{'ev':.55,'contrast':1.15,'sat':1.}]]}
SIMS={'eye_decal':{'script':'sims/eye_decal.py','args':['{cache}/eye_decal.npz'],'makes':'eye_decal.npz','deps':['shots/s14_eye.py','shots/eyeskin.py']},'whale_wake':{'script':'sims/whale_wake.py','args':['{cache}/whale_wake.npz'],'makes':'whale_wake.npz','deps':['shots/s16_whales.py','shots/humpback.py']}}
@ti.data_oriented
class Skin(Shot):
    def setup(s):
        lumen.init(); i=lumen.init; lumen.init=lambda *a:None      # 鲸的模块里不要再初始化一次显卡
        try: s.wh=whales.make(Ctx(s.ctx.film,s.W,s.H,s.ctx.fps,s.ctx.q),s.ctx.film.key['whales'])
        finally: lumen.init=i
        f=lambda:ti.Vector.field(3,ti.f32,(s.H,s.W)); s.b,s.o=f(),f(); s.lb=ti.field(ti.f32,(s.H,s.W))
    @ti.func
    def film(s,p,T): # 一股股往下流的薄水
        q=v2(p[0]*.26+.9*noise3(v3(p*.09,T*.20),166)+.25*noise3(v3(p*.31,T*.4),144),p[1]*.075+T*.42); return ridge2(q,167,3,.5)
    @ti.kernel
    def over(s,w:ti.f32,T:ti.f32):
        px=w/s.W; L=v3(-.74,.36,.56).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for y,x in s.o:
            p=v2((x+.5)*px-w/2,s.H*px/2-(y+.5)*px); c=s.b[y,x]; lit=sat(s.lb[y,x]/.16); far=ss(15.,25.,(p*(1+.10*noise2(p*.12,150))).norm())      # 眼睛四周二十厘米与鲸眼一段完全一样，水流从外面才开始看得见
            # 流动的薄水：只在水脊上留下细碎的月光
            f0=s.film(p,T); e=.10; gx=(s.film(p+v2(e,0.),T)-f0)/e; gy=(s.film(p+v2(0.,e),T)-f0)/e; wet=far; n=v3(-gx*.16+.12*noise3(v3(p*.7,T*.8),168),-gy*.10+.12*noise3(v3(p*.7+7.,T*.8),169),1.).normalized(); m=ss(.62,.90,f0)*wet*sat(.35+1.3*noise2(p*.11+v2(0.,T*.05),148)); H=ti.max((n+v3(-.36,.18,0.)*(.45+.4*lit)).normalized().dot(Hv),0.); c=c*(1-.10*m)+(ti.pow(H,320.)*.62+ti.pow(H,30.)*.035)*m*(.10+.90*lit)*v3(1.,.97,.90)*ss(260.,60.,w)
            # 水珠：挂在皮肤上慢慢滑落；个别里面有发光的甲藻
            for lay in range(2):
                sc=1.25 if lay==0 else .50; q=p*sc+v2(0.,T*.045*(1+lay)); cc,dv=worley2(q,171+lay*5,.85); rr=(.05+.62*ti.max(cc[2]-.84,0.))*(1. if cc[2]>.84 else 0.)*sat(1.7-px*sc*7.)*far*sat(.35+1.4*noise2(p*.09,147)); d=dv.norm()
                if rr>0. and d<rr*2.2:
                    u=-dv/rr; dd=u.norm(); ins=ss(1.,.84,dd); body=c*(1.10-.42*u.dot(v2(L[0],L[1])))+v3(.05,.075,.105)*ss(.55,1.,dd)*sat(u.dot(v2(-L[0],-L[1]))+.2)*lit; hl=ti.exp(-(u-v2(-.42,.30)).norm_sqr()/.020)*1.5; id=ti.cast(cc[2]*9e4,ti.i32); a=T*.55+rnd2(id,3,4)*9.; fz=ti.floor(a); ph=a-fz; on=(1. if rnd2(id,ti.cast(fz,ti.i32),8)>.86 else 0.)*ti.exp(-ph*4.5)*(1-ti.exp(-ph*40.))
                    c=mix(c*mix(1.,.84,ss(1.8,1.,dd)*lit),body+hl*(.10+.9*lit)*v3(1.,.97,.9)*.8,ins); c+=v3(.015,.24,.42)*on*(ti.exp(-dd*dd*5.)*1.3+.16*ti.exp(-dd*dd*.8))
            s.o[y,x]=c
    def frame(s,t,w):
        u=w*100; b=s.wh.frame(t-s.shot['seconds'],w).astype(np.float32); k=float(1-lens.sm(5.2,6.6,t))
        if k<=0: return b
        s.b.from_numpy(b); s.lb.from_numpy(lens.blur(b.mean(-1),2.2/u*s.W)); s.over(u,t+5.); return (b*(1-k)+s.o.to_numpy()*k).astype(np.float32)
make=Skin
