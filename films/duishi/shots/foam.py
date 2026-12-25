"""时空起伏与荒原。普朗克尺度没有观测，也没有公认的完整理论；这里只转译一件事：几何的起伏随尺度减小而增大（约为 普朗克长度/尺度）。
做法：几何画成层层折叠的半透明薄膜，是跨尺度噪声的零值面；每个倍频只在波长与画面宽度可比时出现，所以可以一直拉远下去。一盏侧光穿过它，像从深水里看光。"""
import numpy as np, taichi as ti
from scipy.interpolate import PchipInterpolator
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
LOOK={'foam_storm':{'ev':.22,'contrast':1.36},'foam_desert':{'ev':.22,'contrast':1.36}}
@ti.data_oriented
class Sheets(Silver):
    def __init__(s,*a,**k): super().__init__(*a,**k); s.P=ti.field(ti.f32,8)   # L, 时间, 幅度, 稀疏度, 细化倍数, 上界
    @ti.func
    def field(s,p,px,near): # (膜一, 膜二, 孔, 起伏)：先弯曲坐标，再取两族膜；膜附近才加细一层的褶皱（到像素尺度）与穿孔。各层只靠种子错开，变焦才有同一个中心
        L,T=s.P[0],s.P[1]; p*=s.P[4]; px*=s.P[4]; w=v2(0.,0.); r=v4(0.,0.,1.,0.); q=v3(0.,0.,0.); u=0.
        for c in range(6):
            lo=-3.; hi=1.1; hh=1.; z=T*.5; sd=900+800*c
            if c==2: q=v3(w[0],w[1],w[0]*w[1])*.42
            if c==2 or c==3: lo=-4.6; hh=1.12; z=T*(c-2); sd=31+26*(c-2)
            if c==4: lo=-9.; hi=-2.2; hh=.92; z=T*.7
            if c==5: lo=-5.2; hi=-1.2; hh=.75; z=T*.6
            if c>3 and ti.min(ti.min(ti.abs(r[0]),ti.abs(r[1]-.12)),ti.abs(r[0]+.52))>near: break
            v=zoomw(p,q if c<4 else v3(0.,0.,0.),L,sd,z,lo,hi,hh,px)
            if c<2: w[c]=v
            elif c<4: r[c-2]=v
            elif c==4: u=v*.05
            else: r[2]=v
        r[2]+=.55*w[0]-.30*w[1]+.24-s.P[3]*.7; r[3]=w[0]; r[0]+=u; r[1]+=u-.12; return r
    @ti.func
    def dens(s,p,px): c=s.film(p,px); return v2(c[0],c[1])
    @ti.func
    def film(s,p,px): # (密度, 朝向, 离膜还有多远)
        """膜是噪声的零值面；两族膜相交处是细丝，穿孔的边缘收成亮边。沿光方向偏一点再取一次，得到膜的朝向"""
        th=.0058+px*2.0; ta=th*1.35; e=.0015+px*.7; d=0.; free=0.; f=0.; m1=0.; m2=0.; g0=v2(0.,0.); W=0.
        for it in range(2):
            g=s.field(p+it*e*v3(-.803,.421,.421),px,.10+2.4*ta)
            if it==0:
                free=ti.min(ti.min(ti.abs(g[0]),ti.abs(g[1])),ti.abs(g[0]+.52))-.05-2.*ta; g0=v2(g[0],g[1]); m1=ti.exp(-(g[0]/th)**2)+.5*ti.exp(-((g[0]+.52)/th)**2); m2=ti.exp(-(g[1]/ta)**2)*.8; W=m1+m2; h=g[2]; d=.010*ss(-.3,.6,g[3])+W*(.10+ss(-.02,.10,h)*.55+ti.exp(-((h-.10)/.10)**2)*1.5)+m1*m2*5.
                if W<.02: break
            else: f=ti.max(ti.min(((g[0]-g0[0])*m1+(g[1]-g0[1])*m2)/(W+1e-4)/(e*13.),1.),-1.)
        return v3(d*s.P[2]*ss(-s.zh,-s.zh*.75,p[2])*(1-ss(s.P[5]-.07,s.P[5],p[2])),f,free)
    @ti.kernel
    def march(s,sig:ti.f32,key:ti.f32,amb:ti.f32,rim:ti.f32,zf:ti.f32,coc:ti.f32,fog:ti.f32,lam:ti.f32): # 与 Silver.march 相同，只是在远离膜的空处迈大步，省下的步数用来把膜走细
        dz=2*s.zh/s.steps
        for y,x in s.img:
            p0=v2((x+.5-s.W/2)/s.W,(s.H/2-y-.5)/s.W); j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); T=1.; Cc=0.; Z=0.; A=1e-6; z=s.zh-j*dz; h=dz
            for k in range(s.steps):
                px=1./s.W+coc*ti.abs(z-zf); p=v3(p0[0],p0[1],z); d=s.film(p,px); h=ti.max(ti.max(dz,.25*(.0058+px*2.)),ti.min(d[2]/6.,.030))
                if d[0]>2e-3:
                    a=1-ti.exp(-d[0]*sig*h); f=ti.abs(d[1]); u=.5+.5*d[1]; sh=.30+.70*f+rim*u*f*f; l=s.gs(s.Lt,p); am=s.gs(s.Am,p); g=ti.exp(-(s.zh-z)*fog); e=T*a; Cc+=e*(key*l*sh+amb*am)*g; Z+=e*z; A+=e; T*=1-a
                    if T<.006: break
                z-=h
                if z<-s.zh: break
            s.img[y,x]=v4(Cc,1-T,Z/A,T)
class Foam(Shot):
    """第 10 秒以前，花纹严格按画面宽度后退。荒原里没有任何能辨认大小的东西，真实的退速是每秒三个数量级，照拍只剩放射状拖影；
    所以花纹只用能看清的速度后退：先加快，再慢慢停住，同时越来越细、越来越淡，从近处一层层往深处沉。"""
    def setup(s):
        lumen.init(); s.v=Sheets(s.W,s.H,zh=.28,steps=int(np.clip(110+170*s.W/1920,110,420))); f=s.ctx.film; l=lambda T:float(np.log2(f.width(T)/1e-35)); s.l=l; s.l0=l(10.)
        s.dl=PchipInterpolator([10.,10.9,11.9,13.1,14.4,15.6,18.],[(l(10.)-l(9.95))/.05,2.15,2.5,1.45,.50,.16,.10]).antiderivative()
    def L(s,T): return s.l(T) if T<=10 else s.l0+float(s.dl(T)-s.dl(10.))
    def shoot(s,t): T=s.shot['t0']+t; d=.25/s.ctx.fps; f=s.ctx.film; return lens.zoomblur(np.asarray(s.frame(t,f.width(T)),np.float32),2.**(s.L(T+d)-s.L(T-d)))
    def frame(s,t,w):
        T=s.shot['t0']+t; calm=float(lens.sm(0.,12.5,np.log10(w/1e-33))); sink=float(lens.sm(10.6,14.6,T))
        for i,x in enumerate((s.L(T),T*.42,.030+.970*(1-calm)**1.7,.42*calm,1+1.9*sink,.28-.33*sink)): s.v.P[i]=x
        im=s.v.render(sig=30.,key=3.6,amb=.09,ms=.16,rim=1.6,zf=.10-.20*sink,coc=.0095,fog=3.4)
        X,Y=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); base=(.020+.004*calm)*(1.1-.45*np.hypot(X+.25,Y)); o=silver(im[...,0]+base*im[...,3]); m=float(np.log(.225)*(1-lens.sm(11.8,15.8,T))+np.log(.062)*lens.sm(11.8,15.8,T)); return o*float(np.clip((np.exp(m)/max(o.mean(),1e-4))**.6,.6,1.7))   # 底片密度大致稳住，自然起伏只留四成
make=Foam
