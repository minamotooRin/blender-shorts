"""时空起伏与荒原。普朗克尺度没有观测，也没有公认的完整理论；这里只转译一件事：几何的起伏随尺度减小而增大（约为 普朗克长度/尺度）。
做法：几何画成层层折叠的半透明薄膜，是跨尺度噪声的零值面；每个倍频只在波长与画面宽度可比时出现，所以可以一直拉远下去。一盏侧光穿过它，像从深水里看光。"""
import numpy as np, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
LOOK={'foam_storm':{'ev':0.,'contrast':1.18},'foam_desert':{'ev':0.,'contrast':1.18}}
@ti.data_oriented
class Sheets(Silver):
    def __init__(s,*a,**k): super().__init__(*a,**k); s.P=ti.field(ti.f32,8)   # L, 时间, 幅度, 稀疏度
    @ti.func
    def dens(s,p,px):
        """膜是噪声的零值面；两族膜相交处是细丝。先弯曲坐标，再取两族膜；沿光方向偏一点再取一次，得到膜的朝向"""
        L,T=s.P[0],s.P[1]; e=.004+px*.6; g=s.geo(p,px,L,T); th=.030+px*3.2; m1=ti.exp(-(g[0]/th)**2); m2=ti.exp(-((g[1]-.12)/(th*.8))**2); m3=ti.exp(-((g[0]+.40)/(th*.7))**2)*.4; gate=ss(-.38+s.P[3],.42+s.P[3],g[2]+.7*g[1]); w=m1+m2*.7+m3; d=w*(.10+.75*gate)+m1*m2*3.2+.016*ss(-.3,.6,g[2]); f=0.
        d*=s.P[2]*ss(-s.zh,-s.zh*.75,p[2])*(1-ss(s.zh*.75,s.zh,p[2]))
        if w>.02 and d>1e-3: h=s.geo(p+e*v3(-.803,.421,.421),px,L,T); dn=(h[0]-g[0])*(m1+m3)+(h[1]-g[1])*m2*.7; f=ti.max(ti.min(dn/(w+1e-4)/(e*11.),1.),-1.)   # 只在有膜的地方再取一次
        return v2(d,f)
    @ti.func
    def geo(s,q,px,L,T):
        w=v2(0.,0.); r=v2(0.,0.)
        for c in range(4):
            if c<2: w[c]=zoomz(q+c*v3(.37,.11,.2),L,900+800*c,T*.5,-3.,1.,1.1,px)
            else: r[c-2]=zoomz(q+v3(w[0],w[1],w[0]*w[1])*.075+(c-2)*v3(.2,.4,.1),L,31+26*(c-2),T*(c-1),-6.,1.,1.22,px)
        return v3(r[0],r[1],w[0])
class Foam(Shot):
    def setup(s): lumen.init(); s.v=Sheets(s.W,s.H,zh=.28,steps=int(np.clip(90+110*s.W/1920,90,260)))
    def frame(s,t,w):
        T=s.shot['t0']+t; L=float(np.log2(w/1e-35)); calm=float(lens.sm(0.,12.5,np.log10(w/1e-33)))
        for i,x in enumerate((L,T*.42,.009+.991*(1-calm)**1.7,.9*calm)): s.v.P[i]=x
        im=s.v.render(sig=30.,key=3.6,amb=.09,ms=.16,rim=1.6,zf=.08,coc=.026,fog=4.6)
        X,Y=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); base=(.020+.004*calm)*(1.1-.45*np.hypot(X+.25,Y)); return silver(im[...,0]+base*im[...,3])
make=Foam
