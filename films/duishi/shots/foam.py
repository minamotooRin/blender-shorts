"""时空起伏与荒原。普朗克尺度没有观测，也没有公认的完整理论；这里只转译一件事：几何的起伏随尺度减小而增大（约为 普朗克长度/尺度）。
做法：密度是跨尺度的脊线噪声，每个倍频只在波长与画面宽度可比时出现，所以可以一直拉远下去；一盏侧光穿过它，暗部由多次散射提亮，像从深水里看光。"""
import numpy as np, taichi as ti
from shortkit import tix, lens; from shortkit.stage import Shot; from shortkit import lumen
from shortkit.tix import *
LOOK={'foam_storm':{'ev':-.6,'contrast':1.25},'foam_desert':{'ev':-.6,'contrast':1.25}}
@ti.data_oriented
class Foam(Shot):
    def setup(s):
        lumen.init(); n=int(384*min(s.ctx.q*max(s.K,.5),1.6)); s.shape=(n,n*9//16,n*5//16); s.size=(1.12,.63,.35); s.V=lumen.Volume(s.shape,s.size,s.W,s.H)
    @ti.kernel
    def fill(s,L:ti.f32,T:ti.f32,A:ti.f32,B:ti.f32):
        n=ti.Vector(s.shape); S=ti.Vector(s.size)
        for I in ti.grouped(s.V.d):
            q=((I.cast(ti.f32)+.5)/n-.5)*S
            w0=zoom3(q,L,900,T*.35,-4.,1.,.5); w1=zoom3(q+v3(.37,.11,.2),L,1700,T*.35,-4.,1.,.5); u=q+v3(w0[0],w1[0],w0[0]*w1[0])*.055   # 几何本身在扭曲：先弯曲坐标
            a=zoom3(u,L,31,T,-6.,1.,.30); b=zoom3(u*1.02+v3(.2,.4,.1),L,57,T*1.3,-5.,.0,.3)
            f=a[1]*.78+b[1]*.30+a[0]*.10; d=ss(.30,.74,f*A+B); env=ss(-.175,-.10,q[2])*(1-ss(.09,.175,q[2])); s.V.d[I]=(d*d*1.35+.022*sat(.5+a[0]))*env
    def frame(s,t,w):
        T=s.shot['t0']+t; L=float(np.log2(w/1e-35)); x=np.log10(w/1e-33); calm=float(lens.sm(0.,9.,x))   # 荒原：起伏按尺度反比平息
        A=1.-.35*calm; B=-.30*calm; s.fill(L,T*.55,A,B); sg=26.
        s.V.light(-.80,.42,.42,sg,.010,30,.10,.10); s.V.ambient(sg,.035); s.V.render(1.0,sg*1.35,.95,.35/150,2.5*(1-.55*calm),.16*(1-.5*calm),0.,0.,0.,.70); im=s.V.img.to_numpy()
        z=np.clip((im[...,2]+.16)/.30,0,1); c=im[...,0]*(.32+.68*z**1.3); g=.010+.012*np.exp(-calm*3); base=g*(1.15-.5*np.hypot(*np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)))); c=c+base*im[...,3]
        return np.stack([c*.985,c,c*1.02],-1).astype(np.float32)
make=Foam
