"""电子云。碳原子的电子密度由斯莱特型轨道叠加：1s 芯、sp2 成键轨道和垂直于分子平面的 π 轨道。镜头斜看分子平面，
所以能看见 π 云被节面隔成上下两层，中间留一道干净的空隙；相邻原子的 π 云连成一条通道，这就是能吸收光的共轭链。
链的骨架与下一段的视黄醛是同一条，正中是第 11 号碳。长度单位：埃。"""
import numpy as np, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
import retinal_mol as mol
LOOK={'electrons':[[0,{'ev':-.15,'contrast':1.22}],[7,{'ev':-.2,'contrast':1.22}]]}
E=lambda a,b,t:float(lens.sm(a,b,t))
@ti.data_oriented
class Cloud(Silver):
    def __init__(s,X,Z,Bo,*a,**k):
        super().__init__(*a,**k); s.n=len(X); s.X=ti.Vector.field(4,ti.f32,s.n); s.m=len(Bo); s.B=ti.Vector.field(2,ti.i32,s.m); s.B.from_numpy(np.array(Bo,np.int32)); s.Nn=ti.Vector.field(3,ti.f32,s.n); s.P=ti.field(ti.f32,8)
    @ti.func
    def rho(s,P): # x: π² 云加很淡的 σ 骨架（与下一段同一公式）  y: 1s 芯
        sg=0.; pi=0.; co=0.
        for i in range(s.n):
            d=P-v3(s.X[i][0],s.X[i][1],s.X[i][2]); r2=d.dot(d)
            if r2<14.: r=ti.sqrt(r2+1e-4); sg+=ti.exp(-r2/.62); co+=ti.exp(-r/.085); pi+=s.X[i][3]*d.dot(s.Nn[i])*ti.exp(-r*2.05)*4.3
        for j in range(s.m):
            a=s.X[s.B[j][0]]; b=s.X[s.B[j][1]]; A=v3(a[0],a[1],a[2]); c=v3(b[0],b[1],b[2])-A; d=P-A-c*sat((P-A).dot(c)/c.dot(c)); sg+=ti.exp(-d.dot(d)/.34)*.55
        return v2(pi*pi*1.15+sg*.06,co)
    @ti.func
    def dens(s,p,px):
        w,T=s.P[0],s.P[1]; P=p*w; pw=px*w; n1=n3(P*.9+v3(0.,T*.3,0.),61); q=P+.16*n1; e=.02+.05*w+.8*pw; a=s.rho(q); b=a
        if a[0]>.02: b=s.rho(q+e*v3(-.803,.421,.421))
        f=n3(P*2.3+v3(0.,0.,T*.5),62)*sat(1.7-pw*7.); g=ti.max(1-ti.abs(n3(P*3.1+v3(T*.4,0.,0.),63))*2.,0.)**3*sat(1.7-pw*9.)
        k=.5+.5*ti.cos(13.*ti.sqrt(a[0])-T*1.7+3.*f+2.*q.dot(v3(.6,.3,.74))); d=ss(.28,.95,a[0])*(.42+.95*g+.35*f-s.P[2]*.55*(1-k*k))*(.42+.58*ss(.6,2.1,a[0]))+.02*ss(.02,.2,a[0])*(1+1.5*k)+a[1]*s.P[3]   # k：驻波干涉出的淡淡的层
        return v2(ti.max(d*s.P[6],0.),ti.max(ti.min((a[0]-b[0])/(e*(.45+a[0]*.9)),1.),-1.))
class Electrons(Shot):
    def setup(s):
        lumen.init(); X,Z,B,ph,nn=mol.scene(0.); s.mol=(X,Z,B,ph,nn); s.v=Cloud(X,Z,B,s.W,s.H,zh=.42,steps=int(np.clip(80+70*s.W/1920,80,170)))
    def frame(s,t,w):
        X,Z,B,ph,nn=s.mol; f=w/1e-10; T=s.shot['t0']+t; u=X+.02*np.sin(np.outer(T*2.1+np.arange(len(X))*1.7,[1,1.3,.8])); s.v.X.from_numpy(np.concatenate([u,ph[:,None]],1).astype(np.float32)); s.v.Nn.from_numpy(nn.astype(np.float32)); amp=E(-.25,2.1,t)
        for i,x in enumerate((f,T*.8,1-E(3.5,5.2,f),.9*(1-E(1.2,3.2,f)),0,0,amp*(.45+.55*E(.4,2.4,f)))): s.v.P[i]=float(x)
        im=s.v.render(sig=11.,key=1.75,amb=.055,ms=.18,rim=.7,zf=.0,coc=.022,fog=2.0,lam=.85,lsig=9.); Xg,Yg=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); base=.014*(1.1-.45*np.hypot(Xg+.25,Yg))
        c=im[...,0]+base*im[...,3]; d=2.1*max(s.K,.5)/s.W; c=c+.95*np.exp(-(Xg*Xg+Yg*Yg)/(d*d))*(1-E(.6,2.2,f)); return silver(c)
make=Electrons
