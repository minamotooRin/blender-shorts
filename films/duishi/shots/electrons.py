"""电子云。碳原子的电子密度由斯莱特型轨道叠加：1s 芯、sp2 成键轨道和垂直于分子平面的 π 轨道。镜头斜看分子平面，
所以能看见 π 云被节面隔成上下两层，中间留一道干净的空隙；相邻原子的 π 云连成一条通道，这就是能吸收光的共轭链。
链的骨架与下一段的视黄醛是同一条，正中是第 11 号碳。长度单位：埃。"""
import numpy as np, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
import retinal_mol as mol
LOOK={'electrons':[[0,{'ev':.1,'contrast':1.18}],[2.4,{'ev':-.15,'contrast':1.22}],[7.9,{'ev':-.2,'contrast':1.22}]]}
E=lambda a,b,t:float(lens.sm(a,b,t))
@ti.data_oriented
class Cloud(Silver):
    def __init__(s,X,Z,Bo,*a,**k):
        super().__init__(*a,**k); s.n=len(X); s.X=ti.Vector.field(4,ti.f32,s.n); s.m=len(Bo); s.B=ti.Vector.field(2,ti.i32,s.m); s.B.from_numpy(np.array(Bo,np.int32)); s.Nn=ti.Vector.field(3,ti.f32,s.n); s.P=ti.field(ti.f32,12)
    @ti.func
    def rho(s,P): # x: 价电子（π² 云加 σ 键，靠近原子核处有 2s 的径向节面）  y: 1s 芯
        sg=0.; pi=0.; co=0.; hole=1.
        for i in range(s.n):
            d=P-v3(s.X[i][0],s.X[i][1],s.X[i][2]); r2=d.dot(d)
            if r2<14.: r=ti.sqrt(r2+1e-4); sg+=ti.exp(-r2/.62); co+=ti.exp(-r/.085); hole*=1-ti.exp(-(r2/.055)**2); pi+=s.X[i][3]*d.dot(s.Nn[i])*ti.exp(-r*2.05)*4.3
        for j in range(s.m):
            a=s.X[s.B[j][0]]; b=s.X[s.B[j][1]]; A=v3(a[0],a[1],a[2]); c=v3(b[0],b[1],b[2])-A; d=P-A-c*sat((P-A).dot(c)/c.dot(c)); sg+=ti.exp(-d.dot(d)/.34)*.55
        return v2((pi*pi*1.15+sg*s.P[2])*hole,co)
    @ti.func
    def shell(s,q): f=q-ti.floor(q)-.5; return ti.exp(-(f/.17)**2)   # 等密度面：一层亮、一层空
    @ti.func
    def dens(s,p,px):
        w,T=s.P[0],s.P[1]; P=p*w; pw=px*w; n1=n3(P*.9+v3(0.,T*.3,0.),61); n2=n3(P*2.1+v3(T*.45,0.,3.),64); q=P+.11*n1+.05*n2; e=.010*w+.9*pw; a=s.rho(q); d=0.; f=0.; V=a[0]; co=a[1]*s.P[3]
        cut=1-ss(s.P[9]-.035,s.P[9],p[2])
        if (V>.03 or co>.03) and cut>0.:
            b=s.rho(q+e*v3(-.803,.421,.421)); lv=ti.log(V+1e-4); S=V+2.5*co+.03; f=ti.log(S/(b[0]+2.5*b[1]*s.P[3]+.03))/(e*(2.6+9.*2.5*co/S))
            g=zoomz(p,s.P[4],91,T*1.3,-7.4,-4.0,.10,px); m=zoomz(p,s.P[4],37,T*.9,-4.6,-.4,.5,px,.6)          # g：颗粒，密度越高亮粒越密；m：把层撕开缺口
            k1=s.P[5]; u=lv*k1-T*.36+.55*m; sh=s.shell(u)*(1-s.P[6])+s.shell(lv*k1*2-T*.72+1.1*m)*s.P[6]; sh*=sat(2.2-px*w*k1*9.)*sat(1.6-6.*co)*ss(-2.6,-1.0,lv)
            t=ss(-2.7,1.0,lv); c=ss(.04,1.05,co); l=1-(1-t)*(1-c); l+=.07*ti.sin(lv*2.2-T*2.6)*l; x=(g*1.25+.45*m)*s.P[10]+.22*(1-s.P[10])+(sh-.34)*.95*(1-c)*s.P[7]; gr=ss(.60-.74*l,.94-.72*l,x); d=gr*(.12+.88*l*l)*ss(.02,.14,l)
            d*=cut
        return v2(ti.max(d*s.P[8],0.),ti.max(ti.min(f,1.),-1.))
class Electrons(Shot):
    def setup(s):
        lumen.init(); X,Z,B,ph,nn=mol.scene(0.); s.mol=(X,Z,B,ph,nn); s.v=Cloud(X,Z,B,s.W,s.H,zh=.42,steps=int(np.clip(110+90*s.W/1920,110,200)))
    def frame(s,t,w):
        X,Z,B,ph,nn=s.mol; f=w/1e-10; T=s.shot['t0']+t; u=X+.02*np.sin(np.outer(T*2.1+np.arange(len(X))*1.7,[1,1.3,.8])); s.v.X.from_numpy(np.concatenate([u,ph[:,None]],1).astype(np.float32)); s.v.Nn.from_numpy(nn.astype(np.float32))
        lk=np.log2(5.2/f)+.1; j=np.floor(lk); breath=1+.10*np.sin(T*1.9)                                   # 层的疏密跟着画面走：每拉远一倍，相邻两层并成一层
        for i,x in enumerate((f,T*.8,.10,1.15*(1-E(2.2,4.6,f)),np.log2(f),(.50*2**j),lk-j,1-.6*E(3.8,5.,f),E(.15,2.1,t)*breath,.04+.40*E(.9,3.6,f),1-.80*E(6.6,7.9,t))): s.v.P[i]=float(x)
        # 末尾颗粒细到分不清，融成下一段平滑的密度面
        im=s.v.render(sig=62.,key=2.5-1.15*E(1.3,3.4,f),amb=.05,ms=.06,rim=.8,zf=float(.0+.10*E(.9,3.6,f)),coc=.018,fog=3.0-1.0*E(.9,3.6,f),lam=.80,lsig=14.); Xg,Yg=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); base=.012*(1.1-.45*np.hypot(Xg+.25,Yg))
        r=np.hypot(Xg,Yg)*f*1e5/2/9300.; mist=.085*E(np.log(1500),np.log(2.6e4),np.log(f*1e5))*np.exp(-2*r)*(1-E(.5,2.6,t)); c=im[...,0]+(base+mist)*im[...,3];   # mist：还分不清颗粒时，电子云就是上一段那层匀雾，颗粒从雾里析出来
        d=2.1*max(s.K,.5)/s.W; c=c+.95*np.exp(-(Xg*Xg+Yg*Yg)/(d*d))*(1-E(.6,2.2,f)); return silver(c)
make=Electrons
