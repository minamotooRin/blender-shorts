"""碳原子核与原子的空。碳 12 的基态和霍伊尔态都带有三个 α 团簇的影子，这里画成三滴柔软的核物质排成三角形，颤动、缓慢转动，
每滴里是四个核子的波包。画面中心那个核子就是上一段的质子。随后整个核缩成一粒，三个数量级里几乎什么都没有。长度单位：飞米。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
LOOK={'nucleus':{'ev':.1,'contrast':1.18},'emptiness':{'ev':.1,'contrast':1.18}}
E=lambda a,b,t:float(lens.sm(a,b,t))
@ti.data_oriented
class Drops(Silver):
    def __init__(s,*a,**k): super().__init__(*a,**k); s.N=ti.Vector.field(4,ti.f32,12); s.P=ti.field(ti.f32,8)
    @ti.func
    def rho(s,P,px): # 核子波包之和；表面被内部运动推得起伏
        T=s.P[1]; w=s.P[2]*v3(n3(P*.75+v3(T*.35,0.,0.),11),n3(P*.75+v3(0.,T*.3,4.),12),n3(P*.75+v3(3.,0.,T*.33),13)); q=P+w; r=0.; m=0.
        for i in range(12): c=v3(s.N[i][0],s.N[i][1],s.N[i][2]); d=q-c; e=ti.exp(-d.dot(d)/s.N[i][3]**2); r+=e; m=ti.max(m,e)
        return v2(r,m)
    @ti.func
    def dens(s,p,px):
        w=s.P[0]; P=p*w; e=.035+px*w; a=s.rho(P,px); b=s.rho(P+e*v3(-.803,.421,.421),px); T=s.P[1]; pw=px*w; u=P+.30*v3(n3(P*1.1+v3(T*.4,2.,0.),31),n3(P*1.1+v3(5.,T*.4,1.),32),n3(P*1.1+v3(1.,3.,T*.4),33))
        r1=1-ti.abs(n3(u*1.55+v3(0.,0.,T*.5),21))*2.1; r2=1-ti.abs(n3(u*3.6+v3(T*.4,0.,0.),22))*2.1; g1=sat(1.7-pw*5.); g2=sat(1.7-pw*11.); f=r1*r1*r1*g1*.75+r2*r2*r2*g2*.40                       # 波包干涉出的内部丝缕，画面拉远后淡出
        h=s.P[3]; sk=ss(h*.74,h*1.20,a[0]); rim=ti.exp(-((a[0]-h)/(h*.17))**2); d=sk*(.11+.36*a[1]**2+.62*ti.max(f,0.)*(.35+.65*a[1])+.30*(1-g1*.6))+rim*.30+.10*ss(.03,.25,a[0])*ti.max(r1,0.)**3*g1
        return v2(ti.max(d,0.),ti.max(ti.min((a[0]-b[0])/(e*(1.2+h)),1.),-1.))
class Nucleus(Shot):
    def setup(s): lumen.init(); s.v=Drops(s.W,s.H,zh=.30,steps=int(np.clip(70+70*s.W/1920,70,180)))
    def cluster(s,T,g=0.): # 12 个核子的位置：三个四面体，中心相距约 4 飞米；g：拉远后每滴内部收紧成饱满的一团
        th=.22*T+.5; tilt=.55+.12*np.sin(.5*T); R=np.array([[np.cos(th),-np.sin(th),0],[np.sin(th),np.cos(th),0],[0,0,1]]); X=np.array([[1,0,0],[0,np.cos(tilt),-np.sin(tilt)],[0,np.sin(tilt),np.cos(tilt)]]); o=[]; tet=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
        for k in range(3):
            a=2*np.pi*k/3; c=(2.2+.28*g)*(1+(.09-.05*g)*np.sin(1.9*T+k*2.1))*np.array([np.cos(a),np.sin(a),.16*np.sin(1.3*T+k)])
            for j in range(4): b=.5*T*(1+.2*k)+k; Y=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]]); o.append(R@(X@(c+(Y@tet[j])*(1.08-.38*g+(.09-.03*g)*np.sin(2.7*T+j*1.7+k)))))
        return np.array(o)
    def frame(s,t,w):
        T=s.shot['t0']-29+t; f=w/1e-15; n0=s.cluster(0.); i0=int(np.argmin(np.hypot(n0[:,0],n0[:,1])-n0[:,2]*.2)); F=min(f,20.); N=s.cluster(T,E(2.6,6.5,F)); N=N-N[i0]*(1-E(1.5,6.,T)); X,Y=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); r2=X*X+Y*Y; base=.012*(1.1-.45*np.hypot(X+.25,Y))
        k=F/f                                             # 画面宽超过 20 飞米以后，先按 20 飞米拍，再缩小放回正中，直到成为一粒软点
        s.v.N.from_numpy(np.concatenate([N,np.full((12,1),.72+.36*E(2.6,6.5,F))],1).astype(np.float32)); s.v.P[0]=F; s.v.P[1]=T*1.1; s.v.P[2]=.16+.02*E(3.,7.,F); s.v.P[3]=.42+.48*E(2.6,6.5,F)
        im=s.v.render(sig=13.,lsig=11.,key=2.2,amb=.10,ms=.18,rim=.7,zf=.03,coc=.010,fog=2.2,lam=.85); c=im[...,0]; tr=im[...,3]
        if k<1:
            g=max(k,1.6/s.W); B=lambda a:cv2.GaussianBlur(a,(0,0),max(.42/g,.3)) if g>.02 else lens.blur(a,.42/g); M=np.float32([[1/g,0,(1-1/g)*(s.W-1)/2],[0,1/g,(1-1/g)*(s.H-1)/2]]); c,tr=[cv2.warpAffine(B(x),M,(s.W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=v) for x,v in ((c,0.),(tr,1.))]
            a=E(np.log(400),np.log(1500),np.log(f)); d=1.05*max(s.K,.5)/s.W*2; c=c*(1-a)+a*.95*np.exp(-r2/(d*d)); tr=tr*(1-a)+a
        # 1s 电子密度：指数衰减，半径约 0.09 埃；画面宽到 0.1 埃以上才从边缘看出一层极淡的雾
        R=np.sqrt(r2)*f/2/9300.; el=E(np.log(1500),np.log(2.6e4),np.log(f)); c=c+(.085*el*np.exp(-2*R))*tr; return silver((c+base*tr).astype(np.float32))
make=Nucleus
