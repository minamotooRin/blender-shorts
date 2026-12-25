"""碳原子核与原子的空。碳 12 的基态和霍伊尔态都带有三个 α 团簇的影子，这里画成三滴柔软的核物质排成三角形，颤动、缓慢转动，
每滴里是四个核子的波包。画面中心那个核子就是上一段的质子。随后整个核缩成一粒，三个数量级里几乎什么都没有。长度单位：飞米。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
LOOK={'nucleus':{'ev':.1,'contrast':1.18},'emptiness':{'ev':.1,'contrast':1.18}}
E=lambda a,b,t:float(lens.sm(a,b,t))
@ti.data_oriented
class Drops(Silver):
    """密度分三层：核子的波包撑起整体形状；跨尺度的涨落把它咬出细密、不断重组的起伏；外面是两族噪声零值面相交出的细丝，介子在核子之间来回，丝就时亮时暗"""
    def __init__(s,*a,**k): super().__init__(*a,**k); s.N=ti.Vector.field(4,ti.f32,12); s.P=ti.field(ti.f32,12); s.R=ti.Matrix.field(3,3,ti.f32,())
    @ti.func
    def env(s,P): # 波包之和；最近的一个；很宽的外晕
        r=0.; m=0.; h=0.
        for i in range(12): c=v3(s.N[i][0],s.N[i][1],s.N[i][2]); d=P-c; q=d.dot(d)/s.N[i][3]**2; e=ti.exp(-q); r+=e; m=ti.max(m,e); h=ti.max(h,ti.exp(-q*.34))
        return v3(r,m,h)
    @ti.func
    def tex(s,Q,px): # 涨落：带符号的团块；细脊
        L=s.P[4]; T=s.P[1]; W=v3(n3(Q*1.7+v3(T*.5,0.,0.),11),n3(Q*1.7+v3(0.,T*.45,4.),12),n3(Q*1.7+v3(3.,0.,T*.5),13))*.20; q=(Q+W)/s.P[0]
        a=zoomz(q,L,40,T*.9,-7.2,2.,.52,px,-.2); b=zoomz(q,L,77,T*1.1,-7.4,1.,.28,px,-.9); return v2(a,1-ti.abs(b)*1.9)
    @ti.func
    def dens(s,p,px):
        w=s.P[0]; T=s.P[1]; P=p*w; pw=px*w; e0=s.env(P); d=0.; f=0.; h=s.P[3]
        if e0[2]>.05:
            Q=s.R[None]@P; k=ss(.05,.75,e0[2])
            if e0[0]>.05:
                t0=s.tex(Q,px); x=e0[0]*.55+e0[1]*.75+s.P[2]*t0[0]; e=.012*w+pw*1.1; O=e*v3(-.803,.421,.421); e1=s.env(P+O); t1=s.tex(Q+s.R[None]@O,px); y=e1[0]*.55+e1[1]*.75+s.P[2]*t1[0]
                sk=ss(h,h+.16+pw*.6,x); rg=ti.max(t0[1],0.); d=sk*(.06+1.15*rg*rg*rg+.60*ss(h+.12,h+.75,x))+.16*ss(h-.42,h,x)*rg*rg*rg*rg; f=(x-y)/(e*(1.5+1.1/(.35+w*.12)))
            th=.034+pw*1.2; g=sat(1.6-pw*5.); S=Q+.22*v3(n3(Q*1.9+v3(0.,T*.6,0.),51),n3(Q*1.9+v3(T*.6,0.,7.),52),0.)
            u1=n3(S*.85+v3(0.,0.,T*.34),21); u2=n3(S*.85+v3(T*.30,5.,0.),22); v1=n3(S*1.75+v3(0.,T*.5,3.),23); v2_=n3(S*1.75+v3(9.,0.,T*.5),24)
            l=ti.exp(-(u1*u1+u2*u2)/(th*.9)**2)+ti.exp(-(v1*v1+v2_*v2_)/(th*1.3)**2)*.35*g; pul=.12+.88*(.5+.5*ti.sin(5.*n3(Q*.7+v3(T*.8,0.,2.),25)+T*2.6))
            d+=l*pul*k*s.P[5]*(1-.6*ss(h-.1,h+.2,e0[0]))
        return v2(ti.max(d,0.),ti.max(ti.min(f,1.),-1.))
class Nucleus(Shot):
    def setup(s): lumen.init(); s.v=Drops(s.W,s.H,zh=.30,steps=int(np.clip(90+90*s.W/1920,90,200)))
    def cluster(s,T,g=0.): # 12 个核子的位置：三个四面体，中心相距约 4 飞米；g：拉远后每滴内部收紧成饱满的一团
        th=.22*T+.5; tilt=.55+.12*np.sin(.5*T); R=np.array([[np.cos(th),-np.sin(th),0],[np.sin(th),np.cos(th),0],[0,0,1]]); X=np.array([[1,0,0],[0,np.cos(tilt),-np.sin(tilt)],[0,np.sin(tilt),np.cos(tilt)]]); o=[]; tet=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
        for k in range(3):
            a=2*np.pi*k/3; c=(2.2+.28*g)*(1+(.09-.05*g)*np.sin(1.9*T+k*2.1))*np.array([np.cos(a),np.sin(a),.16*np.sin(1.3*T+k)])
            for j in range(4): b=.5*T*(1+.2*k)+k; Y=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]]); o.append(R@(X@(c+(Y@tet[j])*(1.08-.16*g+(.09-.03*g)*np.sin(2.7*T+j*1.7+k)))))
        s.rot=(R@X).T; return np.array(o)
    def frame(s,t,w):
        T=s.shot['t0']-29+t; f=w/1e-15; n0=s.cluster(0.); i0=int(np.argmin(np.hypot(n0[:,0],n0[:,1])-n0[:,2]*.2)); F=min(f,20.); N=s.cluster(T,E(2.6,6.5,F)); N=N-N[i0]*(1-E(1.5,6.,T)); X,Y=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); r2=X*X+Y*Y; base=.012*(1.1-.45*np.hypot(X+.25,Y))
        k=F/f                                             # 画面宽超过 20 飞米以后，先按 20 飞米拍，再缩小放回正中，直到成为一粒软点
        g=E(2.6,6.5,F); s.v.N.from_numpy(np.concatenate([N,np.full((12,1),.74+.10*g)],1).astype(np.float32)); s.v.R[None]=s.rot.astype(np.float32).tolist()
        for i,x in enumerate((F,T*1.1,.34,.62,np.log2(F),1.)): s.v.P[i]=float(x)
        im=s.v.render(sig=38.,lsig=20.,key=2.25,amb=.05,ms=.05,rim=.8,zf=float(np.clip((N[:,2].max()*.55+.35)/F,-.05,.24)),coc=.012,fog=1.9,lam=.92); c=im[...,0]; tr=im[...,3]
        if k<1:
            g=max(k,1.6/s.W); B=lambda a:cv2.GaussianBlur(a,(0,0),max(.42/g,.3)) if g>.02 else lens.blur(a,.42/g); M=np.float32([[1/g,0,(1-1/g)*(s.W-1)/2],[0,1/g,(1-1/g)*(s.H-1)/2]]); c,tr=[cv2.warpAffine(B(x),M,(s.W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=v) for x,v in ((c,0.),(tr,1.))]
            a=E(np.log(400),np.log(1500),np.log(f)); d=1.05*max(s.K,.5)/s.W*2; c=c*(1-a)+a*.95*np.exp(-r2/(d*d)); tr=tr*(1-a)+a
        # 1s 电子密度：指数衰减，半径约 0.09 埃；画面宽到 0.1 埃以上才从边缘看出一层极淡的雾
        R=np.sqrt(r2)*f/2/9300.; el=E(np.log(1500),np.log(2.6e4),np.log(f)); c=c+(.085*el*np.exp(-2*R))*tr; return silver((c+base*tr).astype(np.float32))
make=Nucleus
