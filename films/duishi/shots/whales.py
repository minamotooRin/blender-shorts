"""母与子：月夜的小笠原海面，从天顶正下看。样张 s16_whales.py 是定稿，画面宽 28.5 米那一刻与它一致；这里让鲸游动、海浪起伏、尾迹生长、母鲸换一次气。
俯视加平行投影，每个像素只有一条竖直视线，折射、吸收、焦散和倒影都直接算出，没有随机噪点。"""
import os, sys, numpy as np, cv2, scipy.fft as sf, taichi as ti; from numba import njit, prange
from shortkit import tix, lens, lumen; from shortkit.stage import Shot; from shortkit.noise import Tex, band2; from shortkit.raster import Raster, quads; from shortkit.tix import v2, v3, v4, sat, ss, mix, noise2
import humpback as hb, whale_motion as wm; from barnacles import Barnacles
LOOK={'whales':{'ev':.55,'contrast':1.15,'sat':1.}}
SIMS={'eye_decal':{'script':'sims/eye_decal.py','args':['{cache}/eye_decal.npz'],'makes':'eye_decal.npz'},'whale_wake':{'script':'sims/whale_wake.py','args':['{cache}/whale_wake.npz'],'makes':'whale_wake.npz'}}
C=lens.C; TW,TH=28.5,28.5*9/16; NH=min(os.cpu_count() or 4,8); RW,RH,RFW=2048,1152,36.
az,el=np.radians(166),np.radians(50); LD=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]); L_=v3(*[float(x) for x in LD]); HX=(float(np.cos(az)*.40),float(np.sin(az)*.40)); HD=v2(*[float(x) for x in wm.HEAD])
sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
@njit(parallel=True,fastmath=True,cache=True)
def advance(x,y,q0,vel,dx,cx,q1,dt,f):
    """把每个光点从出生推到第 q1 步（f 为不足一步的零头）"""
    n,_,h,w=vel.shape; W2=w*dx/2; H2=h*dx/2; X=np.empty_like(x); Y=np.empty_like(y)
    for i in prange(len(x)):
        a,b=x[i],y[i]; s=np.uint32(i*2654435761+12345)
        for q in range(int(q0[i])+1,q1+1):
            k=min(q//2,n-1); p=(a-cx+W2)/dx-.5; r=(H2-b)/dx-.5; j=int(np.floor(p)); e=int(np.floor(r)); g=dt if q<q1 else dt*f
            if j<0 or e<0 or j>=w-1 or e>=h-1: break
            u=p-j; v=r-e; a+=g*((vel[k,0,e,j]*(1-u)+vel[k,0,e,j+1]*u)*(1-v)+(vel[k,0,e+1,j]*(1-u)+vel[k,0,e+1,j+1]*u)*v); b+=g*((vel[k,1,e,j]*(1-u)+vel[k,1,e,j+1]*u)*(1-v)+(vel[k,1,e+1,j]*(1-u)+vel[k,1,e+1,j+1]*u)*v)
            if q%4==0: s=np.uint32(s*1664525+1013904223); c=float(s>>8)/16777216.; s=np.uint32(s*1664525+1013904223); d=float(s>>8)/16777216.; a+=(c-.5)*.034; b+=(d-.5)*.034
        X[i]=a; Y[i]=b
    return X,Y
@njit(fastmath=True,cache=True)
def splat(img,x,y,w,s):
    H,W=img.shape; r=int(3*s)+1; k=1/(2*s*s); A=k/np.pi
    for i in range(len(x)):
        j=int(np.floor(x[i])); e=int(np.floor(y[i]))
        if j<-r or e<-r or j>=W+r or e>=H+r: continue
        for q in range(max(e-r,0),min(e+r+1,H)):
            gy=np.exp(-k*(q+.5-y[i])**2)*A*w[i]
            for p in range(max(j-r,0),min(j+r+1,W)): img[q,p]+=gy*np.exp(-k*(p+.5-x[i])**2)
@njit(parallel=True,fastmath=True,cache=True)
def at(a,x,y,o): # 双线性取值；x,y 为像素坐标，超出取边缘
    h,w=a.shape
    for i in prange(len(x)):
        p=min(max(x[i]-.5,0.),w-1.001); q=min(max(y[i]-.5,0.),h-1.001); j=int(p); e=int(q); u=p-j; v=q-e; o[i]=(a[e,j]*(1-u)+a[e,j+1]*u)*(1-v)+(a[e+1,j]*(1-u)+a[e+1,j+1]*u)*v
    return o
@ti.data_oriented
class Whales(Shot):
    def setup(s):
        lumen.init(); W,H=s.W,s.H; s.SS=2 if W<=1920 and s.ctx.q>=1 else 1; s.w2,s.h2=W*s.SS,H*s.SS; s.T_=Tex(1024,8,8); s.TX=tix.field(np.stack(s.T_.t)); s.tr=wm.tref(s.ctx.film)
        # 海浪：定稿样张的风浪谱，按深水色散关系各自前进；低清预览时裁掉高频
        kx,ky=np.meshgrid(np.fft.rfftfreq(3840,TW/3840)*2*np.pi,np.fft.fftfreq(2160,TW/3840)*2*np.pi); k=np.hypot(kx,ky); wa=np.arctan2(ky,kx); r3=np.random.default_rng(12); s.q=1 if W>=1500 else 2; s.nx,s.ny=3840//s.q,2160//s.q
        cut=lambda F:np.concatenate([F[:s.ny//2],F[-(s.ny//2):]])[:,:s.nx//2+1]/s.q**2
        def sea(k0,k1,rms,spread,d0): a=np.where(k>0,np.maximum(k,1e-6)**-1.9,0)*np.exp(-(k0/np.maximum(k,1e-6))**4)*np.exp(-(k/k1)**2)*(np.cos((wa-d0)/1.)**2*spread+1-spread); F=sf.rfft2(r3.standard_normal((2160,3840)),workers=NH)*a; f=sf.irfft2(F,s=(2160,3840),workers=NH); return cut((F/f.std()*rms).astype(np.complex64))
        s.F1=sea(.9,9.,.050,.75,.9); s.F2=sea(6.,45.,.0028,.5,.6); s.F5=sea(20.,260.,.0024,.3,.4); s.kx,s.ky,s.k=[cut(a)*s.q**2 for a in (kx,ky,k)]; s.om=np.sqrt(9.81*s.k*(1+(s.k/370.)**2)).astype(np.float32); s.tp=TW/s.nx
        s.ta=ti.Vector.field(4,ti.f32,(s.ny,s.nx)); s.tc=ti.Vector.field(4,ti.f32,(s.ny//(4//s.q),s.nx//(4//s.q)))
        s.m1=ti.Vector.field(4,ti.f32,(RH,RW)); s.m2=ti.Vector.field(3,ti.f32,(RH,RW)); d=(s.h2,s.w2); s.Zf=ti.field(ti.f32,d); s.A1=ti.Vector.field(4,ti.f32,d); s.A2=ti.Vector.field(4,ti.f32,d); s.W1=ti.Vector.field(4,ti.f32,d); s.W2=ti.Vector.field(2,ti.f32,d); s.col=ti.Vector.field(3,ti.f32,d); s.skn=ti.Vector.field(4,ti.f32,d); s.nrm=ti.Vector.field(3,ti.f32,d); s.gl=ti.Vector.field(4,ti.f32,(H,W)); s.img=ti.Vector.field(3,ti.f32,(H,W))
        rs=np.random.default_rng(9); sc=[]
        for A0,cnt,Lw in ((0,130,13.6),(1,20,4.9)):
            for _ in range(cnt): s0,l0,r0=rs.beta(1.3,1.9)*.92,rs.uniform(-.85,.85),rs.uniform(.022,.055)*(.6 if A0 else 1); sc.append((s0,l0,r0,rs.uniform(.3,1),Lw,A0,0,0))
        s.sc=tix.field(np.array(sc,np.float32),True); s.nsc=len(sc); s.bar=Barnacles(W,H); s.fish_setup()
        z=np.load(s.ctx.cache/'whale_wake.npz'); s.vel=z['vel'].astype(np.float32); s.born=z['born']; s.wk=(float(z['T0']),float(z['dt']),float(z['dx']),float(z['cx'])); r=np.random.default_rng(21); n=170000; s.bg=(r.uniform(-24,24,n).astype(np.float32),r.uniform(-14,14,n).astype(np.float32),np.minimum(r.pareto(1.6,n)*.22,9).astype(np.float32)*.84,r.uniform(0,6.28,n).astype(np.float32))
        e=s.ctx.cache/'eye_decal.npz'; s.eye=None
        if e.exists(): z=np.load(e); s.eye=(z['rgb'].astype(np.float32),z['a'].astype(np.float32),float(z['fw']))
    def fish_setup(s):
        r=np.random.default_rng(4); nf=3000; th=r.uniform(-1.75,.55,nf); s.f=dict(th=th,rad=7.0+r.normal(0,.95,nf)+1.1*np.sin(th*2.4+1),jx=r.normal(0,.3,nf),jy=r.normal(0,.3,nf),fa=r.normal(0,.13,nf),fz=-3.2-r.gamma(2.,1.1,nf),fl=r.uniform(.16,.24,nf)); q=r.random((nf,2)); s.f['ph']=q[:,0]*6.28; s.f['c']=q[:,1]; s.nf=nf
        t=np.linspace(0,1,9); F=quads(9,3); s.fF=(F[None]+np.arange(nf)[:,None,None]*27).reshape(-1,3).astype(np.int32)
    def fish(s,t):
        f=s.f; d=t-s.tr; tau=-d; th=f['th']+.030*d+.05*np.sin(.7*t+f['ph'])*.3; op=1-.16*(1-np.exp(-max(tau,0)/5.)); rad=f['rad']*op; x=-1.0+rad*1.30*np.cos(th)+f['jx']; y=1.2+rad*np.sin(th)+f['jy']; fa=th+np.pi/2+f['fa']; z=f['fz']; L=f['fl']; u=np.linspace(0,1,9); wd=np.array([.001,.045,.070,.075,.064,.045,.024,.014,.060])
        bend=.09*np.sin(f['ph']+d*13.)[:,None]; ox=(.5-u)[None]*L[:,None]; off=bend*L[:,None]*u[None]**2*1.2; v=np.stack([off+wd[None]*L[:,None]*g for g in (-1,0,1)],-1); ca,sa=np.cos(fa)[:,None,None],np.sin(fa)[:,None,None]; o=ox[...,None]
        P=np.stack([x[:,None,None]+o*ca-v*sa,y[:,None,None]+o*sa+v*ca,np.broadcast_to(z[:,None,None],v.shape)+np.array([0,1,0])*.045*L[:,None,None]],-1).reshape(-1,3); a=np.broadcast_to(np.array([-1.,0,1.]),v.shape); V=np.stack([np.broadcast_to(u[None,:,None],v.shape),a,0*v,0*v+9.,-sa*a*.6,ca*a*.6,0*v+1,np.broadcast_to(f['c'][:,None,None],v.shape)],-1).reshape(-1,8); return P,s.fF,V,(x,y,z,fa,L)
    # ---------- 与样张相同的噪声 ----------
    @ti.func
    def T(s,u,v,f,i):
        x=(u*f/8+.137*i)*1024; y=(v*f/8+.311*i)*1024; a=ti.floor(x); b=ti.floor(y); fx=x-a; fy=y-b; A=ti.cast(a,ti.i32); B=ti.cast(b,ti.i32); I=i%8
        wx=v4(-.5*fx+fx*fx-.5*fx**3,1-2.5*fx*fx+1.5*fx**3,.5*fx+2*fx*fx-1.5*fx**3,-.5*fx*fx+.5*fx**3); wy=v4(-.5*fy+fy*fy-.5*fy**3,1-2.5*fy*fy+1.5*fy**3,.5*fy+2*fy*fy-1.5*fy**3,-.5*fy*fy+.5*fy**3); o=0.
        for q,p in ti.static(ti.ndrange(4,4)): o+=wy[q]*wx[p]*s.TX[I,(B+q-1)&1023,(A+p-1)&1023]
        return o
    @ti.func
    def fbm(s,u,v,f,n,g,i0):
        o=0.; a=1.
        for k in range(n): o+=a*s.T(u,v,f,i0+k); a*=g; f*=2.03
        return o
    @ti.func
    def fbml(s,u,v,f,n,g,i0,px):
        o=0.; a=1.
        for k in range(n):
            w=sat(1.7-px*f*3.)
            if w<=0.: break
            o+=a*w*s.T(u,v,f,i0+k); a*=g; f*=2.03
        return o
    @ti.func
    def rid(s,u,v,f,n,g,i0):
        o=0.; w=1.; a=1.; t=0.
        for k in range(n): r=sat(1-ti.abs(s.T(u,v,f,i0+k))*.9)**2; o+=a*w*r; w=sat(r*1.6); t+=a; a*=g; f*=2.07
        return o/t
    @ti.func
    def wrap(s,f,X,Y): # 周期海面贴图
        h,w=f.shape[0],f.shape[1]; x=(X/28.5+.5)*w-.5; y=(.5-Y/16.03125)*h-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); i0=I%w; i1=(I+1)%w; j0=J%h; j1=(J+1)%h
        return (f[j0,i0]*(1-a)+f[j0,i1]*a)*(1-b)+(f[j1,i0]*(1-a)+f[j1,i1]*a)*b
    @ti.func
    def wmap(s,f,X,Y): return tix.tex2c(f,X/36.+.5,.5-Y/20.25)
    @ti.func
    def xy(s,y,x,px): return (x+.5)*px-px*s.w2/2,px*s.h2/2-(y+.5)*px
    # ---------- 第一遍：水面高度、皮肤起伏、露出水面的部分 ----------
    @ti.kernel
    def surface(s,px:ti.f32,ox:ti.f32,oy:ti.f32,t:ti.f32,am:ti.f32):
        for y,x in s.Zf:
            X,Y=s.xy(y,x,px); Z=s.Zf[y,x]; A=s.A1[y,x]; ani=Z>-1e8 and A[3]<8; m=s.wmap(s.m1,X,Y); d=m[0]; wv=s.wrap(s.ta,X+ox,Y+oy)[0]+.05*sat(m[1]+.35)
            if d>0 and d<6: wob=s.T(X,Y,.35,2)*.9+s.T(X,Y,.9,4)*.35; wv+=.0085*am*ti.cos(6.2831853*d/.46+wob*1.6-3.1*t)*ti.exp(-d/1.1)*ti.max(ti.min(.55+.6*s.T(X,Y,.22,5),1.4),0.)*ss(0.,1.,d/.10)
            bh=0.
            if ani:
                cf=s.A2[y,x][3]>.5; LL=4.9 if cf else 13.6; a=A[0]*LL+(3.7 if cf else 0.); b=A[1]*LL*.42; n2=s.rid(a*.35,b,2.0,4,.55,3); n3=s.fbm(a,b,3.2,4,.6,5); bh=.0016*n3+.0028*sat(.55-n2)+.0008*s.fbm(a,b,9.,3,.6,2)
                if px<.004: bh+=.000035*s.fbml(a,b,40.,4,.42,1,px)*ss(.004,.0012,px); bh*=mix(1.,.62,ss(.0030,.0008,px))   # 鲸皮光滑有弹性：贴近时只剩很缓的起伏
                bh*=1-.60*s.wmap(s.m2,X,Y)[2]
            s.W1[y,x]=v4(wv,bh,1. if (ani and Z>wv) else 0.,ti.exp(-((Z-wv)/.022)**2) if ani else 0.)
    # ---------- 第二遍：水下的颜色 ----------
    @ti.kernel
    def under(s,px:ti.f32,ox:ti.f32,oy:ti.f32,t:ti.f32):
        for y,x in s.Zf:
            X,Y=s.xy(y,x,px); XW,YW=X+ox,Y+oy; Z0=s.Zf[y,x]; hit=Z0>-1e8; Z=Z0 if hit else -60.; A=s.A1[y,x]; A2=s.A2[y,x]; part=A[3] if hit else -1.; who=A2[3]; W=s.W1[y,x]; wv=W[0]; dep=ti.max(wv-Z,0.); fish=part>8; ani=hit and not fish; body=hit and part<.5; dor=hit and ti.abs(part-1)<.5; fin=part>1.5 and part<3.5; fluke=ti.abs(part-4)<.5
            m1=s.wmap(s.m1,X,Y); m2=s.wmap(s.m2,X,Y); ca=s.wrap(s.tc,XW,YW); col=v3(0.,0.,0.); skin=v3(0.,0.,0.); N=v3(0.,0.,1.); nl=0.; sh=m1[2]
            cz=(ca[0]+(ca[1]-ca[0])*sat(dep/2.2)) if dep<2.2 else (ca[1]+(ca[2]-ca[1])*sat((dep-2.2)/5)); cz=1+(cz-1)*ss(0.,1.,dep/.35)
            if hit:
                s_,l_,q_=A[0],A[1],A[2]; av=ti.abs(l_)
                if ani:
                    cf=who>.5; LL=4.9 if cf else 13.6; a=s_*LL+(3.7 if cf else 0.); b=l_*LL*.42; n1=s.fbm(a,b,.40,5,.55,1); n2=s.rid(a*.35,b,2.0,4,.55,3); n3=s.fbm(a,b,3.2,4,.6,5); n4=s.fbm(a,b,1.3,5,.6,6); fd=0.; n4+=.125*s.fbml(a,b,45.,6,.72,3,px)*ss(.007,.003,px)*(1-.80*ss(.0014,.0003,px))
                    if px<.006: fd=s.fbml(a,b,55.,6,.66,2,px)*ss(.006,.0015,px)
                    ed=s.edge(s_); wt=ss(0.,1.,(av-ed+.055*n4+.05*n1)/.085) if body else 0.
                    dk=v3(.026,.040,.058)*(1+.20*n1+.10*n3+.10*fd)+v3(.030,.036,.040)*(ti.max(ti.min(n4-.55,1.5),0.)*.55+sat(n2-.74)*1.0)
                    if cf: dk=dk*1.5+v3(.010,.013,.016)
                    pale=v3(.50,.545,.555)*(.80+.13*n1+.07*n3)*(1-(.42*sat(q_) if body else 0.)); skin=dk*(1-wt)+pale*wt; fs=(2.3 if cf else 0.)+part*3.1
                    if fin: fm=s.fbm(s_*3.4+fs,l_*.42+fs,1.15,6,.68,2); fw=ss(0.,1.,(.40+.60*fm+.55*ti.exp(-(l_/.16)**2)+.50*ss(0.,1.,(s_-.62)/.3)-1.25*ss(0.,1.,(.30-s_)/.24)-.06)/.80); skin=dk*(1-fw)+v3(.40,.455,.48)*(.86+.12*s.fbm(s_*9+fs,l_*2,2.,3,.5,4))*fw
                    if fluke: skin=dk*1.05+v3(.10,.115,.12)*(ti.max(ti.min(s.fbm(s_*4+fs,l_*1.6,1.5,5,.6,4)-.35,1.2),0.)*.40+.30*ti.exp(-((1-l_)/.05)**2)*(.6+.4*n3)+.10*ti.exp(-(l_/.10)**2))
                    if dor: skin=dk*1.1
                    if body:
                        sc=0.
                        for i in range(s.nsc):
                            c=s.sc[i]
                            if (c[5]>.5)==cf and ti.abs(s_-c[0])<.012 and ti.abs(l_-c[1])<.03: dd=ti.sqrt(((s_-c[0])*c[4])**2+((l_-c[1])*c[4]*.42)**2); sc=ti.max(sc,ti.exp(-((dd-c[2])/(.30*c[2]))**2)*c[3])
                        skin+=sc*.13*(1-.7*wt)*v3(1.,1.02,1.0)
                else: skin=v3(.10,.17,.20)*(1-av)+v3(.20,.27,.29)*(.35+who)*av
                skin=ti.max(ti.min(skin,1.),.006); N=v3(A2[0],A2[1],A2[2]).normalized()
                if ani: bx=(s.W1[y,ti.min(x+1,s.w2-1)][1]-s.W1[y,ti.max(x-1,0)][1])/(2*px); by=(s.W1[ti.max(y-1,0),x][1]-s.W1[ti.min(y+1,s.h2-1),x][1])/(2*px); kk=ti.min(1.,.35/ti.max(ti.sqrt(bx*bx+by*by),1e-6)); N-=v3(bx*kk,by*kk,0.); N=N.normalized()
                nl=sat((N.dot(L_)+.10)/1.10); ao=ti.max(ti.min(1-(m1[3]-Z)*.55,1.08),.45); e_=v3(.34,.070,.042); dn=ti.exp(-e_*dep*1.3); up=ti.exp(-e_*dep); sky=v3(.32,.60,.95)*(.50+.50*N[2])*ao
                col=skin*(nl*(1-.88*sh)*ti.pow(ti.max(ti.min(cz,3.2),.30),.8)*v3(1.55,1.42,1.22)*1.45+sky*.50)*dn*up
            big=ti.exp(.22*s.fbm(XW,YW,.05,3,.5,6)); deep=v3(.0045,.038,.082)*(big*(.35+.75*ti.max(ti.min(ca[3],3.),.2)))+v3(.003,.022,.022)*ti.max(ti.min(s.fbm(XW+3,YW,.035,3,.5,2),2.),0.); col+=deep*(1-ti.exp(-v3(.55,.17,.13)*dep))*(1-.25*m2[0]-.30*m2[1])
            g=s.gl[ti.min(y//s.SS,s.H-1),ti.min(x//s.SS,s.W-1)] if s.SS==1 else tix.tex2c(s.gl,(x+.5)/s.w2,(y+.5)/s.h2); col+=v3(g[0],g[1],g[2])
            if ani: col+=skin*g[3]*v3(.04,.62,1.)*.115*2.6
            s.col[y,x]=col; s.skn[y,x]=v4(skin[0],skin[1],skin[2],nl); s.nrm[y,x]=N
    @ti.func
    def edge(s,x): # 深浅肤色的分界，沿体长分段线性
        P=ti.Vector([0,.08,.20,.32,.45,.58,.70,.85,1.]); V=ti.Vector([.70,.67,.64,.60,.62,.70,.84,1.02,1.2]); o=V[8]
        for i in ti.static(range(8)):
            if x>=P[i] and x<P[i+1]: o=V[i]+(V[i+1]-V[i])*(x-P[i])/(P[i+1]-P[i])
        return o
    # ---------- 第三遍：过水面 ----------
    @ti.kernel
    def above(s,px:ti.f32,ox:ti.f32,oy:ti.f32,t:ti.f32,br:ti.f32): # br：翻身换气的程度，这时水线附近的高光随水膜渐隐
        hv=(L_+v3(0.,0.,1.)).normalized()
        for y0,x0 in s.img:
            acc=v3(0.,0.,0.)
            for sy in range(s.SS):
                for sx in range(s.SS):
                    y=y0*s.SS+sy; x=x0*s.SS+sx; X,Y=s.xy(y,x,px); Z=s.Zf[y,x]; ani=Z>-1e8 and s.A1[y,x][3]<8; hit=Z>-1e8; W=s.W1[y,x]; wv=W[0]; wet=W[2]>.5
                    gx=(s.W1[y,ti.min(x+1,s.w2-1)][0]-s.W1[y,ti.max(x-1,0)][0])/(2*px); gy=(s.W1[ti.max(y-1,0),x][0]-s.W1[ti.min(y+1,s.h2-1),x][0])/(2*px); dep=ti.max(wv-(Z if hit else -60.),0.); d1=0. if wet else ti.min(dep,2.2)
                    o=tix.tex2c(s.col,(x+.5-.25*gx*d1/px)/s.w2,(y+.5+.25*gy*d1/px)/s.h2); sl=gx*gx+gy*gy; F=.050+.55*sat(1-1/ti.sqrt(1+sl)); skyc=v3(.13,.23,.42)*(1+2.6*ti.max(ti.min(gx*L_[0]*1.6+gy*L_[1]*1.6,.9),-.35)); o=o*(1-F)+skyc*(F*1.7)
                    q=s.wrap(s.ta,X+ox,Y+oy); gl=ti.exp(-((-(gx*1.35+q[1])-HX[0])**2+(-(gy*1.35+q[2])-HX[1])**2)/(2*.034**2))
                    if not wet: o+=gl*.9*v3(1.,.94,.85)*1.2
                    bl=s.W2[y,x]; dry=bl[0]; m1=s.wmap(s.m1,X,Y)
                    if dry>.002:
                        N=s.nrm[y,x]; k=s.skn[y,x]; sk=v3(k[0],k[1],k[2]); H_=sat(N.dot(hv)); film=sat(.6+.5*s.T(X,Y,2.2,3)); sp=(ti.pow(H_,120.)*.55*film+ti.pow(H_,22.)*.075)*mix(1.,.36,ss(.0016,.0003,px)); sp*=mix(1.,.06+.94*ss(0.,1.,(Z-wv)/.09+.35*(s.fbm(X,Y,5.,4,.55,5)-.5)),br); ao=ti.max(ti.min(1-(m1[3]-Z)*.55,1.08),.45); sky=v3(.32,.60,.95)*(.50+.50*N[2])*ao
                        dc=sk*(k[3]*(1-.88*m1[2])*v3(1.55,1.42,1.22)*.95*v3(.86,.97,1.10)+sky*.72)+sp*v3(1.35,1.42,1.45)+v3(.35,.55,.85)*(.030*(1-N[2])**2+.012); o=o*(1-dry)+dc*dry
                    fz_=ss(.0015,.0065,px); foam=sat(bl[1]*.9)*sat(s.fbm(X,Y,1.6,4,.55,1)*.6+.25); foam*=mix(.30+.70*sat(s.fbml(X,Y,30.,6,.8,2,px)*1.6-.3),1.,fz_)*mix(1.,.10,ss(.0020,.0003,px));      # 贴着皮肤看时没有成片的泡沫
                    o=o*(1-foam*.38)+v3(.45,.66,.80)*foam*.38; acc+=o
            s.img[y0,x0]=acc/(s.SS*s.SS)
    # ---------- 一格 ----------
    def tiles(s,d):
        R=np.exp(-1j*s.om*d).astype(np.complex64) if abs(d)>1e-6 else 1.; f1=(s.F1+s.F2)*R; f5=s.F5*R; ir=lambda F:sf.irfft2(F,s=(s.ny,s.nx),workers=NH).astype(np.float32); wv,gx,gy=ir(f1),ir(1j*s.kx*f5),-ir(1j*s.ky*f5)
        cx=lambda F:F  # 焦散：逐束追踪折射月光，按深度取三层
        n=4//s.q; h,w=s.ny//n,s.nx//n; m=np.concatenate([f1[:h//2],f1[-(h//2):]])[:,:w//2+1]/n**2; K=lambda a:np.concatenate([a[:h//2],a[-(h//2):]])[:,:w//2+1]; kx,ky,k=K(s.kx),K(s.ky),K(s.k); L=m*np.exp(-(k*.05)**2); i2=lambda F:sf.irfft2(F,s=(h,w),workers=NH).astype(np.float32); a,b=i2(1j*kx*L),-i2(1j*ky*L); p=TW/w; J,I=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); o=[]
        for depth in (1.2,3.5,9.): c=caust(J-.25*a*depth*1.7/p,I+.25*b*depth*1.7/p,w,h); o.append(sf.rfft2(c,workers=NH))
        Lz=LD[:2]/LD[2]; S=sum(o[2]*np.exp(-.5*(k*(.15+.05*z))**2)*np.exp(1j*(kx*Lz[0]*z-ky*Lz[1]*z)) for z in (1,4,9))/3; B=np.exp(-.5*(k*.022)**2); s.ta.from_numpy(np.stack([wv,gx,gy,0*wv],-1)); s.tc.from_numpy(np.stack([i2(o[0]*B),i2(o[1]*B),i2(o[2]*B),i2(S)],-1)); s.slope=np.hypot(sf.irfft2(1j*kx*m,s=(h,w),workers=NH),sf.irfft2(1j*ky*m,s=(h,w),workers=NH)).astype(np.float32)
    def maps(s,M): # 以米计的整幅底图：鲸的轮廓、月影、遮蔽
        R=Raster(RW,RH,RFW,1); [R.draw(P,F,V[:,3:4]) for P,F,V,N in M]; px=RFW/RW; Z=R.Z; an=Z>-1e8; Zm=np.where(an,Z,-60.).astype(np.float32); B=lambda a,m_:lens.blur(np.asarray(a,np.float32),m_/px); near=(an&(Z>-.55)).astype(np.uint8); dist=cv2.distanceTransform(1-near,cv2.DIST_L2,5).astype(np.float32)*px if near.any() else np.full(Z.shape,99,np.float32); Zh=B(np.where(an,np.maximum(Zm,-1.2),-1.2),.18); Zf=np.where(an,Z,-9.).astype(np.float32); sh=np.zeros_like(Zf)
        for q in range(1,30): t_=q*.10; z=cv2.warpAffine(Zf,np.float32([[1,0,-LD[0]/LD[2]*t_/px],[0,1,LD[1]/LD[2]*t_/px]]),(RW,RH),flags=cv2.INTER_LINEAR,borderValue=-9.); sh=np.maximum(sh,np.clip((z-(Zf+t_)-.05)/.16,0,1)*(1-.018*q))
        sdw=B(cv2.warpAffine(an.astype(np.float32),np.float32([[1,0,-LD[0]/LD[2]*4./px],[0,1,LD[1]/LD[2]*4./px]]),(RW,RH)),.9); s.m1.from_numpy(np.stack([dist,Zh,B(sh,.045),B(np.maximum(Zf,Zm-1.2),.32)],-1)); s.m2.from_numpy(np.stack([B(np.where(an,np.exp(np.clip(Zm,-9,0)/3.),0.),.7),sdw,B((Zm>.01)*1.,.10)],-1)); s.att=np.where(an,np.exp(-np.clip(-Zm,0,9)*.2)*.16,1.).astype(np.float32)
    def glow(s,t,fw,ox,oy,fishes):
        W,H=s.W,s.H; px=fw/W; T0,dt,dx,cx=s.wk; q=(t-T0)/dt; q1=int(q); a=(q-s.born[:,2])*dt; m=(a>0)&(a<8.5); b=s.born[m]; a=a[m]; x,y=advance(b[:,0],b[:,1],b[:,2],s.vel,dx,cx,max(q1,0),dt,q-q1); L=b[:,3]*np.exp(-a/2.1)*np.clip(a/.12,0,1); r=np.random.default_rng(31)
        bx,by,bl,bp=s.bg; bx=(bx-ox+24)%48-24; by=(by-oy+14)%28-14; f=fishes; n_=24; u=r.random((s.nf,n_)); fx,fy,fz,fa,fl=f; g=(fz[:,None]*0+1); tx=(fx[:,None]-np.cos(fa)[:,None]*(fl[:,None]*.4+u*.7)+r.normal(0,.015,(s.nf,n_))).ravel(); ty=(fy[:,None]-np.sin(fa)[:,None]*(fl[:,None]*.4+u*.7)+r.normal(0,.015,(s.nf,n_))).ravel(); tl=(np.exp(-u*3.)*np.exp(fz*.22)[:,None]*r.pareto(2.,(s.nf,n_))*.22*50/n_).ravel()
        X=np.concatenate([x,bx,tx]).astype(np.float32); Y=np.concatenate([y,by,ty]).astype(np.float32); A=np.concatenate([L,bl*(.75+.25*np.sin(bp+t*1.7)),tl]).astype(np.float32); k=(np.abs(X)<fw/2+2.5)&(np.abs(Y)<fw*H/W/2+2.5); X,Y,A=X[k],Y[k],A[k]
        h,w=s.slope.shape; xw=((X+ox)/TW+.5)%1*w; yw=(.5-(Y+oy)/TH)%1*h; sl=at(s.slope,xw,yw,np.empty_like(X)); at_=at(s.att,(X/RFW+.5)*RW,(.5-Y/(RFW*RH/RW))*RH,np.empty_like(X)); A=A*(.45+1.15*sm((sl-.02)/.13))*at_
        p=1. if px>.0035 else 1.; acc=np.zeros((H,W),np.float32); splat(acc,X/px+W/2,H/2-Y/px,A*(.00859/px)**2,max(.45,.0022/px)); B=lambda a,m_:lens.blur(a,m_/px); g1,g2,g3,g4=B(acc,.018),B(acc,.07),B(acc,.24),B(acc,.80); G=(acc*.10+g1*.50)[...,None]*C(.14,.74,.95)+(g2*.85)[...,None]*C(.030,.56,.80)+(g3*1.35)[...,None]*C(.008,.38,.62)+(g4*1.9)[...,None]*C(.002,.17,.42); G*=.115; G=G/(1+G.max(-1,keepdims=True)*.55); s.gl.from_numpy(np.concatenate([G,(g3*1.6+g4*2.6)[...,None]],-1).astype(np.float32))
    def frame(s,t,w):
        d=t-s.tr; W,H=s.W,s.H; fw=w; px=fw/s.w2; am=wm.speed(t)/1.55; br=wm.breath(t); off=(wm.travel(t)-wm.travel(s.tr))*wm.HEAD; ox,oy=float(off[0]),float(off[1])
        q=1. if W>=1500 else .6; A,B,m,c=hb.pair(s.T_,int(1300*q),int(900*q),t=d,amp=.25+.75*am,drift=float(wm.drift(t,s.tr)),roll=-23.*br,lift=.10*br); M=A+B; s.maps(M); R=Raster(s.w2,s.h2,fw,8)
        for who,A_ in ((0.,A),(1.,B)):
            for P,F,V,N in A_: R.draw(P,F,np.concatenate([V,N,np.full((len(V),1),who)],-1))
        P,F,V,fi=s.fish(t); R.draw(P,F,V); s.Zf.from_numpy(R.Z); s.A1.from_numpy(R.A[...,:4].copy()); s.A2.from_numpy(R.A[...,4:].copy()); s.tiles(d); s.glow(t,fw,ox,oy,fi)
        s.surface(px,ox,oy,d,.45+.55*am); a=s.W1.to_numpy(); s.W2.from_numpy(np.stack([lens.blur(a[...,2].copy(),.018/px),lens.blur(a[...,3].copy(),.020/px)],-1)); s.under(px,ox,oy,d); s.above(px,ox,oy,d,float(np.clip(br*1.6,0,1))); out=s.img.to_numpy(); out=s.bar.overlay(out,t+20.,fw,float(np.cos(np.radians(23.)*br))); out=s.mist(out,t,fw,m)
        b=np.minimum(out,5); return out+lens.blur(b,W*.006)*.06+lens.blur(b,W*.03)*.05
    def mist(s,out,t,fw,m):
        W,H=s.W,s.H
        if s.eye is not None: # 贴回定稿的眼睛；翻身时随身体倾斜
            im,al,f=s.eye; h,w=al.shape; k=W*f/fw/w; q=im*1.27; a=al
            while k<.5: q=cv2.resize(q,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); a=cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); k*=2
            h,w=a.shape; c=np.cos(np.radians(23)*wm.breath(t)); M=np.float32([[k,0,W/2-k*w/2],[0,k*c,H/2-k*c*h/2]]); q=cv2.warpAffine(q,M,(W,H),flags=cv2.INTER_LINEAR); a=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR)[...,None]; out=out*(1-a)+q*a
        d=t-wm.BLOW
        if d<=0 or d>7: return out
        # 换气：暖湿的气流冲出气孔，在冷空气里凝成雾柱，被月光照亮，随后留在原地被鲸甩在身后
        r=np.random.default_rng(5); n=520; b=r.beta(1.2,2.2,n)*1.05; a=d-b; k=a>0; P0=np.array([[.200,0,float(hb.ZD(.200))]]); p=m(P0)[0]; dr=m(P0+[[-.004,0,.03]])[0]-p; dr/=np.linalg.norm(dr); dr=dr*[.42,.42,1]+[0,0,.35]; sp=r.normal(0,.13,(n,3)); v=(dr+sp)*(5.2+2.6*r.random(n)*(1-b*.5))[:,None]; g=(1-np.exp(-2.3*np.maximum(a,0)))/2.3; w_=np.array([.30,-.12])-wm.speed(t)*wm.HEAD*.9
        x=p[0]+v[:,0]*g+w_[0]*np.maximum(a,0)*np.clip(a,0,1); y=p[1]+v[:,1]*g+w_[1]*np.maximum(a,0)*np.clip(a,0,1); R=.045+.50*(1-np.exp(-1.1*np.maximum(a,0)))*(.6+.8*r.random(n))+.05*np.maximum(a,0); A=.0062/R**1.55*np.exp(-np.maximum(a,0)/1.9)*k*(.5+r.random(n))
        q=2 if W>=960 else 1; h2,w2=H//q,W//q; px=fw/w2; tau=np.zeros((h2,w2),np.float32); puffs(tau,(x/px+w2/2).astype(np.float32),(h2/2-y/px).astype(np.float32),(R/px).astype(np.float32),A.astype(np.float32)); X,Y=lens.grid(w2,h2,fw); X=X-w_[0]*d*.8; Y=Y-w_[1]*d*.8; T=s.T_; nz=T(X,Y+.25*d,.9,2)*.55+T(X+.3*d,Y,2.3,4)*.42+T(X,Y,5.5,1)*.30+T(X,Y,12.,3)*.18; tau*=np.exp(np.clip(1.15*nz,-2.2,1.6)-.35); gx=lens.blur(tau,.10/px); sh=np.clip(.62+.9*(gx-np.roll(gx,int(max(.16/px,1)),1))/(gx+.05),.25,1.35)
        o=np.stack([1-np.exp(-tau),sh],-1); o=cv2.resize(o,(W,H),interpolation=cv2.INTER_LINEAR); f=o[...,:1]*.93; col=C(.80,.92,1.06)*.92; out=out*(1-f)+(col*o[...,1:])*f
        nd=900; bd=r.random(nd)*.5; a=d-bd; k=(a>0)&(a<1.3); v=(dr+r.normal(0,.17,(nd,3)))*(6+5*r.random(nd))[:,None]; g=(1-np.exp(-1.2*np.maximum(a,0)))/1.2; x=(p[0]+v[:,0]*g)[k]; y=(p[1]+v[:,1]*g)[k]; c=(.5*np.exp(-a[k]*2.2)*r.pareto(2.,nd)[k])[:,None]*C(1.,1.,1.)*(.02/(fw/W))**1.2; o=np.zeros((H,W,3),np.float32); lens.stars(o,x/(fw/W)+W/2,H/2-y/(fw/W),np.minimum(c,40),max(.6,.006/(fw/W))); return out+o
@njit(parallel=True,fastmath=True,cache=True)
def puffs(o,x,y,r,a):
    H,W=o.shape; nb=16; hb=H//nb+1
    for t in prange(nb):
        for i in range(len(x)):
            if a[i]<=0: continue
            R=2.8*r[i]+1; k=1/(2*r[i]*r[i])
            for p in range(max(int(y[i]-R),t*hb),min(int(y[i]+R)+1,(t+1)*hb,H)):
                gy=np.exp(-k*(p+.5-y[i])**2)*a[i]
                for q in range(max(int(x[i]-R),0),min(int(x[i]+R)+1,W)): o[p,q]+=gy*np.exp(-k*(q+.5-x[i])**2)
@njit(fastmath=True,cache=True)
def caust(x,y,w,h):
    o=np.zeros((h,w),np.float32)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            a=x[i,j]; b=y[i,j]; p=int(np.floor(a)); q=int(np.floor(b)); u=a-p; v=b-q; p0=p%w; p1=(p+1)%w; q0=q%h; q1=(q+1)%h; o[q0,p0]+=(1-u)*(1-v); o[q0,p1]+=u*(1-v); o[q1,p0]+=(1-u)*v; o[q1,p1]+=u*v
    return o
make=Whales
