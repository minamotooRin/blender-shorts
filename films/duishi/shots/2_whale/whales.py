"""母与子：月夜的小笠原海面，从天顶正下看。样张 s16_whales.py 是定稿，画面宽 28.5 米那一刻与它一致；这里让鲸游动、海浪起伏、尾迹生长、母鲸换一次气。
俯视加平行投影，每个像素只有一条竖直视线，折射、吸收、焦散和倒影都直接算出，没有随机噪点。"""
import os, sys, numpy as np, cv2, scipy.fft as sf, taichi as ti; from numba import njit, prange
from shortkit import tix, lens, lumen; from shortkit.stage import Shot, fine; from shortkit.noise import Tex, band2; from shortkit.raster import Depth, height, bary, quads; from shortkit.tix import v2, v3, v4, sat, ss, mix, noise2
import humpback as hb, whale_motion as wm; from humpback import ROOT; from gaze import Gaze; from barnacles import Barnacles
LOOK={'whales':{'ev':.55,'contrast':1.15,'sat':1.}}
SIMS={'eye_decal':{'script':'sims/eye_decal.py','args':['{cache}/eye_decal.npz'],'makes':'eye_decal.npz','deps':['shots/stills/s14_eye.py','shots/2_whale/eyeskin.py']},'whale_wake':{'script':'sims/whale_wake.py','args':['{cache}/whale_wake.npz'],'makes':'whale_wake.npz','deps':['shots/stills/s16_whales.py','shots/2_whale/humpback.py','shots/2_whale/whale_motion.py']}}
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
        lumen.init(); W,H=s.W,s.H; s.SS=2 if fine(W,1920) and s.ctx.q>=1 else 1; s.w2,s.h2=W*s.SS,H*s.SS; s.T_=Tex(1024,8,8); s.TX=tix.field(np.stack(s.T_.t)); s.tr=wm.tref(s.ctx.film)
        # 海浪：定稿样张的风浪谱，按深水色散关系各自前进；低清预览时裁掉高频
        kx,ky=np.meshgrid(np.fft.rfftfreq(3840,TW/3840)*2*np.pi,np.fft.fftfreq(2160,TW/3840)*2*np.pi); k=np.hypot(kx,ky); wa=np.arctan2(ky,kx); r3=np.random.default_rng(12); s.q=1 if W>=1500 else 2; s.nx,s.ny=3840//s.q,2160//s.q
        cut=lambda F:np.concatenate([F[:s.ny//2],F[-(s.ny//2):]])[:,:s.nx//2+1]/s.q**2
        def sea(k0,k1,rms,spread,d0): a=np.where(k>0,np.maximum(k,1e-6)**-1.9,0)*np.exp(-(k0/np.maximum(k,1e-6))**4)*np.exp(-(k/k1)**2)*(np.cos((wa-d0)/1.)**2*spread+1-spread); F=sf.rfft2(r3.standard_normal((2160,3840)),workers=NH)*a; f=sf.irfft2(F,s=(2160,3840),workers=NH); return cut((F/f.std()*rms).astype(np.complex64))
        s.F1=sea(.9,9.,.050,.75,.9); s.F2=sea(6.,45.,.0028,.5,.6); s.F5=sea(20.,260.,.0024,.3,.4); s.kx,s.ky,s.k=[cut(a)*s.q**2 for a in (kx,ky,k)]; s.om=np.sqrt(9.81*s.k*(1+(s.k/370.)**2)).astype(np.float32); s.tp=TW/s.nx
        s.ta=ti.Vector.field(4,ti.f32,(s.ny,s.nx)); s.tc=ti.Vector.field(4,ti.f32,(s.ny//(4//s.q),s.nx//(4//s.q)))
        s.m1=ti.Vector.field(4,ti.f32,(RH,RW)); s.m2=ti.Vector.field(3,ti.f32,(RH,RW)); d=(s.h2,s.w2); s.Zf=ti.field(ti.f32,d); s.A1=ti.Vector.field(4,ti.f32,d); s.A2=ti.Vector.field(4,ti.f32,d); s.W1=ti.Vector.field(4,ti.f32,d); s.W2=ti.Vector.field(2,ti.f32,d); s.col=ti.Vector.field(3,ti.f32,d); s.skn=ti.Vector.field(4,ti.f32,d); s.nrm=ti.Vector.field(3,ti.f32,d); s.A3=ti.Vector.field(3,ti.f32,d); s.A4=ti.Vector.field(4,ti.f32,d); s.hd=ti.Vector.field(4,ti.f32,d); s.gl=ti.Vector.field(4,ti.f32,(H,W)); s.img=ti.Vector.field(3,ti.f32,(H,W))
        rs=np.random.default_rng(9); sc=[]
        for A0,cnt,Lw in ((0,64,13.6),(1,9,4.9)): # 藤壶脱落后的旧疤：大小按长尾分布，有的只剩一段弧，有的褪成一片浅斑
            for _ in range(cnt): s0,l0,r0=rs.beta(1.3,1.9)*.92,rs.uniform(-.85,.85),min(.014*(1+rs.pareto(1.9)),.062)*(.6 if A0 else 1); sc.append((s0,l0,r0,rs.uniform(.12,1.)**1.4,Lw,A0,rs.uniform(0,6.283),rs.random()))
        s.sc=tix.field(np.array(sc,np.float32),True); s.nsc=len(sc); s.bar=Barnacles(W,H); s.fish_setup()
        z=np.load(s.ctx.cache/'whale_wake.npz'); s.vel=z['vel'].astype(np.float32); s.born=z['born']; s.wk=(float(z['T0']),float(z['dt']),float(z['dx']),float(z['cx'])); r=np.random.default_rng(21); n=170000; s.bg=(r.uniform(-24,24,n).astype(np.float32),r.uniform(-14,14,n).astype(np.float32),np.minimum(r.pareto(1.6,n)*.22,9).astype(np.float32)*.84,r.uniform(0,6.28,n).astype(np.float32))
        # 头部的皮肤贴图和鲸眼的近景，与鲸眼一段同一套（sims/eye_decal.py）；fix: 每个顶点固定不变的材质坐标，都在样张姿态里量好，胸鳍怎么摆，斑纹和细纹都钉在皮肤上；其中三项是母鲸身体和胸鳍离眼睛的平面位置，供头部贴图用，到肩部不断开
        z=np.load(s.ctx.cache/'eye_decal.npz'); mip=lambda a,n:[a]+(mip(cv2.resize(cv2.GaussianBlur(a,(0,0),.85),(a.shape[1]//2,a.shape[0]//2),interpolation=cv2.INTER_AREA),n-1) if n>1 else []); s.at1,s.at2=[[tix.field(a,True) for a in mip(z[k].astype(np.float32),n)] for k,n in (('a1',4),('a2',5))]; s.gz=Gaze(s.ctx.cache); s.mq=1. if W>=1500 else .6; M=hb.pair(s.T_,int(1300*s.mq),int(900*s.mq),full=True)[:2]
        fix=[np.concatenate([V[:,:4],np.full((len(V),1),who),np.concatenate([P[:,:2]*100,N[:,2:3]],-1) if who==0 and V[0,3] in (0,2,3) else np.zeros((len(V),3)),V[:,4:]],-1).astype(np.float32) for who,A in enumerate(M) for P,_,V,N in A]; n=np.cumsum([0]+[len(v) for v in fix]); F=np.concatenate([f+k for (_,f,_,_),k in zip(M[0]+M[1],n)]); s.nv=int(n[-1])
        s.fx=ti.Vector.field(12,ti.f32,s.nv); s.fx.from_numpy(np.concatenate(fix)); s.D0=Depth(RW,RH,F); s.D1=Depth(s.w2,s.h2,np.concatenate([F,s.fF+s.nv]))
    @ti.kernel
    def attrs(s,key:ti.template(),F:ti.template(),P:ti.types.ndarray(dtype=ti.f32,ndim=2),N:ti.types.ndarray(dtype=ti.f32,ndim=2),V:ti.types.ndarray(dtype=ti.f32,ndim=2),fw:ti.f64): # 每个像素的高度、材质坐标、法线：鲸的材质坐标固定在 fx 里，法线 N 和鱼的 V 逐帧给
        for y,x in key:
            k=key[y,x]; z=height(k); s.Zf[y,x]=z; a=ti.Vector.zero(ti.f32,15)
            if z>-1e8:
                t,b=bary(k,F,P,y,x,s.w2,s.h2,fw)
                for q in ti.static(range(3)):
                    i=t[q]
                    if i<s.nv:
                        f=s.fx[i]
                        for c in ti.static(range(4)): a[c]+=b[q]*f[c]
                        for c in ti.static(range(3)): a[4+c]+=b[q]*N[i,c]
                        for c in ti.static(range(8)): a[7+c]+=b[q]*f[4+c]
                    else:
                        for c in ti.static(range(8)): a[c]+=b[q]*V[i-s.nv,c]
            s.A1[y,x]=v4(a[0],a[1],a[2],a[3]); s.A2[y,x]=v4(a[4],a[5],a[6],a[7]); s.A3[y,x]=v3(a[8],a[9],a[10]); s.A4[y,x]=v4(a[11],a[12],a[13],a[14])
    def fish_setup(s): # 鱼群绕开鲸，排成几股流线；股与股之间留出水色，股内疏密不匀
        r=np.random.default_rng(4); nf=3400; k=r.choice(9,nf,p=np.array([.17,.15,.14,.13,.12,.10,.08,.06,.05])); th=r.uniform(-1.85,.62,nf*3); q=(.5+.5*np.sin(th*5.1+np.repeat(k,3)*2.1))*(.5+.5*np.sin(th*11.3-np.repeat(k,3)*1.3)); th=np.array([v[np.argmax(w_+r.random(3)*.45)] for v,w_ in zip(th.reshape(-1,3),q.reshape(-1,3))])
        s.f=dict(th=th,k=k,off=(np.array([0,-.75,.80,1.55,-1.35,2.4,3.3,4.3,5.6])[k]+r.normal(0,.17,nf)*(1+.35*k)),jx=r.normal(0,.22,nf),jy=r.normal(0,.22,nf),fa=r.normal(0,.20,nf)+(r.random(nf)<.10)*r.normal(0,.7,nf),fz=-2.6-r.gamma(2.2,1.0,nf)-.35*k,fl=np.clip(.185*np.exp(r.normal(0,.30,nf)),.09,.36)); q=r.random((nf,4)); s.f['ph']=q[:,0]*6.28; s.f['c']=q[:,1]; s.f['sh']=q[:,2]; s.f['gl']=np.where(q[:,3]<.30,q[:,3]/.30*2.,0.); s.nf=nf
        t=np.linspace(0,1,9); F=quads(9,3); s.fF=(F[None]+np.arange(nf)[:,None,None]*27).reshape(-1,3).astype(np.int32)
    def lane(s,th,off,d): return 7.0+off+.95*np.sin(th*2.4+1+.16*d)+.38*np.sin(th*5.3-.30*d+off)   # 一股鱼的走向，随时间慢慢起伏
    def fish(s,t):
        f=s.f; d=t-s.tr; tau=-d; th=f['th']+.034*d+.018*np.sin(.7*t+f['ph']); op=1-.16*(1-np.exp(-max(tau,0)/5.)); xy=lambda a:(lambda rad:(-1.0+rad*1.30*np.cos(a),1.2+rad*np.sin(a)))(s.lane(a,f['off'],d)*op); x,y=xy(th); x1,y1=xy(th+.01); hd=np.arctan2(y1-y,x1-x); x=x+f['jx']; y=y+f['jy']; fa=hd+f['fa']+.10*np.sin(1.9*t+f['ph']); z=f['fz']; L=f['fl']; u=np.linspace(0,1,9); wd=np.array([.001,.040,.062,.066,.056,.040,.021,.012,.052])
        # 转向的波沿着鱼群传过去，轮到谁谁侧一下身，银色的腹侧亮一瞬
        wv=np.cos(6.283*(th*1.15+.10*f['k']-.42*t)+1.3*(f['sh']-.5)); fl=np.where(f['sh']<.55,np.clip((wv-.93)/.07,0,1)**2,0)*(.35+.65*f['c']); wide=1-.45*fl
        bend=.09*np.sin(f['ph']+d*13.*(.185/L)**.5)[:,None]; ox=(.5-u)[None]*L[:,None]; off=bend*L[:,None]*u[None]**2*1.2; v=np.stack([off+wd[None]*(L*wide)[:,None]*g for g in (-1,0,1)],-1); ca,sa=np.cos(fa)[:,None,None],np.sin(fa)[:,None,None]; o=ox[...,None]
        P=np.stack([x[:,None,None]+o*ca-v*sa,y[:,None,None]+o*sa+v*ca,np.broadcast_to(z[:,None,None],v.shape)+np.array([0,1,0])*.045*L[:,None,None]],-1).reshape(-1,3); a=np.broadcast_to(np.array([-1.,0,1.]),v.shape); V=np.stack([np.broadcast_to(u[None,:,None],v.shape),a,np.broadcast_to(fl[:,None,None],v.shape),0*v+9.,-sa*a*.6,ca*a*.6,0*v+1,np.broadcast_to(f['c'][:,None,None],v.shape)],-1).reshape(-1,8); return P,s.fF,V,(x,y,z,fa,L)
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
    @ti.func
    def head(s,X,Y,px): # 头部皮肤贴图：起伏（厘米）、明暗、水膜粗糙度、浅色疤痕；X、Y 是样张姿态里离眼睛的厘米数
        k=ss(27.,22.,ti.abs(X))*ss(22.,17.5,ti.abs(Y)); a=v4(0.,0.,0.,0.); b=v4(0.,0.,0.,0.); e=px*100*1.3; l1=ti.max(ti.log(e/.036)/.6931,0.); l2=ti.max(ti.log(e/.146)/.6931,0.)
        for q in ti.static(range(5)): g=sat(1-ti.abs(ti.min(l2,4.)-q)); a+=g*(tix.tex2c(s.at2[q],X/300.+.5,.5-Y/300.) if g>0. else v4(0.,0.,0.,0.))
        for q in ti.static(range(4)): g=k*sat(1-ti.abs(ti.min(l1,3.)-q)); b+=g*(tix.tex2c(s.at1[q],X/54.+.5,.5-Y/44.) if g>0. else v4(0.,0.,0.,0.))
        return a*(1-k)+b
    @ti.func
    def coat(s,A,E,LL,of,q): # 皮肤纹理的坐标，单位米。q=0 按体表铺（沿身体、绕身体），q=1 按胸鳍铺（离前缘的弧长、沿翼展）；肩部两套都算，按 E[2] 过渡，两边的疏密和走向一致
        o=v2(A[0]*LL+of,A[1]*LL*.42)
        if A[3]>1.5 and A[3]<3.5: o=v2(E[0]*LL+of,E[1]*LL*.42) if q==0 else v2(A[2]*LL+of+7.3*A[3],A[0]*LL*.335+1.7)
        return o
    # ---------- 第一遍：水面高度、皮肤起伏、露出水面的部分 ----------
    @ti.kernel
    def surface(s,px:ti.f32,ox:ti.f32,oy:ti.f32,t:ti.f32,am:ti.f32,thin:ti.f32,rim:ti.f32): # thin：水线外多深以内（米）还只是一层清水，看得清皮肤；rim：这层清水最少有多深，身侧越陡越深，水线从哪边看都是一段渐变，不是一道边
        for y,x in s.Zf:
            X,Y=s.xy(y,x,px); Z=s.Zf[y,x]; A=s.A1[y,x]; ani=Z>-1e8 and A[3]<8; m=s.wmap(s.m1,X,Y); d=m[0]; wv=s.wrap(s.ta,X+ox,Y+oy)[0]+.05*sat(m[1]+.35)
            if d>0 and d<6: wob=s.T(X,Y,.35,2)*.9+s.T(X,Y,.9,4)*.35; wv+=.0085*am*ti.cos(6.2831853*d/.46+wob*1.6-3.1*t)*ti.exp(-d/1.1)*ti.max(ti.min(.55+.6*s.T(X,Y,.22,5),1.4),0.)*ss(0.,1.,d/.10)
            bh=0.; Q=s.A3[y,x]; E=s.A4[y,x]; fin=A[3]>1.5 and A[3]<3.5; bw=1.-(E[2] if fin else 0.); hz=0.; h4=v4(0.,1.,.25,0.); nz=ti.max(s.A2[y,x][2],.35); sho=s.shoulder(y,x); tn=ti.max(thin,(rim*ti.max(bw,sho) if A[3]<.5 or fin else 0.)*(1+1.4*ti.sqrt(ti.max(1-nz*nz,0.))/nz))*(1+1.6*sho)      # 水线横过肩部时，出水与没水的明暗拉成更长的一段渐变，看不出一道分界
            if ani and (A[3]<.5 or fin) and s.A2[y,x][3]<.5: hz=ss(142.,95.,v2(Q[0],Q[1]*1.05).norm())*ss(.12,.40,Q[2])*bw
            if hz>0.: h4=s.head(Q[0],Q[1],px)
            s.hd[y,x]=v4(hz,h4[1],h4[2],h4[3])
            if ani:
                cf=s.A2[y,x][3]>.5; LL=4.9 if cf else 13.6; kn_=1./ti.sqrt(bw*bw+(1-bw)*(1-bw))
                for q in ti.static(range(2)):
                    k_=bw if q==0 else 1-bw
                    if k_>.001:
                        c_=s.coat(A,E,LL,3.7 if cf else 0.,q); a=c_[0]; b=c_[1]; n2=s.rid(a*.35,b,2.0,4,.55,3); n3=s.fbm(a,b,3.2,4,.6,5); bh+=k_*kn_*(.0016*n3+.0028*sat(.55-n2)+.0008*s.fbm(a,b,9.,3,.6,2))
                        if px<.004: bh+=k_*kn_*.000035*s.fbml(a,b,40.,4,.42,1,px)*ss(.004,.0012,px)
                if px<.004: bh*=mix(1.,.62,ss(.0030,.0008,px))   # 鲸皮光滑有弹性：贴近时只剩很缓的起伏
                bh=bh*(1-.90*hz)+h4[0]*.0100*hz*ss(.020,.006,px); bh*=1-.60*s.wmap(s.m2,X,Y)[2]*(1-hz)
            s.W1[y,x]=v4(wv,bh,ss(-tn-1e-3,0.,Z-wv) if ani else 0.,ti.exp(-((Z-wv)/.022)**2) if ani else 0.)
    # ---------- 第二遍：水下的颜色 ----------
    @ti.kernel
    def under(s,px:ti.f32,ox:ti.f32,oy:ti.f32,t:ti.f32,nw:ti.f32): # nw：离得很近的程度，近处天光的色温向鲸眼一段靠拢
        for y,x in s.Zf:
            X,Y=s.xy(y,x,px); XW,YW=X+ox,Y+oy; Z0=s.Zf[y,x]; hit=Z0>-1e8; Z=Z0 if hit else -60.; A=s.A1[y,x]; A2=s.A2[y,x]; E=s.A4[y,x]; part=A[3] if hit else -1.; who=A2[3]; W=s.W1[y,x]; wv=W[0]; dep=ti.max(wv-Z,0.); fish=part>8; ani=hit and not fish; body=hit and part<.5; dor=hit and ti.abs(part-1)<.5; fin=part>1.5 and part<3.5; fluke=ti.abs(part-4)<.5; bw=(1. if part<.5 else 1-E[2] if fin else 0.) if hit else 0.      # bw：这一点的皮肤属于身体的程度，肩部从 1 连续降到 0
            m1=s.wmap(s.m1,X,Y); m2=s.wmap(s.m2,X,Y); ca=s.wrap(s.tc,XW,YW); col=v3(0.,0.,0.); skin=v3(0.,0.,0.); N=v3(0.,0.,1.); nl=0.; sh=m1[2]
            cz=(ca[0]+(ca[1]-ca[0])*sat(dep/2.2)) if dep<2.2 else (ca[1]+(ca[2]-ca[1])*sat((dep-2.2)/5)); cz=1+(cz-1)*ss(0.,1.,dep/.35)
            if hit:
                s_,l_,q_=A[0],A[1],A[2]; av=ti.abs(l_)
                if ani:
                    cf=who>.5; LL=4.9 if cf else 13.6; n1=0.; n2=0.; n3=0.; n4=0.; fd=0.; sb=E[0] if fin else s_; lb=E[1] if fin else l_; w0=bw if fin else 1.; kn_=1./ti.sqrt(w0*w0+(1-w0)*(1-w0))
                    for q in ti.static(range(2)):
                        k_=w0 if q==0 else 1-w0
                        if k_>.001:
                            c_=s.coat(A,E,LL,3.7 if cf else 0.,q); a=c_[0]; b=c_[1]; n1+=k_*kn_*s.fbm(a,b,.40,5,.55,1); n2+=k_*s.rid(a*.35,b,2.0,4,.55,3); n3+=k_*kn_*s.fbm(a,b,3.2,4,.6,5); n4+=k_*kn_*(s.fbm(a,b,1.3,5,.6,6)+.125*s.fbml(a,b,45.,6,.72,3,px)*ss(.007,.003,px)*(1-.80*ss(.0014,.0003,px)))
                            if px<.006: fd+=k_*kn_*s.fbml(a,b,55.,6,.66,2,px)*ss(.006,.0015,px)
                    ed=s.edge(sb); wt=ss(0.,1.,(ti.abs(lb)-ed+.055*n4+.05*n1)/.085) if bw>0. else 0.
                    dk=v3(.026,.040,.058)*(1+.20*n1+.10*n3+.10*fd)+v3(.030,.036,.040)*(ti.max(ti.min(n4-.55,1.5),0.)*.55+sat(n2-.74)*1.0)
                    HD_=s.hd[y,x]; dk=dk*(1-HD_[0])+HD_[0]*(v3(.027,.040,.057)*(1+.07*n1+.05*n3)*ti.pow(HD_[1],.45)*.86+v3(.16,.17,.175)*HD_[3]*.24)
                    if cf: dk=dk*1.5+v3(.010,.013,.016)
                    pale=v3(.50,.545,.555)*(.80+.13*n1+.07*n3)*(1-(.42*sat(q_) if body else 0.)); skin=dk*(1-wt)+pale*wt; fs=(2.3 if cf else 0.)+part*3.1
                    sk1=skin
                    if fin: fm=s.fbm(s_*3.4+fs,l_*.42+fs,1.15,6,.68,2); fw=ss(0.,1.,(.40+.60*fm+.55*ti.exp(-(l_/.16)**2)+.50*ss(0.,1.,(s_-.62)/.3)-1.25*ss(0.,1.,(.30-s_)/.24)-.35*ss(0.,1.,(.24-s_)/.12)-(1.6*ss(0.,1.,(.56+.10*fm-.12*l_-s_)/.24) if part>2.5 and not cf else 0.)-.06)/.80); skin=mix(dk*(1-fw)+v3(.40,.455,.48)*(.86+.12*s.fbm(s_*9+fs,l_*2,2.,3,.5,4))*fw,sk1,bw)   # 母鲸右胸鳍的根部在身子下面，整段是深色，白斑往外才散开；根上若横着一道白，看去就像一节节叠起来的
                    if fluke: skin=dk*1.05+v3(.10,.115,.12)*(ti.max(ti.min(s.fbm(s_*4+fs,l_*1.6,1.5,5,.6,4)-.35,1.2),0.)*.40+.30*ti.exp(-((1-l_)/.05)**2)*(.6+.4*n3)+.10*ti.exp(-(l_/.10)**2))
                    if dor: skin=dk*1.1
                    if bw>.01:
                        sc=0.
                        for i in range(s.nsc):
                            c=s.sc[i]
                            if (c[5]>.5)==cf and ti.abs(sb-c[0])<.012 and ti.abs(lb-c[1])<.03:
                                ex=(sb-c[0])*c[4]; ey=(lb-c[1])*c[4]*.42; ca_=ti.cos(c[6]); sa_=ti.sin(c[6]); e1=(ex*ca_+ey*sa_)/c[2]; e2=(ey*ca_-ex*sa_)/c[2]/(.72+.25*c[7]); dd=ti.sqrt(e1*e1+e2*e2)
                                if dd<2.2:
                                    w1=noise2(v2(e1,e2)*1.1+i*3.7,81); w2=noise2(v2(e1,e2)*3.6+i*1.9,82); w3=noise2(v2(e1,e2)*9.+i,83); dd*=1+.30*w1+.13*w2; arc=ss(-.55,.75,e1/ti.max(dd,.2)+.9*w1); ring=ti.exp(-((dd-.92)/(.13+.12*c[7]))**2)*arc*ss(-.55,.25,w2+.6*w3+.25); disc=ss(1.02,.62,dd)*(.42+.55*w2+.45*w3); k_=ss(.35,.62,c[7]); sc=ti.max(sc,sat(ring*(1-k_*.85)+disc*(.22+.55*k_))*c[3])
                        skin+=sc*bw*.115*(1-.7*wt)*v3(1.,1.02,1.0)
                else: skin=(v3(.022,.034,.044)*(1-av)+v3(.055,.075,.085)*av)*(.55+.9*who)+v3(.86,.96,1.)*q_*ti.exp(-((av-.45)/.5)**2)*ss(1.,.62,s_)*.9   # 平时只是一道暗影
                if fin: skin*=1-.40*sat(E[3])   # 褶子底下受光少
                skin=ti.max(ti.min(skin,1.),.006); N=v3(A2[0],A2[1],A2[2]).normalized()
                if ani: bx=(s.W1[y,ti.min(x+1,s.w2-1)][1]-s.W1[y,ti.max(x-1,0)][1])/(2*px); by=(s.W1[ti.max(y-1,0),x][1]-s.W1[ti.min(y+1,s.h2-1),x][1])/(2*px); kk=ti.min(1.,.35/ti.max(ti.sqrt(bx*bx+by*by),1e-6)); N-=v3(bx*kk,by*kk,0.); N=N.normalized()
                nl=sat((N.dot(L_)+.10)/1.10); ao=ti.max(ti.min(1-(m1[3]-Z)*.55,1.08),.45); e_=v3(.34,.070,.042); dn=ti.exp(-e_*dep*1.3); up=ti.exp(-e_*dep); sky=mix(v3(.32,.60,.95),v3(.42,.55,.74),nw*s.hd[y,x][0])*(.50+.50*N[2])*ao
                col=skin*(nl*(1-.88*sh)*ti.pow(ti.max(ti.min(cz,3.2),.30),.8)*v3(1.55,1.42,1.22)*1.45+sky*.50)*dn*up
            big=ti.exp(.22*s.fbm(XW,YW,.05,3,.5,6)); deep=v3(.0045,.038,.082)*(big*(.35+.75*ti.max(ti.min(ca[3],3.),.2)))+v3(.003,.022,.022)*ti.max(ti.min(s.fbm(XW+3,YW,.035,3,.5,2),2.),0.); col+=deep*(1-ti.exp(-v3(.55,.17,.13)*dep))*(1-.25*m2[0]-.30*m2[1])
            g=s.gl[ti.min(y//s.SS,s.H-1),ti.min(x//s.SS,s.W-1)] if s.SS==1 else tix.tex2c(s.gl,(x+.5)/s.w2,(y+.5)/s.h2); col+=v3(g[0],g[1],g[2])
            if ani: col+=skin*g[3]*v3(.04,.62,1.)*.115*2.6
            s.col[y,x]=col; s.skn[y,x]=v4(skin[0],skin[1],skin[2],nl); s.nrm[y,x]=N
    @ti.func
    def edge(s,x): # 深浅肤色的分界，沿体长分段线性
        P=ti.Vector([0,.08,.20,.32,.45,.58,.70,.85,1.]); V=ti.Vector([.70,.67,.64,.60,.62,.70,.84,1.02,1.2]); o=V[8]; sh=.155*ti.exp(-((x-.300)/(.066 if x<.300 else .080))**2)     # 肩部：深色从背上一直铺到胸鳍的上面，白色从鳍下经过
        for i in ti.static(range(8)):
            if x>=P[i] and x<P[i+1]: o=V[i]+(V[i+1]-V[i])*(x-P[i])/(P[i+1]-P[i])
        return o+sh
    @ti.func
    def shoulder(s,y,x): # 胸鳍落脚及其四周一圈，跨过身体与胸鳍两块网格连续变化
        A=s.A1[y,x]; E=s.A4[y,x]; o=0.; fin=A[3]>1.5 and A[3]<3.5
        if s.Zf[y,x]>-1e8 and (A[3]<.5 or fin): o=ss(1.7,.9,v2((E[0]-ROOT[0])/ROOT[2],(ti.abs(E[1])*3.14159-ROOT[1])/ROOT[3]).norm())*(ss(.50,.22,A[0]) if fin else 1.)
        return o
    # ---------- 第三遍：过水面 ----------
    @ti.kernel
    def above(s,px:ti.f32,ox:ti.f32,oy:ti.f32,t:ti.f32,br:ti.f32,nw:ti.f32,gk:ti.f32,lit:ti.f32): # lit：露出水面的皮肤向水下那一侧的明暗靠拢多少（也有天光的反光，也受同样的月光），中景里才不会成为一块深色的补丁；gk：水面碎光的强弱，贴近时又大又碎，收暗一些；br：翻身换气的程度，这时水线附近的高光随水膜渐隐
        hv=(L_+v3(0.,0.,1.)).normalized()
        for y0,x0 in s.img:
            acc=v3(0.,0.,0.)
            for sy in range(s.SS):
                for sx in range(s.SS):
                    y=y0*s.SS+sy; x=x0*s.SS+sx; X,Y=s.xy(y,x,px); Z=s.Zf[y,x]; ani=Z>-1e8 and s.A1[y,x][3]<8; hit=Z>-1e8; W=s.W1[y,x]; wv=W[0]; wet=ani and Z>wv
                    gx=(s.W1[y,ti.min(x+1,s.w2-1)][0]-s.W1[y,ti.max(x-1,0)][0])/(2*px); gy=(s.W1[ti.max(y-1,0),x][0]-s.W1[ti.min(y+1,s.h2-1),x][0])/(2*px); dep=ti.max(wv-(Z if hit else -60.),0.); d1=0. if wet else ti.min(dep,mix(.20,2.2,ss(0.,2.6,s.wmap(s.m1,X,Y)[0])))   # 身边一圈波纹又短又陡，按两米深去折射会把画面折叠起来，胸鳍根就成了一节节方块
                    for _ in ti.static(range(2)):   # 折射看过去若落在鲸身上，就按那里的水深算偏移：身体贴着水面，边缘不会被浪扯出一大块
                        jx=int(ti.floor(x-.25*gx*d1/px)); iy=int(ti.floor(y+.25*gy*d1/px)); Zt=-60.
                        for a_ in ti.static(range(2)):
                            for b_ in ti.static(range(2)): Zt=ti.max(Zt,s.Zf[ti.max(0,ti.min(s.h2-1,iy+a_)),ti.max(0,ti.min(s.w2-1,jx+b_))])
                        d1=ti.min(d1,ti.max(wv-Zt,0.))
                    o=tix.tex2c(s.col,(x+.5-.25*gx*d1/px)/s.w2,(y+.5+.25*gy*d1/px)/s.h2); sl=gx*gx+gy*gy; F=.050+.55*sat(1-1/ti.sqrt(1+sl)); skyc=v3(.13,.23,.42)*(1+2.6*ti.max(ti.min(gx*L_[0]*1.6+gy*L_[1]*1.6,.9),-.35)); o=o*(1-F)+skyc*(F*1.7)
                    q=s.wrap(s.ta,X+ox,Y+oy); nc=ss(.0060,.0022,px*s.SS); sg=mix(.034,.050,nc); gl=ti.exp(-((-(gx*1.35+q[1])-HX[0])**2+(-(gy*1.35+q[2])-HX[1])**2)/(2*sg*sg))*mix(1.,.45,nc)
                    if not wet: o+=gl*.9*v3(1.,.94,.85)*1.2*gk
                    bl=s.W2[y,x]; dry=bl[0]; m1=s.wmap(s.m1,X,Y)
                    if dry>.002:
                        N=s.nrm[y,x]; k=s.skn[y,x]; sk=v3(k[0],k[1],k[2]); H_=sat(N.dot(hv)); film=sat(.6+.5*s.T(X,Y,2.2,3)); sp=(ti.pow(H_,120.)*.55*film+ti.pow(H_,22.)*.075)*mix(1.,.36,ss(.0016,.0003,px)); hz=s.hd[y,x]; cr=.17+(hz[2]-.17)*.30; k1=2./(cr*cr); H2=sat(N.dot(v3(-.267,.119,.956))); sp=mix(sp,ti.pow(H_,380.)*.42*sat(.15+1.1*s.T(X*.7,Y*2.2,3.1,6)+.5*(k1-60.)/60.)+ti.pow(H_,k1)*.085*film+ti.pow(H_,16.)*.016+ti.pow(H2,30.)*.022,hz[0]); sp*=mix(1.,.06+.94*ss(0.,1.,(Z-wv)/.09+.35*(s.fbm(X,Y,5.,4,.55,5)-.5)),br); ao=ti.max(ti.min(1-(m1[3]-Z)*.55,1.08),.45); sky=mix(v3(.32,.60,.95),v3(.42,.55,.74),nw*hz[0])*(.50+.50*N[2])*ao
                        dc=sk*(k[3]*(1-.88*m1[2])*v3(1.55,1.42,1.22)*mix(.95,1.30,lit)*v3(.86,.97,1.10)+sky*.72)+sp*v3(1.35,1.42,1.45)+v3(.35,.55,.85)*(.030*(1-N[2])**2+.012+.022*lit); o=o*(1-dry)+dc*dry
                    fz_=ss(.0015,.0065,px); nz=ti.max(s.A2[y,x][2],.2); foam=sat(bl[1]*.9)*sat(s.fbm(X,Y,1.6,4,.55,1)*.6+.25); foam*=mix(mix(.30+.70*sat(s.fbml(X,Y,30.,6,.8,2,px*3.)*1.6-.3),.42,ss(.0009,.0017,px))*mix(.05,1.,ss(.15,.75,ti.sqrt(ti.max(1-nz*nz,0.))/nz)),1.,fz_)*mix(1.,.10,ss(.0020,.0003,px))*(1-.72*s.shoulder(y,x));      # 肩部是一片缓坡，水线贴着它铺得很宽，泡沫收到最少； 贴着皮肤看时没有成片的泡沫；背脊平缓处水只是漫过去，不起沫；画面宽过三四米，沫的细纹小到两三个像素，就化成一层匀的，不然成了网点
                    o=o*(1-foam*.38)+v3(.45,.66,.80)*foam*.38; acc+=o
            s.img[y0,x0]=acc/(s.SS*s.SS)
    # ---------- 一格 ----------
    def tiles(s,d):
        R=np.exp(-1j*s.om*d).astype(np.complex64) if abs(d)>1e-6 else 1.; f1=(s.F1+s.F2)*R; f5=s.F5*R; ir=lambda F:sf.irfft2(F,s=(s.ny,s.nx),workers=NH).astype(np.float32); wv,gx,gy=ir(f1),ir(1j*s.kx*f5),-ir(1j*s.ky*f5)
        cx=lambda F:F  # 焦散：逐束追踪折射月光，按深度取三层
        n=4//s.q; h,w=s.ny//n,s.nx//n; m=np.concatenate([f1[:h//2],f1[-(h//2):]])[:,:w//2+1]/n**2; K=lambda a:np.concatenate([a[:h//2],a[-(h//2):]])[:,:w//2+1]; kx,ky,k=K(s.kx),K(s.ky),K(s.k); L=m*np.exp(-(k*.05)**2); i2=lambda F:sf.irfft2(F,s=(h,w),workers=NH).astype(np.float32); a,b=i2(1j*kx*L),-i2(1j*ky*L); p=TW/w; J,I=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); o=[]
        for depth in (1.2,3.5,9.): c=caust(J-.25*a*depth*1.7/p,I+.25*b*depth*1.7/p,w,h); o.append(sf.rfft2(c,workers=NH))
        Lz=LD[:2]/LD[2]; S=sum(o[2]*np.exp(-.5*(k*(.15+.05*z))**2)*np.exp(1j*(kx*Lz[0]*z-ky*Lz[1]*z)) for z in (1,4,9))/3; B=np.exp(-.5*(k*.022)**2); s.ta.from_numpy(np.stack([wv,gx,gy,0*wv],-1)); s.tc.from_numpy(np.stack([i2(o[0]*B),i2(o[1]*B),i2(o[2]*B),i2(S)],-1)); s.slope=np.hypot(sf.irfft2(1j*kx*m,s=(h,w),workers=NH),sf.irfft2(1j*ky*m,s=(h,w),workers=NH)).astype(np.float32)
    def maps(s,Z): # 以米计的整幅底图：鲸的轮廓、月影、遮蔽
        px=RFW/RW; an=Z>-1e8; Zm=np.where(an,Z,-60.).astype(np.float32); B=lambda a,m_:lens.blur(np.asarray(a,np.float32),m_/px); near=(an&(Z>-.55)).astype(np.uint8); dist=cv2.distanceTransform(1-near,cv2.DIST_L2,5).astype(np.float32)*px if near.any() else np.full(Z.shape,99,np.float32); Zh=B(np.where(an,np.maximum(Zm,-1.2),-1.2),.18); Zf=np.where(an,Z,-9.).astype(np.float32); sh=np.zeros_like(Zf)
        for q in range(1,30): t_=q*.10; z=cv2.warpAffine(Zf,np.float32([[1,0,-LD[0]/LD[2]*t_/px],[0,1,LD[1]/LD[2]*t_/px]]),(RW,RH),flags=cv2.INTER_LINEAR,borderValue=-9.); sh=np.maximum(sh,np.clip((z-(Zf+t_)-.05)/.16,0,1)*(1-.018*q))
        sdw=B(cv2.warpAffine(an.astype(np.float32),np.float32([[1,0,-LD[0]/LD[2]*4./px],[0,1,LD[1]/LD[2]*4./px]]),(RW,RH)),.9); s.m1.from_numpy(np.stack([B(dist,.035),Zh,B(sh,.045),B(np.maximum(Zf,Zm-1.2),.32)],-1)); s.m2.from_numpy(np.stack([B(np.where(an,np.exp(np.clip(Zm,-9,0)/3.),0.),.7),sdw,B((Zm>.01)*1.,.10)],-1)); s.att=np.where(an,np.exp(-np.clip(-Zm,0,9)*.2)*.16,1.).astype(np.float32)
    def glow(s,t,fw,ox,oy,fishes):
        W,H=s.W,s.H; px=fw/W; T0,dt,dx,cx=s.wk; q=(t-T0)/dt; q1=int(q); a=(q-s.born[:,2])*dt; m=(a>0)&(a<8.5); b=s.born[m]; a=a[m]; x,y=advance(b[:,0],b[:,1],b[:,2],s.vel,dx,cx,max(q1,0),dt,q-q1); L=b[:,3]*np.exp(-a/2.1)*np.clip(a/.12,0,1); r=np.random.default_rng(31)
        bx,by,bl,bp=s.bg; bx=(bx-ox+24)%48-24; by=(by-oy+14)%28-14; f=fishes; n_=24; u=r.random((s.nf,n_)); fx,fy,fz,fa,fl=f; g=(fz[:,None]*0+1); tx=(fx[:,None]-np.cos(fa)[:,None]*(fl[:,None]*.4+u*.7)+r.normal(0,.015,(s.nf,n_))).ravel(); ty=(fy[:,None]-np.sin(fa)[:,None]*(fl[:,None]*.4+u*.7)+r.normal(0,.015,(s.nf,n_))).ravel(); tl=(np.exp(-u*3.)*(np.exp(fz*.22)*s.f['gl'])[:,None]*r.pareto(2.,(s.nf,n_))*.22*50/n_*.8).ravel()
        X=np.concatenate([x,bx,tx]).astype(np.float32); Y=np.concatenate([y,by,ty]).astype(np.float32); A=np.concatenate([L,bl*(.75+.25*np.sin(bp+t*1.7)),tl]).astype(np.float32); k=(np.abs(X)<fw/2+2.5)&(np.abs(Y)<fw*H/W/2+2.5); X,Y,A=X[k],Y[k],A[k]
        h,w=s.slope.shape; xw=((X+ox)/TW+.5)%1*w; yw=(.5-(Y+oy)/TH)%1*h; sl=at(s.slope,xw,yw,np.empty_like(X)); at_=at(s.att,(X/RFW+.5)*RW,(.5-Y/(RFW*RH/RW))*RH,np.empty_like(X)); A=A*(.45+1.15*sm((sl-.02)/.13))*at_
        p=1. if px>.0035 else 1.; acc=np.zeros((H,W),np.float32); splat(acc,X/px+W/2,H/2-Y/px,A*(.00859/px)**2,max(.45,.0022/px)); B=lambda a,m_:lens.blur(a,m_/px); g1,g2,g3,g4=B(acc,.018),B(acc,.07),B(acc,.24),B(acc,.80); G=(acc*.10+g1*.50)[...,None]*C(.14,.74,.95)+(g2*.85)[...,None]*C(.030,.56,.80)+(g3*1.35)[...,None]*C(.008,.38,.62)+(g4*1.9)[...,None]*C(.002,.17,.42); G*=.115; G=G/(1+G.max(-1,keepdims=True)*.55); s.gl.from_numpy(np.concatenate([G,(g3*1.6+g4*2.6)[...,None]],-1).astype(np.float32))
    def frame(s,t,w):
        d=t-s.tr; W,H=s.W,s.H; fw=w; px=fw/s.w2; near=1-float(sm((w-2.5)/6.5)); up=.26*near   # 贴近时母鲸整个身子浮高二十几厘米，头侧露在水面以上，浪不会漫过眼睛；退远时她慢慢沉回去，水线始终沿着身体自己的弧度
        am=wm.speed(t)/1.55; br=wm.breath(t); off=(wm.travel(t)-wm.travel(s.tr))*wm.HEAD; ox,oy=float(off[0]),float(off[1])
        q=s.mq; A,B,m,c=hb.pair(s.T_,int(1300*q),int(900*q),t=d,amp=.25+.75*am,drift=float(wm.drift(t,s.tr)),roll=-23.*br,lift=.10*br+up,full=None); M=A+B; P=np.concatenate([x[0] for x in M]).astype(np.float32); s.maps(s.D0.draw(P,RFW).height()); Pf,_,V,fi=s.fish(t); s.D1.draw(np.concatenate([P,Pf.astype(np.float32)]),fw); s.attrs(s.D1.key,s.D1.F,s.D1.P,np.concatenate([x[3] for x in M]).astype(np.float32),V.astype(np.float32),fw)
        s.tiles(d); s.glow(t,fw,ox,oy,fi)
        mid=float(sm((w-4.5)/4.)*(1-sm((w-15)/11.))); s.surface(px,ox,oy,d,.45+.55*am,.20*near,.015+.060*mid); a=s.W1.to_numpy(); s.W2.from_numpy(np.stack([lens.blur(a[...,2].copy(),.018/px),lens.blur(a[...,3].copy(),.020/px)],-1)); nw=float(1-sm((w-.5)/4.)); s.under(px,ox,oy,d,nw); s.above(px,ox,oy,d,float(np.clip(br*1.6,0,1)),nw,.16+.84*float(sm((w-3.5)/6.)),mid); out=s.img.to_numpy(); tilt=float(np.cos(np.radians(23.)*br)); out=s.paste(out,fw,tilt,s.clock(t)); out=s.bar.overlay(out,t+20.,fw,tilt); out=s.mist(out,t,fw,m)
        b=np.minimum(out,5); k=float(sm(np.log(w/.13)/np.log(9.))); return out+(lens.blur(b,W*.006)*.06+lens.blur(b,W*.03)*.05)*k     # 贴近眼睛时的柔光由 gaze.py 给，退远时才换成这一层
    def clock(s,t): f=s.ctx.film; T=s.shot['t0']+t; return f.real(T) if hasattr(f,'real') else T      # 全片时间（秒）
    def paste(s,out,fw,tilt,T): # 眼睛和它四周十几厘米的皮肤，与鲸眼一段是同一只（gaze.py）。边界在皮肤上固定不动、弯弯曲曲，明暗与色温先在大范围里对齐，贴图里的皱纹、疤痕两边本来就是同一条
        W,H=s.W,s.H; px=fw*100/W; R0=14.5; n=R0*1.5/px; s.mask=None
        if n<1.5: return out
        j0,j1=[int(np.clip(v,0,W)) for v in (W/2-n-2,W/2+n+2)]; i0,i1=[int(np.clip(v,0,H)) for v in (H/2-n*tilt-2,H/2+n*tilt+2)]; X,Y=np.meshgrid(((np.arange(j0,j1)+.5-W/2)*px).astype(np.float32),((H/2-np.arange(i0,i1)-.5)*px/tilt).astype(np.float32)); r=np.hypot(X,Y); a=np.arctan2(Y,X); g=np.random.default_rng(3); wob=sum(np.cos(k*a+g.uniform(0,6.28))*g.uniform(.4,1.)/k**.8 for k in (2,3,5,7,11,16))*.085
        M=1-sm((r/R0*(1+wob)+.05*s.T_(X,Y,.18,3)-.52)/.44); m2=1-sm((r/R0-.28)/.70); q,al=s.gz.patch(X,Y,px,T); s.mask=((slice(i0,i1),slice(j0,j1)),1-M*(1-al))
        o=out[i0:i1,j0:j1]
        if R0/px>5: sg=3.0/px; b=lambda x:lens.blur(x.astype(np.float32),sg); w_=(r<R0*1.12).astype(np.float32); ring=((r>R0*.55)&(r<R0*1.02))[...,None]; q=q*(np.clip((o*ring).sum((0,1))/np.maximum((q*ring).sum((0,1)),1e-6),.35,2.5)**(.95*float(sm((fw-.22)/.85)))).astype(np.float32); La=b(q*w_[...,None])/np.maximum(b(w_),.02)[...,None]+1e-4; Lb=b(o)+1e-4; Lt=np.exp(np.log(La)*m2[...,None]+np.log(Lb)*(1-m2[...,None])); q=q*np.clip(Lt/La,.35,2.8); o=o*np.clip(Lt/Lb,.35,2.8)*(1-m2[...,None])+o*m2[...,None]
        out=out.copy(); out[i0:i1,j0:j1]=o*(1-M[...,None])+np.maximum(q,0)*M[...,None]; return out.astype(np.float32)
    def mist(s,out,t,fw,m):
        W,H=s.W,s.H
        d=t-wm.BLOW
        if d<=0 or d>7: return out
        # 换气：气流从头顶两个气孔朝上冲出，先是一束紧密的白；升到两三米高散成薄雾，被海风吹向一侧，拉成丝，两秒多就没了
        if d>3.: return out
        r=np.random.default_rng(5); P0=np.array([[.200,0,float(hb.ZD(.200))]]); p=m(P0)[0]; dr=m(P0+[[-.004,0,.03]])[0]-p; dr/=np.linalg.norm(dr); dr=dr*[.30,.30,1]+[0,0,.8]; dr/=np.linalg.norm(dr); wind=np.array([.95,1.15]); go=wm.speed(t)*wm.HEAD
        nk=26; bk=np.sort(r.beta(1.1,2.0,nk))*.62; ck=r.normal(0,1,(nk,3)); ng=nk*16; kg=np.repeat(np.arange(nk),16); cg=ck[kg]*.70+r.normal(0,.36,(ng,3)); n=ng*110; gi=np.repeat(np.arange(ng),110); c3=cg[gi]+r.normal(0,.11,(n,3))*(1+1.2*r.random(ng)[gi])[:,None]; b=np.maximum(bk[kg[gi]]+r.normal(0,.010,n),0); a=np.maximum(d-b,0.); v0=9.5*(1-.55*b/.62)*(.72+.5*r.random(nk)[kg[gi]])*(1-.16*np.hypot(c3[:,0],c3[:,1])**2).clip(.25)
        up=v0*(1-np.exp(-3.1*a))/3.1; g1=1-np.exp(-1.7*a); wd=(.030+.50*(1-np.exp(-1.15*a)))*(.30+.70*np.clip(up/2.4,0,1))+.075*a; T=s.T_; x_,y_=c3[:,0],c3[:,1]; e=b*2.5+c3[:,2]*.25   # 湍流把雾团层层卷开：先大弯，再细丝
        for f_,A_,i in ((.50,.95,1),(1.25,.62,3),(3.1,.34,5),(7.,.15,7)): x_,y_=x_+A_*g1*T(x_+e,y_*.8,f_,i),y_+A_*g1*T(x_*.8,y_-e,f_,i+1)
        lift=np.clip(up/2.2,0,1.3); dw=(a-(1-np.exp(-2.6*a))/2.6)*(.25+.75*lift)*(1+.35*np.tanh(c3[:,2])); x=p[:2]+dr[:2]*up[:,None]+np.stack([x_,y_],-1)*wd[:,None]+wind*dw[:,None]-go*(a-(1-np.exp(-3*a))/3)[:,None]; hz=p[2]+dr[2]*up-.35*a*a
        rr=.010+.020*(1-np.exp(-1.5*a))+.012*a; life=np.exp(-(a/1.15)**1.7)*(1-sm((a-1.8)/.8)); A=7.4e-6*life*(a>0)*np.exp(r.normal(0,1.0,ng)[gi]+r.normal(0,.6,nk)[kg[gi]]-.6)/rr**2
        q=2 if W>=1500 else 1; h2,w2=H//q,W//q; px=fw/w2; pg=np.maximum(rr/px,.7); A=A*(rr/px/pg)**2; tau=np.zeros((h2,w2),np.float32); puffs(tau,(x[:,0]/px+w2/2).astype(np.float32),(h2/2-x[:,1]/px).astype(np.float32),pg.astype(np.float32),A.astype(np.float32)); tau=tau*.7+lens.blur(tau,.05/px)*.3; Wt=A*rr**2; Wt=Wt/max(Wt.sum(),1e-20); mc=(x*Wt[:,None]).sum(0); sd=float(np.sqrt(((x-mc)**2*Wt[:,None]).sum()))+1e-3
        X,Y=lens.grid(w2,h2,fw); X=(X-mc[0])/sd; Y=(Y-mc[1])/sd; U=X*.64+Y*.77; V_=Y*.64-X*.77; U,V_=U+.05*T(X,Y,.6,2),V_+.05*T(X,Y,.6,4); k_=float(sm(d/.9)); tau*=np.exp(k_*(.42*T(U*.55,V_,.7,1)+.36*T(U*.5,V_,1.5,3)+.20*T(U*.6,V_,3.2,6)+.10*T(U,V_,6.5,2)-.32))   # 雾里的浓淡跟着雾团一起长大、顺风拉长
        hm=float((hz*A).sum()/max(A.sum(),1e-9)); sh=lens.blur(tau,.10/px); M=np.float32([[1,0,-LD[0]/LD[2]*hm*.8/px],[0,1,LD[1]/LD[2]*hm*.8/px]]); sh=cv2.warpAffine(sh,M,(w2,h2)); M=np.float32([[1,0,-LD[0]*.20/px],[0,1,LD[1]*.20/px]]); se=np.exp(-.55*cv2.warpAffine(lens.blur(tau,.06/px),M,(w2,h2)))   # sh：投在鲸背和海面上的淡影；se：雾自己挡住的月光
        o=cv2.resize(np.stack([tau,sh,se],-1),(W,H),interpolation=cv2.INTER_LINEAR); out=out*(1-.45*(1-np.exp(-o[...,1:2]))); f=.94*(1-np.exp(-o[...,:1])); out=out*(1-f)+(C(.80,.92,1.06)*(.24+.88*o[...,2:3]))*f
        # 细水滴：比雾飞得直，落得也快
        nd=2600; bd=r.random(nd)**1.5*.5; a=d-bd; k=(a>0)&(a<1.25); sp=np.abs(r.normal(0,.20,nd))+.02; an=r.uniform(0,6.283,nd); vh=np.stack([np.cos(an),np.sin(an)],-1)*sp[:,None]; vv=6+6*r.random(nd); o=np.zeros((H,W,3),np.float32); px=fw/W
        for e in (0.,.007,.014): a_=np.maximum(a-e,0); g=(1-np.exp(-1.5*a_))/1.5*vv; X=p[:2]+dr[:2]*g[:,None]+vh*g[:,None]+wind*.35*(a_**2)[:,None]-go*(a_-(1-np.exp(-2*a_))/2)[:,None]; c=(.10*np.exp(-a_*2.6)*r_par(nd))[:,None]*C(.92,1.,1.05)*(.012/px)**1.3*max(W/1920,1.)**.7; lens.stars(o,X[k,0]/px+W/2,H/2-X[k,1]/px,np.minimum(c[k],6).astype(np.float32),max(.55*max(W/1920,1.),.004/px))
        return out+o
r_par=lambda n:np.random.default_rng(77).pareto(2.2,n)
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
