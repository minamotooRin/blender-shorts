"""活的银河盘面：读 sims/gal_movie.py 存下的恒星与气体快照，在任意时刻插值，再按 s30_galaxy.py 的配方发光与消光。
恒星、星团、电离氢区都是跟着盘转的粒子：进入旋臂被点亮，离开后慢慢熄灭，所以旋臂在转，物质却在穿过它，不是一张图在整体旋转。
610 百万年那一刻与定稿样张是同一个银河。"""
import numpy as np, cv2, taichi as ti
from numba import njit, prange; from scipy.ndimage import gaussian_filter
from shortkit.noise import Tex, fbm, ridged; from shortkit import lens, lumen
from shortkit.lens import C, blur
W0=.0325; T610=610.
@njit(parallel=True,fastmath=True,cache=True)
def _samp(T,U,V,f,a0,b0):
    """与 shortkit.noise.samp2 相同的三次卷积采样，坐标现算、下标用位运算，快一倍以上"""
    n=T.shape[0]; m=n-1; h,w=U.shape; o=np.empty((h,w),np.float32); H=np.float32(.5)
    for i in prange(h):
        for j in range(w):
            x=(U[i,j]*f+a0)*n; y=(V[i,j]*f+b0)*n; a=np.floor(x); b=np.floor(y); p=np.float32(x-a); q=np.float32(y-b); a=int(a); b=int(b); c0,c1,c2,c3=(a-1)&m,a&m,(a+1)&m,(a+2)&m
            x0=p*(p*(1-H*p)-H); x3=p*p*H*(p-1); x2=p*(H+p*(2-3*H*p)); x1=1-x0-x2-x3; y0=q*(q*(1-H*q)-H); y3=q*q*H*(q-1); y2=q*(H+q*(2-3*H*q)); y1=1-y0-y2-y3
            A=T[(b-1)&m]; B=T[b&m]; C_=T[(b+1)&m]; D=T[(b+2)&m]
            o[i,j]=y0*(x0*A[c0]+x1*A[c1]+x2*A[c2]+x3*A[c3])+y1*(x0*B[c0]+x1*B[c1]+x2*B[c2]+x3*B[c3])+y2*(x0*C_[c0]+x1*C_[c1]+x2*C_[c2]+x3*C_[c3])+y3*(x0*D[c0]+x1*D[c1]+x2*D[c2]+x3*D[c3])
    return o
class Fast(Tex):
    def __call__(s,u,v,freq=1.,i=0): return _samp(s.t[i%len(s.t)],np.asarray(u,np.float64),np.asarray(v,np.float64),freq/s.k,.137*i,.311*i) if u.ndim==2 else super().__call__(u,v,freq,i)
@njit(parallel=True,fastmath=True,cache=True)
def bil(a,v,u,L,cv): # 双线性取样：以画幅 L 为周期外为常数
    n=a.shape[0]; h,w=u.shape; o=np.empty((h,w),np.float32)
    for i in prange(h):
        for j in range(w):
            x=(u[i,j]/L+.5)*n-.5; y=(v[i,j]/L+.5)*n-.5; q=int(np.floor(x)); p=int(np.floor(y))
            if q<0 or p<0 or q>=n-1 or p>=n-1: o[i,j]=cv; continue
            f=x-q; g=y-p; o[i,j]=(a[p,q]*(1-f)+a[p,q+1]*f)*(1-g)+(a[p+1,q]*(1-f)+a[p+1,q+1]*f)*g
    return o
@njit(parallel=True,fastmath=True,cache=True)
def turned(X,Y,ang,r1): # 各半径转不同的角度；ang 为半径表
    h,w=X.shape; U=np.empty((h,w),np.float32); V=np.empty((h,w),np.float32); n=len(ang)
    for i in prange(h):
        for j in range(w):
            x=X[i,j]; y=Y[i,j]; q=np.sqrt(x*x+y*y)/r1*n-.5; k=int(min(max(q,0.),n-2.)); f=min(max(q-k,0.),1.); a=ang[k]*(1-f)+ang[k+1]*f; c=np.cos(a); s=np.sin(a); U[i,j]=c*x+s*y; V[i,j]=-s*x+c*y
    return U,V
@njit(parallel=True,fastmath=True,cache=True)
def splat1(img,x,y,f): # 双线性撒点。画面分成横带，各线程只写自己那一带；同一个像素上各点相加的次序不变，结果与逐个撒完全一样
    H,W=img.shape; nb=min(max(H//24,1),32); n=len(x); J=np.empty(n,np.int32); I=np.empty(n,np.int32)
    for i in prange(n): a=x[i]-.5; b=y[i]-.5; j=int(np.floor(a)); k=int(np.floor(b)); J[i]=j; I[i]=-9 if j<0 or k<0 or j>=W-1 or k>=H-1 else k
    for t in prange(nb):
        t0=t*H//nb; t1=(t+1)*H//nb
        for i in range(n):
            k=I[i]
            if k+1<t0 or k>=t1 or k<0: continue
            j=J[i]; p=x[i]-.5-j; q=y[i]-.5-k; v=f[i]
            if k>=t0: img[k,j]+=v*(1-p)*(1-q); img[k,j+1]+=v*p*(1-q)
            if k+1<t1: img[k+1,j]+=v*(1-p)*q; img[k+1,j+1]+=v*p*q
@njit(parallel=True,fastmath=True,cache=True)
def at(a,x,y): # 粒子处的值，x,y 为像素坐标
    H,W=a.shape; o=np.zeros(len(x),np.float32)
    for i in prange(len(x)):
        p=x[i]-.5; q=y[i]-.5; j=int(np.floor(p)); k=int(np.floor(q))
        if 0<=j<W-1 and 0<=k<H-1: p-=j; q-=k; o[i]=(a[k,j]*(1-p)+a[k,j+1]*p)*(1-q)+(a[k+1,j]*(1-p)+a[k+1,j+1]*p)*q
    return o
@njit(parallel=True,fastmath=True,cache=True)
def _orbit(R,A,om,dt,x,y): # 各粒子绕银心转过 om·dt 以后的位置
    for i in prange(len(R)): a=np.float32(A[i]+om[i]*dt); x[i]=R[i]*np.cos(a); y[i]=R[i]*np.sin(a)
# ---- 盘面上的场，逐像素一遍算完。T 是八张噪声贴图叠在一起；算式与配方见 Disc.raw 的说明 ----
@njit(fastmath=True,inline='always',cache=True)
def _t(T,k,i,u,v,f): # 同 Fast：第 i 种花纹，每千秒差距 f 个特征，三次卷积
    n=T.shape[1]; m=n-1; g=f/k; x=(u*g+.137*i)*n; y=(v*g+.311*i)*n; a=np.floor(x); b=np.floor(y); p=np.float32(x-a); q=np.float32(y-b); a=int(a); b=int(b); H=np.float32(.5); c0,c1,c2,c3=(a-1)&m,a&m,(a+1)&m,(a+2)&m
    x0=p*(p*(1-H*p)-H); x3=p*p*H*(p-1); x2=p*(H+p*(2-3*H*p)); x1=1-x0-x2-x3; y0=q*(q*(1-H*q)-H); y3=q*q*H*(q-1); y2=q*(H+q*(2-3*H*q)); y1=1-y0-y2-y3; z=i%T.shape[0]; d0,d1,d2,d3=(b-1)&m,b&m,(b+1)&m,(b+2)&m
    return y0*(x0*T[z,d0,c0]+x1*T[z,d0,c1]+x2*T[z,d0,c2]+x3*T[z,d0,c3])+y1*(x0*T[z,d1,c0]+x1*T[z,d1,c1]+x2*T[z,d1,c2]+x3*T[z,d1,c3])+y2*(x0*T[z,d2,c0]+x1*T[z,d2,c1]+x2*T[z,d2,c2]+x3*T[z,d2,c3])+y3*(x0*T[z,d3,c0]+x1*T[z,d3,c1]+x2*T[z,d3,c2]+x3*T[z,d3,c3])
@njit(fastmath=True,inline='always',cache=True)
def _clip(x,a,b): return min(max(x,a),b)
# 这一步每个像素要取四十次噪声和模拟数据，是整个银河里最费的，所以用 Taichi 写，有显卡就在显卡上算。取样位置用双精度，与原来 numpy 的写法对得上
F64=ti.f64; A2=ti.types.ndarray(ti.f32,2); A1=ti.types.ndarray(ti.f64,1)
@ti.func
def _tt(T:ti.template(),k,i,u,v,f):
    n=T.shape[1]; m=n-1; g=ti.cast(f,F64)/k; x=(u*g+ti.cast(i,F64)*ti.cast(.137,F64))*n; y=(v*g+ti.cast(i,F64)*ti.cast(.311,F64))*n; a=ti.floor(x); b=ti.floor(y); p=ti.cast(x-a,ti.f32); q=ti.cast(y-b,ti.f32); I=ti.cast(a,ti.i32); J=ti.cast(b,ti.i32); z=i%T.shape[0]
    X=ti.Vector([p*(p*(1-.5*p)-.5),0.,p*(.5+p*(2-1.5*p)),p*p*.5*(p-1)]); X[1]=1-X[0]-X[2]-X[3]; Y=ti.Vector([q*(q*(1-.5*q)-.5),0.,q*(.5+q*(2-1.5*q)),q*q*.5*(q-1)]); Y[1]=1-Y[0]-Y[2]-Y[3]; o=0.
    for d in ti.static(range(4)): o+=Y[d]*(X[0]*T[z,(J+d-1)&m,(I-1)&m]+X[1]*T[z,(J+d-1)&m,I&m]+X[2]*T[z,(J+d-1)&m,(I+1)&m]+X[3]*T[z,(J+d-1)&m,(I+2)&m])
    return o
@ti.func
def _tr(T:ti.template(),k,u,v,f,oc:ti.template(),i0): # 同 shortkit.noise.ridged，g=.6
    s=0.; w=1.; amp=1.; tot=0.; h=ti.cast(f,F64)
    for o in range(oc): r=ti.min(ti.max(1-ti.abs(_tt(T,k,i0+o,u,v,h))*.9,0.),1.); r=r*r; s+=amp*w*r; w=ti.min(r*1.6,1.); tot+=amp; amp*=.6; h*=ti.cast(2.07,F64)
    return s/tot
@ti.func
def _tb(a:ti.template(),v,u,L,cv): # 双线性，画外为常数
    n=a.shape[0]; x=(u/L+.5)*n-.5; y=(v/L+.5)*n-.5; q=ti.cast(ti.floor(x),ti.i32); p=ti.cast(ti.floor(y),ti.i32); o=ti.cast(cv,ti.f32)
    if q>=0 and p>=0 and q<n-1 and p<n-1: f=ti.cast(x-q,ti.f32); g=ti.cast(y-p,ti.f32); o=(a[p,q]*(1-f)+a[p,q+1]*f)*(1-g)+(a[p+1,q]*(1-f)+a[p+1,q+1]*f)*g
    return o
@ti.func
def _tu(x,y,ang:ti.template(),r1): # 各半径转不同的角度
    n=ang.shape[0]; q=ti.sqrt(x*x+y*y)/r1*n-.5; k=ti.cast(ti.min(ti.max(q,0.),n-2.),ti.i32); f=ti.min(ti.max(q-k,0.),1.); a=ang[k]*(1-f)+ang[k+1]*f; c=ti.cos(a); s=ti.sin(a); return ti.Vector([c*x+s*y,-s*x+c*y])
@ti.func
def _tc(x,a,b): return ti.min(ti.max(x,a),b)
@ti.kernel
def _raw(X:A2,Y:A2,T:ti.types.ndarray(ti.f32,3),k:ti.f64,c_:ti.f64,s_:ti.f64,fa:ti.f32,wa_:A1,wb_:A1,r1:ti.f64,L:ti.f64,LS:ti.f64,la:A2,lb:A2,l0a:A2,l0b:A2,aa:A2,ab:A2,sa:A2,sb:A2,fra:A2,frb:A2,prof:A1,O:ti.types.ndarray(ti.f32,3)):
    cv=-6.214608098422191
    for i,j in ti.ndrange(X.shape[0],X.shape[1]):
        x=ti.cast(X[i,j],F64); y=ti.cast(Y[i,j],F64); rd=ti.sqrt(x*x+y*y)+ti.cast(1e-3,F64); r=ti.cast(rd,ti.f32); xn=c_*x+s_*y; yn=-s_*x+c_*y
        wa=.10*_tt(T,k,1,xn,yn,1.1)+.050*_tt(T,k,2,xn,yn,3.0)+.020*_tt(T,k,3,xn,yn,8.); wb=.055*_tt(T,k,4,xn,yn,1.1)+.030*_tt(T,k,5,xn,yn,3.0)+.014*_tt(T,k,6,xn,yn,8.); am=.45+.045*r; tx=-y/rd; ty=x/rd; u=x+(tx*wa+ty*wb)*am; v=y+(ty*wa-tx*wb)*am
        a=_tu(u,v,wa_,r1); b=_tu(u,v,wb_,r1); fb=1-fa; g=ti.exp(_tb(la,a[1],a[0],L,cv)*fb+_tb(lb,b[1],b[0],L,cv)*fa); g0=ti.exp(_tb(l0a,a[1],a[0],L,cv)*fb+_tb(l0b,b[1],b[0],L,cv)*fa); con=g/ti.max(g0,3e-3)
        out=1/(1+ti.exp(r-14.6-1.3*_tt(T,k,2,xn,yn,.10))); fine=_tr(T,k,xn+wa*2,yn+wb*2,2.0,5,2); fine2=_tr(T,k,xn+wa*3,yn+wb*3,5.5,4,5)
        p=_tu(x,y,wa_,r1); q=_tu(x,y,wb_,r1); st=_tb(sa,p[1],p[0],LS,0.)*fb+_tb(sb,q[1],q[0],LS,0.)*fa; far=_tb(fra,p[1],p[0],LS,0.)*fb+_tb(frb,q[1],q[0],LS,0.)*fa
        mx=1/(1+ti.exp(-(r-6.5)/1.5)); st=st*(1-mx)+far*mx; e=r*4-.5; n=ti.cast(_tc(e,0.,78.),ti.i32); f=_tc(e-n,0.,1.); pr=ti.cast(prof[n],ti.f32)*(1-f)+ti.cast(prof[n+1],ti.f32)*f; ac=_tc(far/ti.max(pr,1e-3),.2,3.)
        warm=.125*ti.pow(ti.max(st,1e-20),.82)*ti.pow(_tc(ac,.3,2.2),1.3*mx)+2.2*ti.exp(-ti.pow(r/.33,.75))+.55*ti.exp(-r/.9)+.010*ti.exp(-r/7.)
        of=1-.013*_tc(6/r,.4,1.2); a1=a*of; b1=b*of; gs=ti.exp(_tb(la,a1[1],a1[0],L,cv)*fb+_tb(lb,b1[1],b1[0],L,cv)*fa); cs=gs/ti.max(ti.exp(_tb(l0a,a1[1],a1[0],L,cv)*fb+_tb(l0b,b1[1],b1[0],L,cv)*fa),3e-3)
        sf=ti.pow(_tc(cs-1.05,0.,3.5),1.25)*ti.min(gs*2.6,1.6)*out/(1+ti.exp(-(r-1.5)/.4)); clump=ti.exp(.85*_tt(T,k,3,xn,yn,.75)+.70*_tt(T,k,4,xn,yn,2.3)+.45*_tt(T,k,5,xn,yn,6.5)-.95); blue=.185*sf*clump*(.15+1.25*fine)
        pt=ti.exp(1.05*_tt(T,k,6,xn,yn,.30)+.80*_tt(T,k,1,xn,yn,.85)+.55*_tt(T,k,3,xn,yn,2.4)-1.0); cav=_tc(_tb(aa,a[1],a[0],L,0.)*fb+_tb(ab,b[1],b[0],L,0.)*fa,0.,1.)
        R=ti.Vector([r,ti.cast(xn,ti.f32),ti.cast(yn,ti.f32),g,g0,con,out,fine,fine2,warm,far,ac,sf,clump,blue,blue*pt,cav])
        for z in ti.static(range(17)): O[z,i,j]=R[z]
def put(a): # 不常变的数据放进显存，免得每帧传一遍
    b=ti.ndarray(ti.f32,a.shape); b.from_numpy(np.ascontiguousarray(a,np.float32)); return b
RAW=('r','Xn','Yn','g','g0','con','out','fine','fine2','warm','far','ac','sf','clump','blue','bs','cav')
@njit(parallel=True,fastmath=True,cache=True)
def _bend(X,Y,xn,yn,T,k,P,N,M): # 弥散蓝光三级柔化图的取样位置：后两级沿噪声弯一弯
    for i in prange(X.shape[0]):
        for j in range(X.shape[1]):
            n1=_t(T,k,2,xn[i,j],yn[i,j],.8)+.6*_t(T,k,5,xn[i,j],yn[i,j],2.2); n2=_t(T,k,4,xn[i,j],yn[i,j],.8)+.6*_t(T,k,7,xn[i,j],yn[i,j],2.2)
            for q in range(3): m=(0.,.45,.9)[q]; M[q,0,i,j]=(X[i,j]+m*n2)*P+N/2-.5; M[q,1,i,j]=N/2-.5-(Y[i,j]-m*n1)*P
@njit(parallel=True,fastmath=True,cache=True)
def _dust(O,a0,a1,a2,lagd,blue,tau): # 弥散蓝光、尘埃光深
    r,g,g0,con,out,fine,fine2,far,ac,bl,cav=O[0],O[3],O[4],O[5],O[6],O[7],O[8],O[10],O[11],O[14],O[16]
    for i in prange(r.shape[0]):
        for j in range(r.shape[1]):
            f=fine[i,j]; f2=fine2[i,j]; lag=max(a0[i,j]*.60+a1[i,j]*.75*(.40+.95*f)+a2[i,j]*.62*(.45+.45*f+.45*f2),0.); lagd[i,j]=lag*out[i,j]
            blue[i,j]=bl[i,j]*.8+lag*.62+.030*_clip(far[i,j],0.,9.)**.55*ac[i,j]**1.5*(.4+.9*_clip(con[i,j]-.4,0.,1.8))*np.exp(-r[i,j]/11.)*out[i,j]
            t=(2.3*_clip(con[i,j]-.60,0.,3.2)*min(g[i,j]*3.2,1.8)*(.16+1.15*max(f,0.)**1.3+.45*max(f2,0.)**1.6)*1.25+.28*g0[i,j])*_clip(out[i,j]+.05,0.,1.); tau[i,j]=(t+.35*np.exp(-r[i,j])*f)*(1-.8*cav[i,j])
@njit(parallel=True,fastmath=True,cache=True)
def _shine(T,k,r,xn,yn,tau,warm,blue,lagd,sf,clump,fine,O,yd,ob,l3,wide,o):
    """各种光穿过尘埃。颗粒现出几分，算式同 Disc.speck"""
    z=min(max(np.log(wide/1.6)/np.log(26.),0.),1.); z=(z*z*(3-2*z))**2
    F=.13; W1=(1.16,.80,.44); W2=(.92,.86,.86); B=(.42,.70,1.32); Q=(.72,.90,1.25); H=(1.25,.24,.46); e1=(.70,1.12,1.75); e2=(.62,1.05,1.6); e3=(.5,.7,.9); e4=(.35,.5,.6)
    for i in prange(r.shape[0]):
        for j in range(r.shape[1]):
            w=warm[i,j]; d=lagd[i,j]; w2=w*1.02+(min(O[i,j],w*(1+8*z)+.02*z)-w)*.30*z; b=blue[i,j]+d*.68+(min(yd[i,j],d*(1+8*z)*(1-z)+12*z)-d)*.68*z; t=tau[i,j]; ha=l3[i,j,0]*_clip(np.exp(1.0*_t(T,k,6,xn[i,j],yn[i,j],5.)+.6*_t(T,k,3,xn[i,j],yn[i,j],11.)-.35),0.,3.5)+.035*sf[i,j]*clump[i,j]*fine[i,j]*np.exp(-r[i,j]/12); g=np.exp(-r[i,j]/5.5)
            for c in range(3): o[i,j,c]=(w2*(W1[c]*g+W2[c]*(1-g))*(F+(1-F)*np.exp(-e1[c]*t))+b*B[c]*(F+(1-F)*np.exp(-e2[c]*t))+ob[i,j]*Q[c]*(F+(1-F)*np.exp(-e3[c]*t))+ha*H[c]*(F+(1-F)*np.exp(-e4[c]*t)))*1.35
def sig(x): return 1/(1+np.exp(-x))
class Disc:
    rot=0.      # 整张盘再绕银心转多少（弧度），见 spin.py。画面网格不动，场和粒子跟着转
    def turn(s,X,Y,a): c,q=np.float32(np.cos(a)),np.float32(np.sin(a)); return c*X-q*Y,q*X+c*Y
    def __init__(s,path):
        z=np.load(path); k=np.abs(z['t']-605)>1; s.t=z['t'][k].astype(float); s.L=float(z['L']); s.LS=float(z['LS']); s.D=np.log(np.maximum(z['d'][k].astype(np.float32),2e-3)); s.A=z['age'][k]; s.S=z['star'][k];   # 605 那张快照的核心正好有一次爆发，留下一个生硬的圆环，跳过它，由前后两张插值
        s.w=z['w']; s.r1=18.; s.T=Fast(1024,8,8); s.T3=np.stack(s.T.t); lumen.init(); s.T4=put(s.T3); s.c={}; s.wh=s.on=s.near=None; s.spin={}
        rr=(np.arange(180)+.5)/10; s.rr=rr; vc=np.interp(rr,[0,.5,1,2,4,8,14,18],[60,188,188,196,233,252,236,228]); s.om=-vc/rr/977.8   # 物质转动（顺时针）
        r=np.random.default_rng(5); u=lambda n,h:r.gamma(2.,h,n).astype(np.float32); th=lambda n:r.uniform(0,2*np.pi,n).astype(np.float32)
        s.old=[u(2600000,3.4),th(2600000),np.minimum(r.pareto(2.6,2600000)+.5,7).astype(np.float32)]; k=s.old[0]<17.5; s.old=[a[k] for a in s.old]; q=np.sqrt(r.random(900000))*2.2; s.blg=[(r.gamma(1.4,.42,900000)).astype(np.float32),th(900000),np.minimum(r.pareto(2.6,900000)+.5,7).astype(np.float32)]
        n=1900000; s.yd=[(np.sqrt(r.random(n))*16.6).astype(np.float32),th(n),np.minimum(r.pareto(1.9,n)+.35,14).astype(np.float32)]
        n=520000; s.yo=[(np.sqrt(r.random(n))*16.6).astype(np.float32),th(n),np.minimum(r.pareto(1.25,n)+.15,60).astype(np.float32),r.random(n).astype(np.float32)]
        n=90000; s.h2=[(np.sqrt(r.random(n))*16.6).astype(np.float32),th(n),np.minimum(r.pareto(1.15,n)+.22,26).astype(np.float32),r.random(n).astype(np.float32)]
        n=34000; R=np.where(r.random(n)<.45,r.gamma(2.,12,n),np.sqrt(r.random(n))*62); s.halo=[R*np.cos(a:=th(n)),R*np.sin(a),np.minimum(r.pareto(1.35,n)+.12,90),np.clip(.5+r.normal(0,.6,n),0,1)]; q=np.clip(np.hypot(*s.halo[:2])/60.,0,1); s.hfade=((1-q*q)**2/(1+(q/.42)**2)).astype(np.float32)
    def snap(s,i): # 每张快照的几种平滑版本
        if i not in s.c:
            if len(s.c)>5: s.c.pop(next(iter(s.c)))
            l=s.D[i]; n=l.shape[0]; ns=s.S.shape[1]; g=1/(s.LS/ns)**2/1e3; st=s.S[i].astype(np.float32)*g; s.c[i]=dict(l=l,l0=gaussian_filter(l,1.3*n/s.L),age=s.A[i].astype(np.float32),st=gaussian_filter(st,.10*ns/s.LS),far=gaussian_filter(st,.42*ns/s.LS)); f=s.c[i]['far']; x=((np.arange(ns)+.5)/ns-.5)*s.LS; R=np.hypot(*np.meshgrid(x,x)); b=(R*4).astype(int).ravel(); pr=np.bincount(b,f.ravel())/np.maximum(np.bincount(b),1); s.c[i]['prof']=pr[:80].astype(np.float32); s.c[i]['put']={k:put(s.c[i][k]) for k in ('l','l0','age','st','far')}
        return s.c[i]
    def raw(s,tm,X,Y):
        """tm：百万年；X,Y：盘面坐标（kpc，银心为原点）。只由所在处决定的场：与画面取多大、多密无关"""
        i=int(np.clip(np.searchsorted(s.t,tm)-1,0,len(s.t)-2)); dt=s.t[i+1]-s.t[i]; f=float((tm-s.t[i])/dt); fa=float(np.clip(f,0,1)); a,b=s.snap(i),s.snap(i+1); ph=(tm-T610)*-W0; O=np.empty((len(RAW),*X.shape),np.float32)
        # 依次是：花纹参考系里的坐标（湍流的细节固定在那里）、把盘面揉皱的位移、气体与它的平滑版、旋臂外沿、两层细丝、恒星、诞生率（取在激波稍靠里处）、星团的疏密、空腔
        g=lambda x,k:x['put'][k]; _raw(np.ascontiguousarray(X,np.float32),np.ascontiguousarray(Y,np.float32),s.T4,float(s.T.k),float(np.cos(ph)),float(np.sin(ph)),fa,np.asarray(s.w*f*dt,np.float64),np.asarray(-s.w*(1-f)*dt,np.float64),s.r1,s.L,s.LS,*(g(x,k) for k in ('l','l0','age','st','far') for x in (a,b)),(a['prof']*(1-fa)+b['prof']*fa).astype(np.float64),O); return dict(zip(RAW,O),all=O)
    def whole(s,tm):
        """整个盘面固定网格上的一份：弥散蓝光的三级柔化，与被点亮的星团、电离氢区。
        都不在画面自己的网格上算，否则画面一拉远，边缘外的光团、压着门槛的星团会在一帧之内忽明忽灭"""
        k=round(float(tm),5)
        if s.wh and s.wh[0]==k: return s.wh[1]
        n,L=1700,36.; p=n/L; X,Y=lens.grid(n,n,L,0.,0.); q=s.raw(tm,X,Y); s.wh=(k,dict(n=n,p=p,m=[blur(q['bs'],a*p) for a in (.10,.35,1.0)],lit=s._lit(tm,X,Y,p,q))); return s.wh[1]
    def base(s,tm,X,Y,px,K):
        """画面上的场；px：每 kpc 多少像素。尘埃光深、老年星光、蓝光、诞生率……"""
        X,Y=s.turn(X,Y,-s.rot) if s.rot else (X,Y); q=s.raw(tm,X,Y); r,Xn,Yn=q['r'],q['Xn'],q['Yn']; B=lambda q,m:blur(q,max(m,.3)); G=s.whole(tm); M=np.empty((3,2,*X.shape),np.float32); _bend(X,Y,Xn,Yn,s.T3,s.T.k,G['p'],G['n'],M); lagd,blue,tau=(np.empty_like(r) for _ in range(3))
        _dust(q['all'],*(cv2.remap(G['m'][i],*M[i],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT) for i in range(3)),lagd,blue,tau); tau=(B(tau,1.0*K)*.6+B(tau,3.2*K)*.4)*np.float32(.88)
        return dict(r=r,Xn=Xn,Yn=Yn,tau=tau,blue=blue,lagd=lagd,**{k:q[k] for k in ('warm','sf','clump','fine','cav')})
    def go(s,P,tm): # 粒子在 tm 时刻的盘面坐标（kpc）
        k=id(P[0]); om=s.spin.get(k)
        if om is None: om=s.spin[k]=np.interp(P[0],s.rr,s.om).astype(np.float32)
        x,y=np.empty_like(P[0]),np.empty_like(P[0]); _orbit(P[0],P[1],om,tm-T610,x,y); return x,y
    def lit(s,tm): return s.whole(tm)['lit']
    @staticmethod
    def shine(p,n,P): return np.clip((p*n/np.maximum(P[3],1e-4)-1)*1.5,0,1)
    def _lit(s,tm,X,Y,px,q):
        """画面里被点亮的星团与电离氢区：所在处的诞生率超过自己的门槛就点亮。返回两组 (x,y,光度,亮起程度)，坐标为 kpc。
        盘转起来以后，亮起程度取前后各一百二十万年的平均：星团穿过细碎的气体丝，照单帧算会忽明忽灭，照平均算是慢慢亮、慢慢暗，总光量不变。
        钟刚走起来的两百万年里，由停着时的亮度渐渐让给平均值：不能让给当下那一帧的，否则最亮的几颗压着门槛，会在两帧之内骤然变亮"""
        x0,y0=X[0,0]-.5/px,Y[0,0]+.5/px; o=[]; u=float(np.clip((tm-600)/2.,0,1)); u=u*u*(3-2*u); h=1.2*(np.arange(9)-4)/5; W=np.cos(np.pi/2*h/1.2)**2; W/=W.sum()
        rate=((lambda sf,cav,clump,r:sf**1.25*clump+1e-7,s.nyo),(lambda sf,cav,clump,r:sf**1.7*(.35+cav+.6*clump)*np.exp(-r/14),s.nh2)); lum=lambda k,p,n,P:s.shine(p,n,P)*(np.maximum(p*n,1) if k==0 else 1.); L=[]
        now=lambda q,t:[lum(k,at(f(q['sf'],q['cav'],q['clump'],q['r']).astype(np.float32),(a[0]-x0)*px,(y0-a[1])*px),n,P) for k,(P,(f,n)) in enumerate(zip((s.yo,s.h2),rate)) for a in (s.go(P,t),)]
        if 0<u<1 and s.on is None: s.on=now(s.raw(600.,X,Y),600.)
        for P,v in zip((s.yo,s.h2),now(q,tm) if u<=0 else s.on if u<1 else (0.,0.)): x,y=s.go(P,tm); L.append([x,y,(1-u)*v+np.zeros(len(x),np.float32)])
        for d,w in zip(h,W) if u>0 else ():
            Z=[np.concatenate(z)[None] for z in zip(s.go(s.yo,tm+d),s.go(s.h2,tm+d))]; R=s.raw(tm+d,*Z); r,sf,clump,cav=(R[k] for k in ('r','sf','clump','cav')); m=len(s.yo[0])
            for k,(P,(f,n),c) in enumerate(zip((s.yo,s.h2),rate,(slice(0,m),slice(m,None)))): L[k][2]=L[k][2]+u*w*lum(k,f(sf[0,c],cav[0,c],clump[0,c],r[0,c]),n,P)
        for P,(x,y,on) in zip((s.yo,s.h2),L): m=on>0; o.append((x[m],y[m],P[2][m],on[m].astype(np.float32),P[3][m]))
        return o
    def speck(s,O,yd,q,kpc):
        """颗粒比底光多出（或少掉）的那一点：老年、年轻。颗粒的数目是定的，画面越窄它们在画面里越密；那时本来就分不出单颗，所以只现一点纹理，拉远后才慢慢现足，不会忽然冒出一大片星点"""
        c=float(np.clip(np.log(kpc/1.6)/np.log(26.),0,1)); c=(c*c*(3-2*c))**2; return (np.minimum(O,q['warm']*(1+8*c)+.02*c)-q['warm'])*.30*c,(np.minimum(yd,q['lagd']*(1+8*c)*(1-c)+12*c)-q['lagd'])*.68*c
    def grains(s,tm,X,Y,px,K,q):
        """老年与年轻恒星的颗粒：随物质转动，亮度取自所在处的光"""
        h,w=X.shape; r,warm=q['r'],q['warm']; x0,y0=X[0,0]-.5/px,Y[0,0]+.5/px; A=1/px**2; go=lambda P:(lambda a:((a[0]-x0)*px,(y0-a[1])*px))(s.turn(*s.go(P,tm),s.rot)); B=lambda q,m:blur(q.astype(np.float32),max(m,.3))
        x,y=go(s.old); wt=at((warm*np.exp(r/3.4)*3.4**2*2*np.pi/len(s.old[0])).astype(np.float32),x,y); O=np.zeros((h,w),np.float32); splat1(O,x,y,(s.old[2]*wt/1.05/A).astype(np.float32)); x,y=go(s.blg); wt=at((np.where(r<3.2,warm,0)*.55).astype(np.float32),x,y); O2=np.zeros((h,w),np.float32); dn=.42**1.4*.8873; rb=s.blg[0]; pb=rb**.4*np.exp(-rb/.42)/dn/(2*np.pi*np.maximum(rb,1e-3)); splat1(O2,x,y,(s.blg[2]*wt/np.maximum(pb,2e-2)/len(rb)/1.05/A).astype(np.float32)); O=O*np.clip(1.15-.6*np.exp(-r/1.2),0,1)+O2*.5
        ar=np.pi*16.6**2; x,y=go(s.yd); wt=at(q['lagd'],x,y); yd=np.zeros((h,w),np.float32); splat1(yd,x,y,(s.yd[2]*wt*ar/len(wt)/1.42/A).astype(np.float32)); return B(O,.55*K),B(yd,.50*K)
    def render(s,tm,X,Y,px,K,wide=1e3,near=1.,n=2):
        """返回 线性光、尘埃光深、暖光（用来遮背景）。wide：画面宽（千秒差距），决定颗粒现出几分；near：太阳附近那些发光区画几分。
        n：尘埃和气体每个像素横竖各取几个点求平均。盘面上的细丝比像素还细，只取正中一个点的话，画面一缩它们就一格亮一格暗"""
        h,w=X.shape; x0,y0=X[0,0]-.5/px,Y[0,0]+.5/px; f=np.float32; o=[((a+.5)/n-.5)/px for a in range(n)]; Q=[s.base(tm,X+f(a),Y+f(b),px,K) for b in o for a in o]; q=Q[0] if n==1 else {k:sum(z[k] for z in Q)/f(n*n) for k in ('r','warm','lagd')}; B=lambda q,m:blur(q.astype(f),max(m,.3))
        O,yd=s.grains(tm,X,Y,px,K,q); L1,L2=[(*s.turn(*l[:2],s.rot),*l[2:]) for l in s.lit(tm)]; g=lambda f:f.astype(np.float32)*K*K*(px/42.67/K)**1.2
        yo=np.zeros((h,w),f); splat1(yo,(L1[0]-x0)*px,(y0-L1[1])*px,g(L1[2]*L1[3])); lens3=np.zeros((h,w,3),f); lu=L2[2]; sg=np.maximum(.021*lu**.40*px,.55*K); lens._stars(lens3,(L2[0]-x0)*px,(y0-L2[1])*px,np.repeat((.16*lu**.42*L2[3]*2*np.pi*sg**2)[:,None],3,1).astype(f),sg.astype(f)); open_=1.
        if near>0: # 太阳附近的发光区和星团：旋臂一段里的那些，到这里接着缩小，随物质一起转，尘埃照样让开
            if s.near is None: from neb_disc import local,CLEAR; s.near=(*local(),CLEAR)
            N,C1,cl=s.near; go=lambda P:(lambda a:s.turn(np.cos(a)*P[:,0]-np.sin(a)*P[:,1],np.sin(a)*P[:,0]+np.cos(a)*P[:,1],s.rot))(np.interp(np.hypot(P[:,0],P[:,1]),s.rr,s.om)*(tm-600)); u,v=go(C1); splat1(yo,(u-x0)*px,(y0-v)*px,g(C1[:,2]*near)); u,v=go(N); r_=N[:,2]*px/1.35; sg=np.maximum(r_,.55*K).astype(f); a=2*np.pi*r_**2*near; put=lambda im,a:lens._stars(im,((u-x0)*px).astype(f),((y0-v)*px).astype(f),np.repeat(a[:,None],3,1).astype(f),sg); put(lens3,N[:,3]*N[:,4]*a); c=np.zeros((h,w,3),f); put(c,a); open_=1-cl*np.minimum(c[...,0],1.)
        ob=(B(yo,.55*K)*.26+B(yo,1.5*K)*.22+B(yo,5*K)*.35).astype(f); O=O.astype(f); R=0; T=0
        for z in Q: t=(z['tau']*open_).astype(f); rgb=np.empty((h,w,3),f); _shine(s.T3,s.T.k,z['r'],z['Xn'],z['Yn'],t,z['warm'],z['blue'],z['lagd'],z['sf'],z['clump'],z['fine'],O,yd,ob,lens3,float(wide),rgb); R=R+rgb/f(n*n); T=T+t/f(n*n)
        return R,T,q['warm']
    nyo=.055; nh2=.030   # 点亮的比例，对应定稿样张里的星团与电离氢区个数
    def halos(s,o,X,Y,px,K,veil,g=1.):
        """银晕里的恒星。越往外越稀越暗，到 60 千秒差距自然没了，没有边"""
        x0,y0=X[0,0]-.5/px,Y[0,0]+.5/px; x=(s.halo[0]-x0)*px; y=(y0-s.halo[1])*px; f=s.halo[2]*s.hfade*(px/42.67/K)*g*at(veil.astype(np.float32),x.astype(np.float32),y.astype(np.float32)); t=s.halo[3][:,None]; c=(C(1.15,.80,.52)*(1-t)+C(.70,.88,1.25)*t)*f[:,None]*K*K; lens.stars(o,x,y,c*.10,.55*K); lens.stars(o,x,y,c*.055,1.35*K); lens.stars(o,x,y,c*.05,4*K); return o
