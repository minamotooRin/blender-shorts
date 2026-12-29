"""活的银河盘面：读 sims/gal_movie.py 存下的恒星与气体快照，在任意时刻插值，再按 s30_galaxy.py 的配方发光与消光。
恒星、星团、电离氢区都是跟着盘转的粒子：进入旋臂被点亮，离开后慢慢熄灭，所以旋臂在转，物质却在穿过它，不是一张图在整体旋转。
610 百万年那一刻与定稿样张是同一个银河。"""
import numpy as np, cv2
from numba import njit, prange; from scipy.ndimage import gaussian_filter
from shortkit.noise import Tex, fbm, ridged; from shortkit import lens
from shortkit.lens import C, blur
W0=.0325; T610=610.
@njit(parallel=True,fastmath=True)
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
@njit(parallel=True,fastmath=True)
def bil(a,v,u,L,cv): # 双线性取样：以画幅 L 为周期外为常数
    n=a.shape[0]; h,w=u.shape; o=np.empty((h,w),np.float32)
    for i in prange(h):
        for j in range(w):
            x=(u[i,j]/L+.5)*n-.5; y=(v[i,j]/L+.5)*n-.5; q=int(np.floor(x)); p=int(np.floor(y))
            if q<0 or p<0 or q>=n-1 or p>=n-1: o[i,j]=cv; continue
            f=x-q; g=y-p; o[i,j]=(a[p,q]*(1-f)+a[p,q+1]*f)*(1-g)+(a[p+1,q]*(1-f)+a[p+1,q+1]*f)*g
    return o
@njit(parallel=True,fastmath=True)
def turned(X,Y,ang,r1): # 各半径转不同的角度；ang 为半径表
    h,w=X.shape; U=np.empty((h,w),np.float32); V=np.empty((h,w),np.float32); n=len(ang)
    for i in prange(h):
        for j in range(w):
            x=X[i,j]; y=Y[i,j]; q=np.sqrt(x*x+y*y)/r1*n-.5; k=int(min(max(q,0.),n-2.)); f=min(max(q-k,0.),1.); a=ang[k]*(1-f)+ang[k+1]*f; c=np.cos(a); s=np.sin(a); U[i,j]=c*x+s*y; V[i,j]=-s*x+c*y
    return U,V
@njit(fastmath=True)
def splat1(img,x,y,f): # 双线性撒点
    H,W=img.shape
    for i in range(len(x)):
        a=x[i]-.5; b=y[i]-.5; j=int(np.floor(a)); k=int(np.floor(b))
        if j<0 or k<0 or j>=W-1 or k>=H-1: continue
        p=a-j; q=b-k; v=f[i]; img[k,j]+=v*(1-p)*(1-q); img[k,j+1]+=v*p*(1-q); img[k+1,j]+=v*(1-p)*q; img[k+1,j+1]+=v*p*q
@njit(fastmath=True)
def at(a,x,y): # 粒子处的值，x,y 为像素坐标
    H,W=a.shape; o=np.zeros(len(x),np.float32)
    for i in range(len(x)):
        p=x[i]-.5; q=y[i]-.5; j=int(np.floor(p)); k=int(np.floor(q))
        if 0<=j<W-1 and 0<=k<H-1: p-=j; q-=k; o[i]=(a[k,j]*(1-p)+a[k,j+1]*p)*(1-q)+(a[k+1,j]*(1-p)+a[k+1,j+1]*p)*q
    return o
def sig(x): return 1/(1+np.exp(-x))
class Disc:
    rot=0.      # 整张盘再绕银心转多少（弧度），见 spin.py。画面网格不动，场和粒子跟着转
    def turn(s,X,Y,a): c,q=np.float32(np.cos(a)),np.float32(np.sin(a)); return c*X-q*Y,q*X+c*Y
    def __init__(s,path):
        z=np.load(path); k=np.abs(z['t']-605)>1; s.t=z['t'][k].astype(float); s.L=float(z['L']); s.LS=float(z['LS']); s.D=np.log(np.maximum(z['d'][k].astype(np.float32),2e-3)); s.A=z['age'][k]; s.S=z['star'][k];   # 605 那张快照的核心正好有一次爆发，留下一个生硬的圆环，跳过它，由前后两张插值
        s.w=z['w']; s.r1=18.; s.T=Fast(1024,8,8); s.c={}; s.wh=None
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
            l=s.D[i]; n=l.shape[0]; ns=s.S.shape[1]; g=1/(s.LS/ns)**2/1e3; st=s.S[i].astype(np.float32)*g; s.c[i]=dict(l=l,l0=gaussian_filter(l,1.3*n/s.L),age=s.A[i].astype(np.float32),st=gaussian_filter(st,.10*ns/s.LS),far=gaussian_filter(st,.42*ns/s.LS)); f=s.c[i]['far']; x=((np.arange(ns)+.5)/ns-.5)*s.LS; R=np.hypot(*np.meshgrid(x,x)); b=(R*4).astype(int).ravel(); pr=np.bincount(b,f.ravel())/np.maximum(np.bincount(b),1); s.c[i]['prof']=pr[:80].astype(np.float32)
        return s.c[i]
    def flow(s,tm,X,Y):
        """tm 时刻气体流到了哪里：花纹参考系的坐标、湍流的位移、前后两张快照之间的插值"""
        h,w=X.shape; T=s.T; r=np.hypot(X,Y)+1e-3; i=int(np.clip(np.searchsorted(s.t,tm)-1,0,len(s.t)-2)); dt=s.t[i+1]-s.t[i]; f=float((tm-s.t[i])/dt); fa=float(np.clip(f,0,1)); a,b=s.snap(i),s.snap(i+1); ph=(tm-T610)*-W0; c_,s_=np.cos(ph),np.sin(ph)
        Xn=(c_*X+s_*Y).astype(np.float32); Yn=(-s_*X+c_*Y).astype(np.float32)   # 花纹参考系：湍流的细节固定在这里
        tx,ty=-Y/r,X/r; wa=.10*T(Xn,Yn,1.1,1)+.050*T(Xn,Yn,3.0,2)+.020*T(Xn,Yn,8.,3); wb=.055*T(Xn,Yn,1.1,4)+.030*T(Xn,Yn,3.0,5)+.014*T(Xn,Yn,8.,6); am=.45+.045*r; U,V=(X+(tx*wa+X/r*wb)*am).astype(np.float32),(Y+(ty*wa+Y/r*wb)*am).astype(np.float32)
        wa_=s.w*f*dt; wb_=-s.w*(1-f)*dt; Ua,Va=turned(U,V,wa_,s.r1); Ub,Vb=turned(U,V,wb_,s.r1); S=lambda k,L,cv=np.log(2e-3),o=1.:bil(a[k],Va*o,Ua*o,L,cv)*(1-fa)+bil(b[k],Vb*o,Ub*o,L,cv)*fa
        return r,Xn,Yn,wa,wb,U,V,a,b,wa_,wb_,fa,S
    def birth(s,tm,r,Xn,Yn,S,U,V):
        """恒星的诞生率、团块的疏密、被星光吹开的空洞"""
        T=s.T; out_=1/(1+np.exp((r-14.6-1.3*T(Xn,Yn,.10,2))/1.0)); off=(1-.013*np.clip(6/r,.4,1.2)).astype(np.float32); gs=np.exp(S('l',s.L,np.log(2e-3),off)); cs=gs/np.maximum(np.exp(S('l0',s.L,np.log(2e-3),off)),3e-3)
        sf=np.clip(cs-1.05,0,3.5)**1.25*np.minimum(gs*2.6,1.6)*out_*sig((r-1.5)/.4); clump=np.exp(.85*T(Xn,Yn,.75,3)+.70*T(Xn,Yn,2.3,4)+.45*T(Xn,Yn,6.5,5)-.95); return out_,sf,clump,np.clip(S('age',s.L,0.),0,1)
    def raw(s,tm,X,Y):
        """tm：百万年；X,Y：盘面坐标（kpc，银心为原点）。只由所在处决定的场：与画面取多大、多密无关"""
        T=s.T; r,Xn,Yn,wa,wb,U,V,a,b,wa_,wb_,fa,S=s.flow(tm,X,Y); out_,sf,clump,cav=s.birth(tm,r,Xn,Yn,S,U,V)
        g=np.exp(S('l',s.L)); g0=np.exp(S('l0',s.L)); con=g/np.maximum(g0,3e-3); fine=ridged(T,Xn+wa*2,Yn+wb*2,2.0,5,.6,i0=2); fine2=ridged(T,Xn+wa*3,Yn+wb*3,5.5,4,.6,i0=5)
        Pa,Qa=turned(X,Y,wa_,s.r1); Pb,Qb=turned(X,Y,wb_,s.r1); S1=lambda k:bil(a[k],Qa,Pa,s.LS,0.)*(1-fa)+bil(b[k],Qb,Pb,s.LS,0.)*fa
        st=S1('st'); far=S1('far'); mix=sig((r-6.5)/1.5); st=st*(1-mix)+far*mix; prof=np.interp(r,(np.arange(80)+.5)/4,a['prof']*(1-fa)+b['prof']*fa); ac=np.clip(far/np.maximum(prof,1e-3),.2,3)
        warm=.125*st**.82*np.clip(ac,.3,2.2)**(1.3*mix)+2.2*np.exp(-(r/.33)**.75)+.55*np.exp(-r/.9)+.010*np.exp(-r/7.)
        blue=.185*sf*clump*(.15+1.25*fine)
        pt=np.exp(1.05*T(Xn,Yn,.30,6)+.80*T(Xn,Yn,.85,1)+.55*T(Xn,Yn,2.4,3)-1.0); bs=(blue*pt).astype(np.float32)
        return dict(r=r,Xn=Xn,Yn=Yn,g=g,g0=g0,con=con,out=out_,fine=fine,fine2=fine2,warm=warm,far=far,ac=ac,sf=sf,clump=clump,blue=blue,bs=bs,cav=cav)
    def whole(s,tm):
        """整个盘面固定网格上的一份：弥散蓝光的三级柔化，与被点亮的星团、电离氢区。
        都不在画面自己的网格上算，否则画面一拉远，边缘外的光团、压着门槛的星团会在一帧之内忽明忽灭"""
        k=round(float(tm),5)
        if s.wh and s.wh[0]==k: return s.wh[1]
        n,L=1700,36.; p=n/L; X,Y=lens.grid(n,n,L,0.,0.); q=s.raw(tm,X,Y); s.wh=(k,dict(n=n,p=p,m=[blur(q['bs'],a*p) for a in (.10,.35,1.0)],lit=s._lit(tm,X,Y,p,q))); return s.wh[1]
    def base(s,tm,X,Y,px,K):
        """画面上的场；px：每 kpc 多少像素。尘埃光深、老年星光、蓝光、诞生率……"""
        X,Y=s.turn(X,Y,-s.rot) if s.rot else (X,Y); T=s.T; q=s.raw(tm,X,Y); r,Xn,Yn,g,g0,con,out_,fine,fine2,warm,far,ac,sf,clump,blue,cav=(q[k] for k in ('r','Xn','Yn','g','g0','con','out','fine','fine2','warm','far','ac','sf','clump','blue','cav')); B=lambda q,m:blur(q.astype(np.float32),max(m,.3)); G=s.whole(tm); n1,n2=T(Xn,Yn,.8,2)+.6*T(Xn,Yn,2.2,5),T(Xn,Yn,.8,4)+.6*T(Xn,Yn,2.2,7)
        at_=lambda i,m:cv2.remap(G['m'][i],((X+m*n2)*G['p']+G['n']/2-.5).astype(np.float32),(G['n']/2-.5-(Y-m*n1)*G['p']).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
        lag=np.maximum(at_(0,0.)*.60+at_(1,.45)*.75*(.40+.95*fine)+at_(2,.9)*.62*(.45+.45*fine+.45*fine2),0); lagd=(lag*out_).astype(np.float32); lag=lag*.62; blue=blue*.8+lag+.030*np.clip(far,0,9)**.55*ac**1.5*(.4+.9*np.clip(con-.4,0,1.8))*np.exp(-r/11.)*out_
        tau=(2.3*np.clip(con-.60,0,3.2)*np.minimum(g*3.2,1.8)*(.16+1.15*fine**1.3+.45*fine2**1.6)*1.25+.28*g0)*np.clip(out_+.05,0,1); tau+=.35*np.exp(-r/1.0)*fine; tau*=1-.8*cav; tau=(B(tau,1.0*K)*.6+B(tau,3.2*K)*.4)*.88
        return dict(r=r,Xn=Xn,Yn=Yn,tau=tau,warm=warm,blue=blue,lagd=lagd,sf=sf,clump=clump,fine=fine,cav=cav)
    def go(s,P,tm): # 粒子在 tm 时刻的盘面坐标（kpc）
        an=P[1]+np.interp(P[0],s.rr,s.om).astype(np.float32)*(tm-T610); return (P[0]*np.cos(an)).astype(np.float32),(P[0]*np.sin(an)).astype(np.float32)
    def lit(s,tm): return s.whole(tm)['lit']
    @staticmethod
    def shine(p,n,P): return np.clip((p*n/np.maximum(P[3],1e-4)-1)*1.5,0,1)
    def _lit(s,tm,X,Y,px,q):
        """画面里被点亮的星团与电离氢区：所在处的诞生率超过自己的门槛就点亮。返回两组 (x,y,光度,亮起程度)，坐标为 kpc。
        盘转起来以后，亮起程度取前后各一百二十万年的平均：星团穿过细碎的气体丝，照单帧算会忽明忽灭，照平均算是慢慢亮、慢慢暗，总光量不变"""
        x0,y0=X[0,0]-.5/px,Y[0,0]+.5/px; o=[]; u=float(np.clip((tm-600)/2.,0,1)); u=u*u*(3-2*u); h=1.2*(np.arange(9)-4)/5; W=np.cos(np.pi/2*h/1.2)**2; W/=W.sum()
        rate=((lambda sf,cav,clump,r:sf**1.25*clump+1e-7,s.nyo),(lambda sf,cav,clump,r:sf**1.7*(.35+cav+.6*clump)*np.exp(-r/14),s.nh2)); lum=lambda k,p,n,P:s.shine(p,n,P)*(np.maximum(p*n,1) if k==0 else 1.); L=[]
        for k,(P,(f,n)) in enumerate(zip((s.yo,s.h2),rate)): x,y=s.go(P,tm); L.append([x,y,(1-u)*lum(k,at(f(q['sf'],q['cav'],q['clump'],q['r']).astype(np.float32),(x-x0)*px,(y0-y)*px),n,P)])
        for d,w in zip(h,W) if u>0 else ():
            Z=[np.concatenate(z)[None] for z in zip(s.go(s.yo,tm+d),s.go(s.h2,tm+d))]; r,Xn,Yn,_,_,U,V,*_,S=s.flow(tm+d,*Z); _,sf,clump,cav=s.birth(tm+d,r,Xn,Yn,S,U,V); m=len(s.yo[0])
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
    def render(s,tm,X,Y,px,K,wide=1e3):
        """返回 线性光、尘埃光深、暖光（用来遮背景）。wide：画面宽（千秒差距），决定颗粒现出几分"""
        h,w=X.shape; T=s.T; q=s.base(tm,X,Y,px,K); r,Xn,Yn,tau,warm,blue,sf,clump,fine=(q[k] for k in ('r','Xn','Yn','tau','warm','blue','sf','clump','fine')); B=lambda q,m:blur(q.astype(np.float32),max(m,.3)); x0,y0=X[0,0]-.5/px,Y[0,0]+.5/px
        O,yd=s.grains(tm,X,Y,px,K,q); So,Sy=s.speck(O,yd,q,wide); warm2=warm*1.02+So; blue=blue+q['lagd']*.68+Sy; L1,L2=[(*s.turn(*l[:2],s.rot),*l[2:]) for l in s.lit(tm)]
        yo=np.zeros((h,w),np.float32); splat1(yo,(L1[0]-x0)*px,(y0-L1[1])*px,(L1[2]*L1[3]).astype(np.float32)*K*K*(px/42.67/K)**1.2); ob=B(yo,.55*K)*.26+B(yo,1.5*K)*.22+B(yo,5*K)*.35
        lens3=np.zeros((h,w,3),np.float32); lu=L2[2]; sg=np.maximum(.021*lu**.40*px,.55*K); lens._stars(lens3,(L2[0]-x0)*px,(y0-L2[1])*px,np.repeat((.16*lu**.42*L2[3]*2*np.pi*sg**2)[:,None],3,1).astype(np.float32),sg.astype(np.float32)); ha=lens3[...,0]*np.clip(np.exp(1.0*T(Xn,Yn,5.,6)+.6*T(Xn,Yn,11.,3)-.35),0,3.5)+.035*sf*clump*fine*np.exp(-r/12)
        F=.13; Q=lambda k:F+(1-F)*np.exp(-k*tau); tg=np.exp(-r/5.5)[...,None]; wc=C(1.16,.80,.44)*tg+C(.92,.86,.86)*(1-tg); E=lambda *k:np.stack([Q(v) for v in k],-1)
        rgb=warm2[...,None]*wc*E(.70,1.12,1.75)+blue[...,None]*C(.42,.70,1.32)*E(.62,1.05,1.6)+ob[...,None]*C(.72,.90,1.25)*E(.5,.7,.9)+ha[...,None]*C(1.25,.24,.46)*E(.35,.5,.6)
        return (rgb*1.35).astype(np.float32),tau.astype(np.float32),warm.astype(np.float32)
    nyo=.055; nh2=.030   # 点亮的比例，对应定稿样张里的星团与电离氢区个数
    def halos(s,o,X,Y,px,K,veil,g=1.):
        """银晕里的恒星。越往外越稀越暗，到 60 千秒差距自然没了，没有边"""
        x0,y0=X[0,0]-.5/px,Y[0,0]+.5/px; x=(s.halo[0]-x0)*px; y=(y0-s.halo[1])*px; f=s.halo[2]*s.hfade*(px/42.67/K)*g*at(veil.astype(np.float32),x.astype(np.float32),y.astype(np.float32)); t=s.halo[3][:,None]; c=(C(1.15,.80,.52)*(1-t)+C(.70,.88,1.25)*t)*f[:,None]*K*K; lens.stars(o,x,y,c*.10,.55*K); lens.stars(o,x,y,c*.055,1.35*K); lens.stars(o,x,y,c*.05,4*K); return o
