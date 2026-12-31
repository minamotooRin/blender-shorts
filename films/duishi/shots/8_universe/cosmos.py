"""宇宙篇的公共引擎：从后发座星系团之外，经长城、宇宙网，一直到可观测宇宙收成一个圆，是同一批星系、同一次曝光、同一台往后退的镜头。
星系来自引力模拟（sims/cosmos_points.py），摆成一只碗：我们在碗底，碗口是可观测宇宙的边。近处碗底几乎是平的；越退越远，碗壁从画面四周弯着收进来，鱼眼的弧度就这样自己长出来，没有换投影，也没有换图。
透视从无到有：画面 250 兆秒差距宽以前与前面各段一样是平行投影，到 1500 兆秒差距宽时已是 54 度视角的真实镜头，银河所在的平面始终不动。
拉尼亚凯亚：不另画线。快门一直开着，每颗星系自己拖出一道短而淡的光迹，头在它此刻的位置，尾是它三十五亿年前的方位；方向和长短取自同一套速度场（sims/cosmos_points.py 的 flows），颜色就是它自己的颜色。光迹的长度在空间里是定的，画面张开，它跟着缩，缩到不足一个像素就只剩那颗星系。四面八方的光迹指向画面下方同一处，巨引源就这样看出来，没有边界，也没有哪一刻被抹掉。
颜色有依据：星系团里以年老的红黄色椭圆星系为主，纤维上多是还在造星的蓝色星系；离我们越远看到的越早、越红；碗口一线暗橙是最古老的光。长度单位 Mpc。"""
import numpy as np, cv2, taichi as ti
from numba import njit, prange; from shortkit import lens, lumen; from shortkit.lens import C, blur; from shortkit.tix import ss
MPC=3.0857e22; RS=800.; BETA=.5/np.tan(np.radians(27.)); C0=((3.254,1.469),(-1.36,-4.25))      # 后发座与室女座：它们的成员由 gal_coma.py、gal_virgo.py 逐个画，这里让开
FULL=RS*(BETA+.27)/(.27*BETA)   # 碗口正好占画面高 96% 时的画面宽：全片拉远的终点
STREAK=1.      # 星系光迹的亮度；改成 0 就完全没有这一层
GYR=1.8      # 光迹在空间里的长度（Mpc）：流速中位数处约每秒 500 公里，乘三十五亿年
HS=np.array([.62,.42,.26,.15,.09])*1.95*1.45
S=lambda a,b,x:float(np.clip((x-a)/(b-a),0,1)**2*(3-2*np.clip((x-a)/(b-a),0,1))); L=lambda a,b,w:S(np.log(a),np.log(b),np.log(w))
fil,mid,gold,core=C(.13,.34,.92),C(.54,.54,.96),C(1.,.56,.20),C(1.,.86,.62)
_s=lambda g,a,b:(lambda t:t*t*(3-2*t))(np.clip((g-a)/(b-a),0,1))[...,None]
def tint(g): c=fil*(1-_s(g,.15,.80))+mid*_s(g,.15,.80); c=c*(1-_s(g,.60,1.10))+gold*_s(g,.60,1.10); return c*(1-_s(g,1.15,1.85))+core*_s(g,1.15,1.85)
# 逐像素的着色都在下面几个函数里一遍算完，各行并行
@njit(inline='always',cache=True)
def _e(x,a,b): t=min(max((x-a)/(b-a),np.float32(0)),np.float32(1)); return t*t*(3-2*t)
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _tone(m,e,k): # 面密度的反差
    for i in prange(m.shape[0]):
        for j in range(m.shape[1]): m[i,j]=max(m[i,j],np.float32(0))**e*k
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _over(m,h): # 最密的几处，留给光晕
    for i in prange(m.shape[0]):
        for j in range(m.shape[1]): h[i,j]=min(max(m[i,j]-np.float32(9),np.float32(0)),np.float32(160))
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _mix(o,a,x,b,y):
    for i in prange(o.shape[0]):
        for j in range(o.shape[1]): o[i,j]=a[i,j]*x+b[i,j]*y
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _grainy(p,a,b,soft,K): # 星系团里亮度压一压，仍分得出一粒粒星系
    for i in prange(p.shape[0]):
        for j in range(p.shape[1]): p[i,j]=p[i,j]/(1+soft*(.35*a[i,j]+.65*b[i,j]))**.78
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _light(o,m,b3,b10,g3,g11,g38,h4,h20,p,k0,k1,gam,dim,F,M,Go,Co):
    f1=.95*(.12+.88*k1)*(.03+.97*k0**1.5); f2=.32*(.35+.65*k1)*(.12+.88*k0); f3=.13*(.55+.45*k0); f4=.42*(.10+.90*k1)*k0; q=.10-.50*(1-k0); I=(1.,.95,.9)
    for i in prange(m.shape[0]):
        for j in range(m.shape[1]):
            x=np.log10(b3[i,j]*.75+b10[i,j]*.45+1e-3)+q; g=np.log10(max(m[i,j],1e-3)); g=1.05+(g-1.05)*.52 if g>1.05 else g; web=min(max((g+.22)/1.9,0.),1.55)**gam*f1
            s1,s2,s3=_e(x,.15,.80),_e(x,.60,1.10),_e(x,1.15,1.85); G=(min(max(g3[i,j],0.),6.)*.030+min(max(g11[i,j],0.),5.)*.028+min(max(g38[i,j],0.),3.)*.012)*f2; h=(h4[i,j]*.055+h20[i,j]*.058)*f4; u=p[i,j]*f3; l=0.
            for c in range(3): t=F[c]*(1-s1)+M[c]*s1; t=t*(1-s2)+Go[c]*s2; t=t*(1-s3)+Co[c]*s3; t=web*t+G*(t*.6+F[c]*.4)+u*(t*.65+.35*I[c])+h*Go[c]; o[i,j,c]=t; l=max(l,t)
            l+=1e-6; k=3.4*(1-np.exp(-l/3.4))/l*dim
            for c in range(3): o[i,j,c]*=k
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _theta(o,r,X,Y,px,xr):
    H,W=o.shape; n=len(X)
    for i in prange(H):
        for j in range(W):
            x=(j+.5-W/2)*px; y=(i+.5-H/2)*px; d=np.sqrt(x*x+y*y); r[i,j]=d/px
            if d>xr: o[i,j]=np.pi/2+(d-xr)/px*.001; continue
            k=min(max(np.searchsorted(X,d,side='right')-1,0),n-2); t=(d-X[k])/(X[k+1]-X[k]); o[i,j]=Y[k]+(Y[k+1]-Y[k])*min(max(t,0.),1.)
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _behind(o,b,b1,k2): # 更远的两层：暗一些、偏紫一些、略虚
    T=(1.02,.96,1.10); Q=(.46*b1*(1-.45*k2),.47*b1*(1-.45*k2),.66*b1*(1-.45*k2)); z=1-.12*b1
    for i in prange(o.shape[0]):
        for j in range(o.shape[1]):
            q=min(max(1-b[i,j,2]/(b[i,j,0]+1e-6),0.),1.)*.75; m=(b[i,j,0]+b[i,j,1]+b[i,j,2])/3
            for c in range(3): o[i,j,c]=o[i,j,c]*z+(b[i,j,c]*(1-q)+m*q*T[c])*Q[c]
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _rim(o,th,r,xr,K,on): # 越往碗口看到的时代越早：略暗、偏暖。碗口：先让星系在最后几个像素里淡没，再是极细的一线余晖
    A=(.08,-.14,-.28); B=(.0014,.0021,.0056); D=(1.,.55,.30)
    for i in prange(o.shape[0]):
        for j in range(o.shape[1]):
            u=min(max(th[i,j]/(np.pi/2),0.),1.); w=u**2.2; k=1-.25*u*u; z=1. if th[i,j]<np.pi/2+.0005 else 0.; e=1.; R=0.
            if on: e=min(max((xr-r[i,j])/(2.5*K+1e-6),0.),1.); q=(r[i,j]-xr*.993)/(xr*.0065); R=(np.exp(-q*q)+.30*np.exp(-(abs(r[i,j]-xr*.988)/(xr*.030))**1.3))*e*.05
            for c in range(3): o[i,j,c]=(o[i,j,c]*(1+w*A[c])*k+B[c]*z)*e+R*D[c]
@njit(fastmath=True,parallel=True,cache=True,nogil=True)
def _halo(o,a,b,c):
    for i in prange(o.shape[0]):
        for j in range(o.shape[1]):
            for k in range(3): o[i,j,k]=(o[i,j,k]+a[i,j,k]*np.float32(.060)+b[i,j,k]*np.float32(.045)+c[i,j,k]*np.float32(.030))*np.float32(1.11)
@ti.data_oriented
class Cosmos:
    def __init__(s,ctx):
        lumen.init(); s.W,s.H,s.K=ctx.W,ctx.H,ctx.W/1920; z=np.load(ctx.cache/'cosmos_points.npz'); P,d,a,k=z['p'],z['d'].astype(np.float32),z['a'],z['k']; s.n=len(P)
        s.P=ti.Vector.field(3,ti.f32,s.n); s.P.from_numpy(P); s.D=ti.field(ti.f32,s.n); s.D.from_numpy(d); s.A=ti.field(ti.f32,s.n); s.A.from_numpy(a); s.L=ti.field(ti.i8,s.n); s.L.from_numpy(k)
        r=np.random.default_rng(17); q=np.where((k==0)&(np.hypot(P[:,0],P[:,1])<150))[0]; q=q[r.random(len(q))<a[q]/a[q].max()*.030*10**(.22*np.clip(d[q],0,2))*np.prod([1-.97*np.exp(-((P[q,0]-x)**2+(P[q,1]-y)**2)/2.6**2) for x,y in C0],0)]; s.G=s.catalog(P[q],d[q],r); s.Gz=P[q,2]; del P,d,a,k
        f=lambda n:ti.Vector.field(n,ti.f32,(s.H,s.W)); s.acc,s.bk=f(5),f(5); s.st=ti.field(ti.f32,(s.H,s.W)); s.sb=ti.field(ti.f32,(s.H,s.W))
        s.U=ti.Vector.field(3,ti.f32,(81,81,21)); s.U.from_numpy(z['flow']); s.tr=ti.Vector.field(3,ti.f32,(s.H,s.W)); s.g=ti.Vector.field(4,ti.f32,(len(s.G),2)); s.g.from_numpy(np.stack([np.c_[s.G[:,:2],s.Gz,s.G[:,2]],np.c_[s.G[:,7:10],s.G[:,6]]],1).astype(np.float32)); del z
    def catalog(s,P,d,r): # 够大、能看出形状的星系：密处多是金色椭圆星系，疏处多是蓝色旋涡星系；尺寸放大约两倍半，否则不到一个像素
        n=len(P); G=np.zeros((n,12),np.float32); G[:,:2]=P[:,:2]; d=np.clip(d,-1,2.4); el=r.random(n)<np.clip(.16+.38*d,.05,.93); p=r.uniform(0,np.pi,n); G[:,2]=.0124*(1+np.minimum(r.pareto(2.4,n),4.5))*np.where(el,1.+.35*np.clip(d-1,0,1.4),1.1); G[:,3]=np.cos(p); G[:,4]=np.sin(p); G[:,5]=np.where(el,r.uniform(.55,1,n),r.uniform(.22,1,n)); G[:,6]=(r.pareto(2.2,n)*.8+.5)*.88
        G[:,7:10]=np.where(el[:,None],C(1.,.70,.40)*r.uniform(.8,1.2,(n,1)),np.where(r.random(n)[:,None]<.7,C(.55,.78,1.25),C(.95,.88,.95)))*r.uniform(.9,1.1,(n,3)); G[:,10]=el; G[:,11]=np.sign(r.random(n)-.5); return G
    @ti.func
    def h(s,i,k):
        n=ti.cast(i,ti.u32)*ti.u32(2654435761)+ti.u32(k)*ti.u32(1013904223); n^=n>>15; n*=ti.u32(2246822519); n^=n>>13; n*=ti.u32(3266489917); n^=n>>16; return (ti.cast(n>>8,ti.f32)+.5)/16777216.
    @ti.func
    def put(s,F,I,J,f,e,v): F[J,I]+=v*(1-f)*(1-e); F[J,I+1]+=v*f*(1-e); F[J+1,I]+=v*(1-f)*e; F[J+1,I+1]+=v*f*e
    @ti.kernel
    def splat(s,px:ti.f32,D:ti.f32,kp:ti.f32,NP:ti.f32,gs:ti.f32,b1:ti.f32,vd:ti.f32,cr:ti.f32,own:ti.f32,wall:ti.f32,tl:ti.f32,tb:ti.f32):
        for I in ti.grouped(s.acc): s.acc[I]=ti.Vector([0.]*5); s.bk[I]=ti.Vector([0.]*5); s.st[I]=0.; s.sb[I]=0.
        for i in range(s.n):
            q=s.P[i]; u=1-kp*q[2]/D
            if u>.12:
                f=1/u; a=q[0]*f/px+s.W/2-.5; b=s.H/2-q[1]*f/px-.5
                mg=ti.select(s.L[i]==0,3.*tl/px,0.); on=1 if a>=0 and b>=0 and a<s.W-1 and b<s.H-1 else 0
                if on==1 or (mg>1. and a>-mg and b>-mg and a<s.W+mg and b<s.H+mg):      # 画外不远处的星系，光迹会伸进来
                    I=ti.cast(ti.floor(a),ti.i32); J=ti.cast(ti.floor(b),ti.i32); x=a-I; y=b-J; d=s.D[i]; l=s.L[i]; k=0 if d<0 else 1 if d<.4771 else 2 if d<.9542 else 3 if d<1.4771 else 4
                    nx,ny,nz=-q[0],-q[1],RS-q[2]; vx,vy,vz=-q[0]*kp,-q[1]*kp,D-q[2]*kp; cs=(nx*vx+ny*vy+nz*vz)/ti.sqrt((nx*nx+ny*ny+nz*nz+1e-6)*(vx*vx+vy*vy+vz*vz)); cs=ti.pow(ti.max(cs,.10),.95)   # 碗壁侧着看会叠得很厚，压住一部分
                    m=s.A[i]*f*f/(px*px)
                    if l==0 and q[0]*q[0]+q[1]*q[1]<40000.:      # 正对镜头的两层：我们自己这一层随拉远慢慢退暗，后面的宇宙长城才显得出来；长城这张薄片上的星系按巡天的疏密再提一点
                        if q[2]<45.: m*=1-own*(1-ss(120.,170.,ti.sqrt(q[0]*q[0]+q[1]*q[1])))
                        else: m*=1+wall/((1+ti.exp((ti.abs(q[0]-22)-100)/10))*(1+ti.exp((ti.abs(q[1]-9-.10*q[0])-30)/8)))
                    g=m*cs; lum=NP*m*ti.pow(10.,-cr*ti.max(d-.6,0.)+vd*(ti.min(d,1.6)-.35)); pr=ti.min(lum/(s.K*s.K),.6); hh=s.h(i,11); fl=0.
                    if hh<pr*1.5: fl=gs*cs*ti.min(ti.pow(pr/hh,.667),45.)*ti.min(1.,(1.5-hh/pr)*1.6)
                    if on==0: pass
                    elif l==0: s.put(s.acc,I,J,x,y,ti.Vector([g*(k==0),g*(k==1),g*(k==2),g*(k==3),g*(k==4)]))
                    else:
                        th=ti.sqrt(q[0]*q[0]+q[1]*q[1]); t=ti.min(ti.max((ti.atan2(th,RS-q[2])-.95)/.45,0.),1.); g*=(1-t*t*(3-2*t))*(b1 if l==1 else b1*.55); fl*=(1-t)*(b1 if l==1 else b1*.5); s.put(s.bk,I,J,x,y,ti.Vector([g*(k==0),g*(k==1),g*(k==2),g*(k==3),g*(k==4)]))
                    if fl>0.:
                        if l==0:
                            if on==1: s.put(s.st,I,J,x,y,fl)
                            if tl*tb>0.: s.tail(s.st,q,f,px,kp,D,tl,fl*tb)
                        else: s.put(s.sb,I,J,x,y,fl)
    @ti.func
    def flowat(s,q): # 本动速度流，三线性插值
        u=ti.Vector([(q[0]+200)/5.,(q[1]+200)/5.,(q[2]+150)/10.]); u=ti.max(ti.min(u,ti.Vector([79.99,79.99,19.99])),0.); i=ti.cast(u,ti.i32); f=u-i; r=ti.Vector([0.,0.,0.])
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=s.U[i+ti.Vector([a,b,c])]*(f[0] if a else 1-f[0])*(f[1] if b else 1-f[1])*(f[2] if c else 1-f[2])
        return r
    @ti.func
    def tail(s,F,q,f,px,kp,D,tl,v): # 一颗星系的光迹：从它自己往来处退，越远越淡。每个像素上的亮度不随画面大小变，所以光迹缩短时总光量跟着减少，短到不足一个像素就自然没有了
        o=q-s.flowat(q)*tl; g=1/ti.max(1-kp*o[2]/D,.2); A=ti.Vector([q[0]*f,q[1]*f])/px; B=ti.Vector([o[0]*g,o[1]*g])/px; l=(B-A).norm(); n=ti.min(ti.max(ti.cast(ti.ceil(l/.75),ti.i32),1),220)
        for k in range(n):
            t=(k+.5)/n; p=A+(B-A)*t; x=p[0]+s.W/2-.5; y=s.H/2-p[1]-.5
            if x>=0 and y>=0 and x<s.W-1 and y<s.H-1: X=ti.cast(ti.floor(x),ti.i32); Y=ti.cast(ti.floor(y),ti.i32); s.put(F,X,Y,x-X,y-Y,v*(ti.pow(1-t,1.6)*(l/n)))
    @ti.kernel
    def tails(s,px:ti.f32,D:ti.f32,kp:ti.f32,tl:ti.f32): # 看得出形状的那些星系，光迹带着各自的冷暖
        for I in ti.grouped(s.tr): s.tr[I]=ti.Vector([0.,0.,0.])
        for i in range(s.g.shape[0]):
            a=s.g[i,0]; c=s.g[i,1]; q=a.xyz; f=1/(1-kp*q[2]/D); s.tail(s.tr,q,f,px,kp,D,tl,c.xyz*(ti.min(c[3],3.)*ti.min(a[3]/px/s.K*.9,2.2)*ti.max(s.K,1.)))
    def expo(s,w): # 快门开到现在，光迹长到了几成：约 4:15 开始，4:20 弦乐出发时渐快，4:28 众声汇成一个音时停住。之后一直不变
        x=np.log(w/19.3)/np.log(97.2/19.3); return float(np.clip(x,0,1)**2.4) if x<.97 else float(1-.0714*max(1.-(x-.97)/.06,0.)**2) if x<1.03 else 1.
    def theta(s,w,D): # 每个像素落在碗的哪一圈（弧度）；碗口之外返回大于 π/2 的值
        t=np.linspace(0,np.pi/2,900); z=RS*(1-np.cos(t)); x=RS*np.sin(t)*D/np.maximum(D-z,1e-3); ok=D-z>.05*D; x=np.where(ok,x,1e9); px=w/s.W; xr=float(x[-1]) if ok[-1] else 1e9; o=np.empty((s.H,s.W),np.float32); r=np.empty((s.H,s.W),np.float32); _theta(o,r,x[ok],t[ok],px,xr); return o,r,xr/px
    def shade(s,a,pts,px,w,sc,gam=2.9,soft=0.,dim=1.):
        """面密度变成光。a：五档密度各自的面密度；sc：各档平滑长度的倍数（点越密越不需要平滑）"""
        K=s.K; m=np.zeros((s.H,s.W),np.float32)
        q=max(K,1.)      # 画幅大时最少也按 1080p 的一个像素化开（连同撒点时摊到四格的那一点展宽）：下面取对数，点越尖，暗处的雾越亮
        for k in range(5): m+=blur(a[...,k],float(np.hypot(max(HS[k]/px*sc*(1.6 if k==0 else 1.),.50*q),np.sqrt((q*q-1)/6))))
        k1=L(90,520,w); k0=L(16,210,w); k2=L(500,3000,w); _tone(m,1+.42*k2,1+.35*k2); f=max(.55,.62/max(px/K,.02)**.30)*max(K,.4); h=np.empty_like(m); _over(m,h); p=np.empty_like(m); _mix(p,blur(pts,.50*max(K,.7)),1.9,blur(pts,1.9*K),1.6)
        if soft: _grainy(p,blur(p,2.5*K),blur(p,7*K),soft,K)
        o=np.empty((s.H,s.W,3),np.float32); _light(o,m,blur(m,3.*f),blur(m,10*f),blur(m,3.2*f),blur(m,11*f),blur(m,38*f),blur(h,4*f),blur(h,20*f),p,k0,k1,gam,dim,fil,mid,gold,core); return o,m
    def main(s,w,T=0.):
        """画面宽 w（Mpc）时的画面。T 不用：这时银幕一秒已是上亿年，动的只有镜头"""
        w=min(w,FULL); W,H,K=s.W,s.H,s.K; px=w/W; kp=L(250,1500,w); D=BETA*w; k0=L(16,210,w); k2=L(500,3000,w); s.splat(px,D,kp,.030*(1-.35*L(500,3000,w)),K*K,L(60,420,w),.28+.30*k2,.30+.18*(1-L(60,500,w)),.72*L(170,420,w),1.9*L(150,420,w)*(1-.5*L(900,2600,w)),GYR*s.expo(w),.115*STREAK*min(K,1/K))      # 光迹按像素逐点铺：画幅大一倍，一条线占的像素只多一倍、面积却是四倍，星点已按面积补过，这里退回一半
        o,m=s.shade(s.acc.to_numpy(),s.st.to_numpy(),px,w,float(np.interp(np.log(w),np.log([60.,250.,900.,3500.]),[.30,.40,.70,1.02])),soft=.06+.95*(1-L(45,600,w))); b1=L(60,420,w)
        th,r,xr=s.theta(w,D)
        if b1>0: b,_=s.shade(s.bk.to_numpy(),s.sb.to_numpy(),px,w,1.05); _behind(o,blur(b,.7*K),b1,k2)
        if w<900: # 大小严格照真实比例缩，不随画面宽另外改；画面还窄时只把亮度压低，免得星系团像是在长大
            G=s.G.copy(); f=1/(1-kp*s.Gz/D); G[:,:2]*=f[:,None]; G[:,2]*=f; G[:,6]*=min(w/50.,1.)**1.2; g=np.zeros_like(o); lens.galaxies(g,G,px)
            if STREAK*s.expo(w)>0: s.tails(px,D,kp,GYR*s.expo(w)); t=s.tr.to_numpy(); g+=(blur(t,max(.6*K,.35))*.7+blur(t,1.8*K)*.5)*(.07*STREAK)
            o=o+g*(1-L(260,900,w))*(.28+.72*L(12,110,w))
        _rim(o,th,r,xr,K,xr<1e6/px); b=np.minimum(o,7); _halo(o,blur(b,8*K),blur(b,28*K),blur(b,90*K)); return o
