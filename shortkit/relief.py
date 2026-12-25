"""Relief：平行俯视下的“浮雕”渲染器（Taichi）。每个像素只有一条竖直视线，所以整个场景就是一张高度图：
球、胶囊和程序化高度场写进同一张缓冲，再做侧光阴影、环境遮蔽、次表面透光和景深。没有随机采样，帧间稳定。
两种写法：soft 用对数和做柔和并集（分子、细胞、神经，互相融进去）；hard 用深度比较（需要精确贴图坐标的物体）。"""
import numpy as np, taichi as ti
from .tix import *
from . import lumen
NB=((1,0),(-1,0),(0,1),(0,-1),(.7071,.7071),(-.7071,.7071),(.7071,-.7071),(-.7071,-.7071))
@ti.data_oriented
class Relief:
    def __init__(s,W,H,ss=2):
        s.W0,s.H0,s.ss=W,H,ss; s.W,s.H=W*ss,H*ss; sh=(s.H,s.W); f=lambda:ti.field(ti.f32,sh)
        s.S,s.Z,s.sh,s.ao,s.th,s.tw=f(),f(),f(),f(),f(),f(); s.t1,s.t2=f(),f(); s.A=ti.Vector.field(4,ti.f32,sh); s.N=ti.Vector.field(3,ti.f32,sh); s.C=ti.Vector.field(3,ti.f32,sh); s.fw=ti.field(ti.f32,())
        s.O=ti.Vector.field(4,ti.f32,(H,W)); s.D=ti.Vector.field(4,ti.f32,(H,W))
    def begin(s,fw): s.fw[None]=fw; s._clear()
    @ti.kernel
    def _clear(s):
        for I in ti.grouped(s.S): s.S[I]=0.; s.A[I]=v4(0.); s.Z[I]=-1e9; s.sh[I]=0.; s.ao[I]=1.
    @ti.func
    def xy(s,i,j): p=s.fw[None]/s.W; return v2((j+.5)*p-s.fw[None]*.5,(s.H*.5-i-.5)*p)
    @ti.func
    def px(s): return s.fw[None]/s.W
    # ---------- 柔和并集：Z = k·ln Σexp(h/k) ----------
    @ti.kernel
    def soft_spheres(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),k:ti.f32,zr:ti.f32):
        """P (n,4): x y z r；Q (n,4): 属性；k: 融合长度；zr: 参考高度（取最高处附近）"""
        for n in range(P.shape[0]):
            p=s.px(); r=P[n,3]; cx=(P[n,0]+s.fw[None]*.5)/p-.5; cy=s.H*.5-P[n,1]/p-.5; R=r/p; w=1.; q=r
            if R<.9: w=(R/.9)**2; q=.9*p; R=.9        # 小于一个像素：按面积减弱，不跳动
            if r>0 and cx+R>0 and cx-R<s.W and cy+R>0 and cy-R<s.H:
                for i in range(ti.max(int(cy-R),0),ti.min(int(cy+R)+2,s.H)):
                    for j in range(ti.max(int(cx-R),0),ti.min(int(cx+R)+2,s.W)):
                        d2=((j-cx)**2+(i-cy)**2)*p*p/(q*q)
                        if d2<1.: h=P[n,2]+r*ti.sqrt(1-d2); e=w*(1-ss(.55,1.,d2))*ti.exp(ti.max(ti.min((h-zr)/k+70.,86.),-80.)); s.S[i,j]+=e; s.A[i,j]+=e*v4(Q[n,0],Q[n,1],Q[n,2],Q[n,3])
    @ti.kernel
    def soft_caps(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),k:ti.f32,zr:ti.f32,rmin:ti.f32,soft:ti.f32,join:ti.i32):
        """soft: 边缘淡入程度 0..1；join=1 时相邻两段在接头处各占一半权重，细线不会出现珠子；P (n,8): 两端 x y z r；Q (n,8): 两端属性；rmin: 最细画到多少像素（更细的按宽度减弱）"""
        for n in range(P.shape[0]):
            p=s.px(); a=v3(P[n,0],P[n,1],P[n,2]); b=v3(P[n,4],P[n,5],P[n,6]); ra=P[n,3]; rb=P[n,7]; rm=ti.max(ra,rb); R=ti.max(rm,rmin*p)
            x0=(ti.min(a[0],b[0])-R+s.fw[None]*.5)/p; x1=(ti.max(a[0],b[0])+R+s.fw[None]*.5)/p; y0=s.H*.5-(ti.max(a[1],b[1])+R)/p; y1=s.H*.5-(ti.min(a[1],b[1])-R)/p; e2=v2(b[0]-a[0],b[1]-a[1]); L=e2.dot(e2)+1e-12
            if rm>0 and x1>0 and x0<s.W and y1>0 and y0<s.H:
                for i in range(ti.max(int(y0),0),ti.min(int(y1)+2,s.H)):
                    for j in range(ti.max(int(x0),0),ti.min(int(x1)+2,s.W)):
                        q=s.xy(i,j)-v2(a[0],a[1]); t=sat(q.dot(e2)/L); r=mix(ra,rb,t); w=1.; rr=r
                        if r<rmin*p: w=r/(rmin*p); rr=rmin*p
                        if join>0: Ln=ti.sqrt(L); al=q.dot(e2)/Ln; c=ti.min(rr,.5*Ln); w*=sat(.5+.5*al/c)*sat(.5+.5*(Ln-al)/c)
                        d2=(q-t*e2).norm_sqr()/(rr*rr)
                        if d2<1.: h=mix(a[2],b[2],t)+r*ti.sqrt(1-d2); e=w*(1-ss(.65,1.,d2)*soft)*ti.exp(ti.max(ti.min((h-zr)/k+70.,86.),-80.)); s.S[i,j]+=e; s.A[i,j]+=e*mix(v4(Q[n,0],Q[n,1],Q[n,2],Q[n,3]),v4(Q[n,4],Q[n,5],Q[n,6],Q[n,7]),t)
    @ti.kernel
    def resolve(s,k:ti.f32,zr:ti.f32): # 把柔和并集收成高度与属性；空处 Z=-1e9
        for I in ti.grouped(s.S):
            if s.S[I]>0: s.Z[I]=zr+k*(ti.log(s.S[I])-70.); s.A[I]=s.A[I]/s.S[I]
            else: s.Z[I]=-1e9
    # ---------- 深度比较：两遍，先比高度，再写属性 ----------
    @ti.kernel
    def hard_caps(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),rmin:ti.f32,ps:ti.i32):
        for n in range(P.shape[0]):
            p=s.px(); a=v3(P[n,0],P[n,1],P[n,2]); b=v3(P[n,4],P[n,5],P[n,6]); ra=P[n,3]; rb=P[n,7]; R=ti.max(ti.max(ra,rb),rmin*p); e2=v2(b[0]-a[0],b[1]-a[1]); L=e2.dot(e2)+1e-12
            x0=(ti.min(a[0],b[0])-R+s.fw[None]*.5)/p; x1=(ti.max(a[0],b[0])+R+s.fw[None]*.5)/p; y0=s.H*.5-(ti.max(a[1],b[1])+R)/p; y1=s.H*.5-(ti.min(a[1],b[1])-R)/p
            if x1>0 and x0<s.W and y1>0 and y0<s.H:
                for i in range(ti.max(int(y0),0),ti.min(int(y1)+2,s.H)):
                    for j in range(ti.max(int(x0),0),ti.min(int(x1)+2,s.W)):
                        q=s.xy(i,j)-v2(a[0],a[1]); t=sat(q.dot(e2)/L); r=ti.max(mix(ra,rb,t),rmin*p); g=q-t*e2; d2=g.norm_sqr()/(r*r)
                        if d2<1.:
                            h=mix(a[2],b[2],t)+r*ti.sqrt(1-d2)
                            if ps==0: ti.atomic_max(s.Z[i,j],h)
                            elif h>=s.Z[i,j]-1e-6*ti.abs(h): sg=1. if e2[0]*g[1]-e2[1]*g[0]>0 else -1.; s.A[i,j]=v4(mix(Q[n,0],Q[n,1],t),sg*ti.sqrt(d2),Q[n,2],Q[n,3])   # 弧长、横向 -1..1、编号、备用
    # ---------- 几何量 ----------
    @ti.func
    def z(s,x,y): # 双线性取高度；x,y 为像素
        i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I0=ti.max(ti.min(int(i),s.W-1),0); I1=ti.max(ti.min(int(i)+1,s.W-1),0); J0=ti.max(ti.min(int(j),s.H-1),0); J1=ti.max(ti.min(int(j)+1,s.H-1),0)
        return (s.Z[J0,I0]*(1-a)+s.Z[J0,I1]*a)*(1-b)+(s.Z[J1,I0]*(1-a)+s.Z[J1,I1]*a)*b
    @ti.kernel
    def normals(s,amp:ti.f32): # 由高度差分得到法线；轮廓处取较小的一侧，避免锯齿。amp 夸大起伏
        for i,j in s.Z:
            p=s.px(); z=s.Z[i,j]; a=(s.Z[i,ti.min(j+1,s.W-1)]-z); b=(z-s.Z[i,ti.max(j-1,0)]); c=(s.Z[ti.max(i-1,0),j]-z); d=(z-s.Z[ti.min(i+1,s.H-1),j])
            gx=a if ti.abs(a)<ti.abs(b) else b; gy=c if ti.abs(c)<ti.abs(d) else d; gx=ti.max(ti.min(gx/p*amp,9.),-9.); gy=ti.max(ti.min(gy/p*amp,9.),-9.); s.N[i,j]=v3(-gx,-gy,1.).normalized()
    @ti.kernel
    def shadow(s,ax:ti.f32,ay:ti.f32,tan:ti.f32,reach:ti.f32,soft:ti.f32,n:ti.i32):
        """侧光阴影。(ax,ay) 指向光源的水平单位向量，tan 光线仰角正切，reach 最远投影距离（世界单位），soft 半影宽度"""
        for i,j in s.Z:
            p=s.px(); z0=s.Z[i,j]; o=0.; g=.06711056*j+.00583715*i; g=52.9829189*(g-ti.floor(g)); g-=ti.floor(g)      # 固定的有序抖动，消掉分步的条纹
            for q in range(n):
                f=(q+.25+.75*g)/n; d=reach*f*f; x=j+ax*d/p; y=i-ay*d/p; m=ti.min(ti.min(x,s.Z.shape[1]-1-x),ti.min(y,s.Z.shape[0]-1-y))
                if o>1. or m<0.: break       # 画外没有高度，不能把边上的物体当成一道无穷长的墙
                o=ti.max(o,((s.z(x,y)-z0-d*tan)/(soft*(.35+d/reach))-.12)*ti.min(1.,.15+m/(.02*s.Z.shape[1])))
            s.sh[i,j]=1-ss(0.,1.,o)
    @ti.kernel
    def occlude(s,r0:ti.f32,r1:ti.f32,n:ti.i32,power:ti.f32): # 八方向地平线遮蔽，半径从 r0 到 r1（世界单位）按倍数增大
        for i,j in s.Z:
            p=s.px(); z0=s.Z[i,j]; o=0.
            for m in ti.static(range(8)):
                h=0.
                for q in range(n): d=r0*ti.pow(r1/r0,q/ti.max(n-1.,1.)); dz=s.z(j+NB[m][0]*d/p,i-NB[m][1]*d/p)-z0; h=ti.max(h,dz/ti.sqrt(dz*dz+d*d)*(1-.5*q/n))
                o+=h
            s.ao[i,j]=ti.pow(ti.max(1-o/8,0.),power)
    def blur(s,f,sigma): # 可分离高斯（像素为超采样后的像素），原地
        if sigma<.4: return
        if sigma>9: # 半径大时隔点采样
            s._blur(f,s.t2,1,0,sigma,max(int(sigma/4),1)); s._blur(s.t2,f,0,1,sigma,max(int(sigma/4),1))
        else: s._blur(f,s.t2,1,0,sigma,1); s._blur(s.t2,f,0,1,sigma,1)
    @ti.kernel
    def _blur(s,a:ti.template(),b:ti.template(),dx:ti.i32,dy:ti.i32,sg:ti.f32,st:ti.i32):
        n=ti.cast(ti.ceil(2.6*sg/st),ti.i32)
        for i,j in a:
            r=0.; w=0.
            for q in range(-n,n+1): g=ti.exp(-.5*(q*st/sg)**2); r+=g*a[ti.max(ti.min(i+dy*q*st,s.H-1),0),ti.max(ti.min(j+dx*q*st,s.W-1),0)]; w+=g
            b[i,j]=r/w
    # ---------- 收尾：下采样、景深 ----------
    @ti.kernel
    def _down(s):
        for i,j in s.O:
            c=v3(0.); z=0.; n=0.
            for a,b in ti.static(ti.ndrange(s.ss,s.ss)): c+=s.C[i*s.ss+a,j*s.ss+b]; z+=s.Z[i*s.ss+a,j*s.ss+b]; n+=1.
            s.O[i,j]=v4(c[0]/n,c[1]/n,c[2]/n,z/n)
    @ti.kernel
    def _dof(s,zf:ti.f32,rng:ti.f32,cmax:ti.f32,free:ti.f32,n:ti.i32):
        for i,j in s.O:
            c0=ti.min(ti.max(ti.abs(s.O[i,j][3]-zf)-free,0.)/rng,1.)*cmax; a=s.O[i,j]; r=v3(a[0],a[1],a[2]); w=1.
            for q in range(1,n):
                d=cmax*ti.sqrt(q/ti.cast(n,ti.f32)); th=q*2.399963; y=ti.max(ti.min(int(ti.round(i+d*ti.sin(th))),s.H0-1),0); x=ti.max(ti.min(int(ti.round(j+d*ti.cos(th))),s.W0-1),0); b=s.O[y,x]; c=ti.min(ti.max(ti.abs(b[3]-zf)-free,0.)/rng,1.)*cmax
                if b[3]<a[3]: c=ti.min(c,c0)      # 身后的虚像不能盖到清楚的前景上
                g=sat(c-d+1.)/(1.+c*c*.12)*(1+c0*c0*.12); r+=g*v3(b[0],b[1],b[2]); w+=g
            r/=w; s.D[i,j]=v4(r[0],r[1],r[2],1.)
    def out(s,zf=0.,rng=1.,cmax=0.,free=0.,n=56): # 返回 (H,W,3)。cmax: 最大弥散圆半径（像素）
        s._down()
        if cmax<.5: return s.O.to_numpy()[...,:3]
        s._dof(zf,rng,cmax,free,n); return s.D.to_numpy()[...,:3]
# ---------- 视网膜的公用几何 ----------
@ti.func
def hexcell(p,s,jit):
    """六方密排加抖动的细胞拼图（p 以细胞间距为 1，正中恰好有一个细胞）。返回 (到中心的向量 xy, 到边界的距离, 编号 0..1)"""
    j=ti.floor(p[1]/.8660254+.5); i=ti.floor(p[0]-.5*j+.5); I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); a=9.; b=9.; q=v2(0.,0.); c=v2(0.,0.); h=0.
    for m in range(20):
        x=m%5-2; y=m//5-1; u=I+x; v=J+y; k=0. if (u==0 and v==0) else jit; o=v2(u+.5*v,v*.8660254)+(v2(rnd2(u,v,s),rnd2(u,v,s+1))-.5)*k-p; e=o.norm()
        if e<a: b=a; c=q; a=e; q=o; h=rnd2(u,v,s+2)
        elif e<b: b=e; c=o
    m=(q+c)*.5; n=(c-q); return v4(-q[0],-q[1],m.dot(n)/(n.norm()+1e-6),h)
def hexcenters(n,s,jit): # 与 hexcell 相同的中心，供 numpy 端摆放细胞器：返回 (u,v,x,y,编号)
    M=np.uint64(0xffffffff)
    def _hh(x): x=x&M; x=((x^(x>>np.uint64(16)))*np.uint64(0x45d9f3b))&M; x=((x^(x>>np.uint64(16)))*np.uint64(0x45d9f3b))&M; return x^(x>>np.uint64(16))
    def rnd(i,j,k): I=i.astype(np.int64).astype(np.uint64)&M; J=j.astype(np.int64).astype(np.uint64)&M; h=_hh((I*np.uint64(73856093))&M^_hh(((J*np.uint64(19349663))&M)^np.uint64((k*83492791)&0xffffffff))); return (h&np.uint64(0xffffff)).astype(np.float64)/16777216.
    v,u=np.mgrid[-n:n+1,-2*n:2*n+1]; u,v=u.ravel(),v.ravel(); k=np.where((u==0)&(v==0),0.,jit); x=u+.5*v+(rnd(u,v,s)-.5)*k; y=v*.8660254+(rnd(u,v,s+1)-.5)*k; return np.stack([u,v,x,y,rnd(u,v,s+2)],-1)
ROD=2.0e-6   # 视杆间距（米），颜色出现、细胞器、视杆之林三段共用同一张拼图
