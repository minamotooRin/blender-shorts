"""行星的逐像素着色（Taichi）：平行投影与椭球求交，真实影像和高程，地形投影到地面的影子，薄大气，光环。
坐标：镜头坐标系，x 向右、y 向上、z 朝镜头；长度以行星赤道半径为 1。"""
import numpy as np, taichi as ti, taichi.math as tm; from types import SimpleNamespace
from shortkit.tix import *; from rnoise import *
def basis(pole,W0=0.): # 以自转轴建立经纬坐标：本初子午线方向、东经 90 度方向
    pole=np.asarray(pole,float); pole=pole/np.linalg.norm(pole); a=np.cross([0,0,1.],pole); a/=np.linalg.norm(a)+1e-12; b=np.cross(pole,a); w=np.radians(W0); return tm.vec3(*(np.cos(w)*a+np.sin(w)*b)),tm.vec3(*(-np.sin(w)*a+np.cos(w)*b)),tm.vec3(*pole)
def meridian(pole,d,lon=0.): # 求 W0，使经度 lon 正对方向 d
    a,b,p=[np.array([v[0],v[1],v[2]]) for v in basis(pole)]; return float(np.degrees(np.arctan2(d@b,d@a))-lon)
@ti.data_oriented
class Mip:
    """带多级缩小的经纬贴图；channels 为 1 或 3。lod 按像素覆盖的贴图格数选，缩小时不闪"""
    def __init__(s,a,scale=1.,offset=0.):
        a=np.asarray(a); s.c=1 if a.ndim==2 else a.shape[2]; dt=ti.u8 if a.dtype==np.uint8 else ti.i16; L=[a]; 
        while min(L[-1].shape[:2])>24:
            q=L[-1]; h,w=q.shape[0]//2*2,q.shape[1]//2*2; q=q[:h,:w].astype(np.float32); q=(q[::2,::2]+q[1::2,::2]+q[::2,1::2]+q[1::2,1::2])/4; L.append(np.rint(q).astype(a.dtype))
        s.n=len(L); s.w0,s.h0=a.shape[1],a.shape[0]; s.scale,s.off=scale,offset; s.f=ti.field(dt,sum(q.size for q in L)); s.f.from_numpy(np.concatenate([q.ravel() for q in L])); s.o=ti.field(ti.i32,(s.n,3)); o=0
        for i,q in enumerate(L): s.o[i,0],s.o[i,1],s.o[i,2]=o,q.shape[1],q.shape[0]; o+=q.size
    @ti.func
    def _at(s,l,u,v):
        o,w,h=s.o[l,0],s.o[l,1],s.o[l,2]; x=u*w-.5; y=v*h-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); i0=(I%w+w)%w; i1=((I+1)%w+w)%w; j0=ti.max(ti.min(J,h-1),0); j1=ti.max(ti.min(J+1,h-1),0); r=v3(0.,0.,0.)
        for k in ti.static(range(s.c)):
            r[k]=(ti.cast(s.f[o+(j0*w+i0)*s.c+k],ti.f32)*(1-a)+ti.cast(s.f[o+(j0*w+i1)*s.c+k],ti.f32)*a)*(1-b)+(ti.cast(s.f[o+(j1*w+i0)*s.c+k],ti.f32)*(1-a)+ti.cast(s.f[o+(j1*w+i1)*s.c+k],ti.f32)*a)*b
        return r
    @ti.func
    def get(s,lat,lon,foot): # foot: 像素在球面上的大小（弧度）
        u=lon/6.2831853+.5; u-=ti.floor(u); v=.5-lat/3.14159265; l=ti.max(ti.log(ti.max(foot*s.w0/6.2831853,1e-6))*1.4427,0.); l=ti.min(l,s.n-1.001); i=ti.cast(l,ti.i32); f=l-i; r=s._at(i,u,v)*(1-f)+s._at(ti.min(i+1,s.n-1),u,v)*f; return r*s.scale+s.off
@ti.func
def hit(X,Y,P,flat): # 椭球求交：返回 (是否命中, 点)
    k=1/(1-flat)**2-1; po=X*P[0]+Y*P[1]; A=1+k*P[2]*P[2]; B=2*k*po*P[2]; Cc=X*X+Y*Y+k*po*po-1; D=B*B-4*A*Cc; z=(-B+ti.sqrt(ti.max(D,0.)))/(2*A); return D,v3(X,Y,z)
def hit_np(X,Y,P,flat): # 同上，单点的 numpy 版
    k=1/(1-flat)**2-1; po=X*P[0]+Y*P[1]; A=1+k*P[2]**2; B=2*k*po*P[2]; Cc=X*X+Y*Y+k*po*po-1; D=B*B-4*A*Cc; return D,np.array([X,Y,(-B+max(D,0.)**.5)/(2*A)])
@ti.func
def normal(p,P,flat): k=1/(1-flat)**2-1; return (p+k*p.dot(P)*P).normalized()
@ti.func
def lonlat(q,A,B,P): n=q.normalized(); return ti.asin(ti.max(ti.min(n.dot(P),1.),-1.)),ti.atan2(n.dot(B),n.dot(A))
@ti.func
def limb_soft(D,px): return sat(D/(px*2.2)+.5) # 边缘抗锯齿（D 约为 2*(1-r)）
@ti.data_oriented
class Globe:
    """基类。子类实现 shade(X,Y,px,T)，返回 (rgb, 遮挡率)。col 为线性光"""
    def __init__(s,W,H,ss=2): s.W,s.H,s.ss=W,H,ss; s.col=ti.Vector.field(4,ti.f32,(H,W)); s.A,s.B,s.P,s.L,s.F=[ti.Vector.field(3,ti.f32,()) for _ in range(5)]; s.flat=0.; s.tm=ti.field(ti.f32,8)
    def orient(s,pole,W0,sun,fill=(0,0,1.)):
        a,b,p=basis(pole,W0); s.A[None],s.B[None],s.P[None]=a,b,p; u=lambda v:tm.vec3(*(np.asarray(v,float)/np.linalg.norm(v))); s.L[None],s.F[None]=u(sun),u(fill)
    @ti.kernel
    def _draw(s,cx:ti.f32,cy:ti.f32,px:ti.f32,T:ti.f32,rmax:ti.f32):
        n=ti.static(s.ss)
        for y,x in s.col:
            o=v4(0.,0.,0.,0.); X0=(x+.5-cx)*px; Y0=(cy-y-.5)*px
            if X0*X0+Y0*Y0<rmax*rmax:
                for ij in range(n*n):
                    i,j=ij%n,ij//n; c,a=s.shade(X0+((i+.5)/n-.5)*px,Y0+((j+.5)/n-.5)*px,px/n,T); o+=v4(c[0],c[1],c[2],a)/(n*n)
            s.col[y,x]=o
    def draw(s,q,R,T=0.,rmax=1.4): px=q.width/s.W/R; s._draw(q.cx,q.cy,px,T,rmax+3*px); a=s.col.to_numpy(); return a[...,:3],a[...,3]
@ti.data_oriented
class Rock(Globe):
    """有真实影像和高程的岩石、冰质天体。map 为反照率；dem 单位换算成半径；ex 为地形夸张；fill 为行星反照光（地照等）"""
    def __init__(s,W,H,map,dem=None,ss=2,**k): super().__init__(W,H,ss); s.map,s.dem=map,dem; s.k=SimpleNamespace(ex=1.,sun=(1.25,1.18,1.08),fill=(0,0,0),tint=(1,1,1),gam=1.,lo=0.,hi=1.,amb=.0,shadow=22,flatalb=0.,relief=0.); s.k.__dict__.update(k); s.has=dem is not None
    @ti.func
    def h(s,lat,lon,f): return s.dem.get(lat,lon,f)[0]*s.k.ex
    @ti.func
    def terrain(s,p,N,la,lo,px,L):
        """返回扰动后的法线，和太阳方向的地面影子 0..1"""
        c=ti.max(N[2],.12); f=px/ti.sqrt(c); m=6.2831853/s.dem.w0*.9; E=s.P[None].cross(N); E=E/ti.max(E.norm(),1e-4); Nn=N.cross(E); cl=ti.max(ti.cos(la),.02); h0=s.h(la,lo,f)
        e1=ti.max(ti.min(px/ti.max(v2(E[0],E[1]).norm(),.08),px/.12)*.8,m); e2=ti.max(ti.min(px/ti.max(v2(Nn[0],Nn[1]).norm(),.08),px/.12)*.8,m); e=ti.max(px*.9,m)   # 两个方向各按投影后的像素取步长，边缘处才不会出现重影
        se=(s.h(la,lo+e1/cl,f)-s.h(la,lo-e1/cl,f))/(2*e1); sn=(s.h(la+e2,lo,f)-s.h(la-e2,lo,f))/(2*e2); n=(N-E*se-Nn*sn).normalized(); sh=1.
        if ti.static(s.k.shadow>0):
            mu=N.dot(L)
            if mu>-.06 and mu<.55:
                d=e*1.2
                for i in range(s.k.shadow):
                    r=p*(1+h0)+L*d; m=r.norm(); a,b=lonlat(r,s.A[None],s.B[None],s.P[None]); g=(m-1/ti.sqrt(1+(1/(1-s.flat)**2-1)*ti.sin(a)**2)-s.h(a,b,f+d*.03)); sh=ti.min(sh,sat(.5+g/(d*.030+e*.05)*.5)); d*=1.33
        return n,sh
    @ti.func
    def alb(s,la,lo,f):
        m=s.map.get(la,lo,f); a=m
        if ti.static(s.map.c==1): a=v3(m[0],m[0],m[0])
        return ti.pow(ti.max((a-s.k.lo)/(s.k.hi-s.k.lo),.0),v3(s.k.gam,s.k.gam,s.k.gam))*v3(*s.k.tint)
    @ti.func
    def surf(s,X,Y,px,T): # 只算地表，供子类加大气
        D,p=hit(X,Y,s.P[None],s.flat); o=v3(0.,0.,0.); cov=0.; N=v3(0.,0.,1.); la=0.; lo=0.
        if D>-px*2:
            if D<0: p=v3(X,Y,0.).normalized()
            N=normal(p,s.P[None],s.flat); la,lo=lonlat(p,s.A[None],s.B[None],s.P[None]); L=s.L[None]; n=N; sh=1.; c=ti.max(N[2],.12); f=px/ti.sqrt(c)
            if ti.static(s.has): n,sh=s.terrain(p,N,la,lo,px,L)
            a=s.alb(la,lo,f); m0=ti.max(n.dot(L),0.); me=ti.max(n[2],.05); ls=2*m0/(m0+me+.02); d=(m0*.45+ls*m0**.35*.55*.75)*sh*sat(N.dot(L)*30+1.)
            mf=ti.max(n.dot(s.F[None]),0.); fl=(2*mf/(mf+me+.05)*.5+mf*.5); o=a*(d*v3(*s.k.sun)+fl*v3(*s.k.fill)+s.k.amb); cov=limb_soft(D,px); o*=cov
        return o,cov,N,la,lo,D
    @ti.func
    def shade(s,X,Y,px,T): o,c,N,la,lo,D=s.surf(X,Y,px,T); return o,c
