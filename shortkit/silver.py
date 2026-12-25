"""银盐体积：第一幕共用的体积渲染器。密度函数直接沿视线求值，细节不受网格限制；只有大范围的遮光烘焙在低分辨率光照网格里。
子类实现 ti.func dens(p, px) → vec2(密度, 沿光方向的法线分量)；lam=0 按薄膜两面受光，lam=1 按圆团块半兰伯特，坐标以画面宽为 1、深度在 ±zh 之间；px 是该处允许的最细尺度，离焦处会变大，离焦就此得到。"""
import numpy as np, taichi as ti
from . import lumen
from .tix import *
@ti.data_oriented
class Silver:
    def __init__(s,W,H,zh=.18,grid=112,steps=None,q=1.):
        s.W,s.H=W,H; s.zh=zh; s.ax=.58; s.ay=.58*H/W+.03; k=grid; s.gn=(k,int(k*s.ay/s.ax),int(k*zh/s.ax)); s.D=ti.field(ti.f32,s.gn); s.Lt=ti.field(ti.f32,s.gn); s.Am=ti.field(ti.f32,s.gn); s.img=ti.Vector.field(4,ti.f32,(H,W)); s.steps=steps or int(np.clip(70+90*W/1920,80,200)*q); s.L=np.array([-.80,.42,.42]); s.L/=np.linalg.norm(s.L)
    @ti.func
    def box(s): return v3(s.ax,s.ay,s.zh)
    @ti.func
    def gs(s,f,p): # 光照网格三线性采样，网格外夹住
        n=v3(s.gn[0],s.gn[1],s.gn[2]); q=(p/s.box()*.5+.5)*n-.5; i=ti.floor(q); w=q-i; I=i.cast(ti.i32); r=0.; m=ti.Vector([s.gn[0]-1,s.gn[1]-1,s.gn[2]-1])
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=(w[0] if a else 1-w[0])*(w[1] if b else 1-w[1])*(w[2] if c else 1-w[2])*f[ti.max(ti.min(I+ti.Vector([a,b,c]),m),0)]
        return r
    @ti.func
    def dens(s,p,px): return v2(0.,0.)
    @ti.func
    def extra(s,p): return 0. # 可选：自身以外的附加亮度
    @ti.kernel
    def bake(s):
        n=v3(s.gn[0],s.gn[1],s.gn[2])
        for I in ti.grouped(s.D): s.D[I]=s.dens(((I.cast(ti.f32)+.5)/n*2-1)*s.box(),2.2*s.ax/n[0])[0]
    @ti.kernel
    def light(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,sig:ti.f32,ms:ti.f32,ra:ti.f32):
        L=v3(lx,ly,lz); n=v3(s.gn[0],s.gn[1],s.gn[2]); h=2*s.ax/n[0]
        for I in ti.grouped(s.Lt):
            p=((I.cast(ti.f32)+.5)/n*2-1)*s.box(); tau=0.; t=h*.8
            for k in range(26):
                q=p+L*t; dt=h*(1+k*.09)
                if ti.abs(q[2])<s.zh and ti.abs(q[1])<s.ay*1.3: tau+=s.gs(s.D,q)*dt
                t+=dt
            tau*=sig; s.Lt[I]=ti.exp(-tau)+ms*ti.exp(-tau*.2); o=0.
            for a,b,c in ti.static(ti.ndrange(3,3,3)):
                if ti.static(not(a==1 and b==1 and c==1)): e=v3(a-1.,b-1.,c-1.); o+=s.gs(s.D,p+e*ra)+.6*s.gs(s.D,p+e*ra*2.2)
            s.Am[I]=ti.exp(-o/26*sig*ra*1.5)
    @ti.kernel
    def march(s,sig:ti.f32,key:ti.f32,amb:ti.f32,rim:ti.f32,zf:ti.f32,coc:ti.f32,fog:ti.f32,lam:ti.f32):
        n=s.steps; dz=2*s.zh/n
        for y,x in s.img:
            p0=v2((x+.5-s.W/2)/s.W,(s.H/2-y-.5)/s.W); j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); T=1.; Cc=0.; Z=0.; A=1e-6
            for k in range(n):
                z=s.zh-(k+j)*dz; p=v3(p0[0],p0[1],z); px=1./s.W+coc*ti.abs(z-zf); d=s.dens(p,px)
                if d[0]>2e-3:
                    a=1-ti.exp(-d[0]*sig*dz); f=ti.abs(d[1]); u=.5+.5*d[1]; sh=(.30+.70*f+rim*u*f*f)*(1-lam)+lam*(.16+1.05*u*u); l=s.gs(s.Lt,p); am=s.gs(s.Am,p); g=ti.exp(-(s.zh-z)*fog) # 越深越暗：隔着介质看
                    e=T*a; Cc+=e*(key*l*sh+amb*am)*g; Z+=e*z; A+=e; T*=1-a
                    if T<.006: break
            s.img[y,x]=v4(Cc,1-T,Z/A,T)
    def render(s,sig=26.,key=2.4,amb=.10,ms=.10,rim=.8,zf=.03,coc=.03,fog=3.,ra=.05,lsig=None,lam=0.):
        s.bake(); s.light(*map(float,s.L),float(lsig or sig),ms,ra); s.march(sig,key,amb,rim,zf,coc,fog,lam); return s.img.to_numpy()
@ti.func
def n3(p,s): # 与 tix.noise3 相同，角点用循环，编译快得多
    i=ti.floor(p); f=p-i; I=i.cast(ti.i32); u=f*f*f*(f*(f*6-15)+10); r=0.
    for m in range(8):
        a=m&1; b=(m>>1)&1; c=m>>2; w=(u[0]*a+(1-u[0])*(1-a))*(u[1]*b+(1-u[1])*(1-b))*(u[2]*c+(1-u[2])*(1-c)); h=ti.cast(hash3(I[0]+a,I[1]+b,I[2]+c,s)&ti.u32(15),ti.i32); x=f[0]-a; y=f[1]-b; z=f[2]-c
        g=ti.select(h<8,x,y); v=ti.select(h<4,y,ti.select((h==12)|(h==14),x,z)); r+=w*(ti.select((h&1)==0,g,-g)+ti.select((h&2)==0,v,-v))
    return r*1.05
@ti.func
def zoomz(q,L,s,flow,lo,hi,Hh,px,cap=1e9):
    """跨数量级噪声（带符号，带离焦限制）：幅度约 -1..1。第 k 个倍频波长 2^k，只在与画面宽可比时出现；cap：波长超过 2^cap 的倍频淡出（物理上有最大尺度时用）"""
    k0=ti.floor(L+lo); n=ti.cast(hi-lo,ti.i32)+1; r=0.; tw=1e-6
    for j in range(n):
        k=k0+j; e=L-k; f=ti.pow(2.,e); w=ss(-hi,-hi+1.6,e)*ss(-lo,-lo-1.6,e)*(1-ss(cap-1.2,cap+.3,k)); a=w*ti.pow(2.,-e*Hh); g=sat(1.7-px*f*3.); tw+=a*a
        if a*g>1e-4:
            K=ti.cast(k,ti.i32); o=v3(rnd2(K,1,s),rnd2(K,2,s),rnd2(K,3,s))*17.3; r+=a*g*n3(turn(q*f,K%97)+o+v3(0.,0.,flow*(1+.35*(K%3))),s+K%4096)
    return r/ti.sqrt(tw)
@ti.func
def zoomw(q,W,L,s,flow,lo,hi,Hh,px,cap=1e9):
    """同 zoomz，但每个倍频按自己的波长被 W 推开：弯曲跟着尺度走，变焦时花纹不会滑动"""
    k0=ti.floor(L+lo); n=ti.cast(hi-lo,ti.i32)+1; r=0.; tw=1e-6
    for j in range(n):
        k=k0+j; e=L-k; f=ti.pow(2.,e); w=ss(-hi,-hi+1.6,e)*ss(-lo,-lo-1.6,e)*(1-ss(cap-1.2,cap+.3,k)); a=w*ti.pow(2.,-e*Hh); g=sat(1.7-px*f*3.); tw+=a*a
        if a*g>1e-4:
            K=ti.cast(k,ti.i32); o=v3(rnd2(K,1,s),rnd2(K,2,s),rnd2(K,3,s))*17.3; r+=a*g*n3(turn(q*f+W,K%97)+o+v3(0.,0.,flow*(1+.35*(K%3))),s+K%4096)
    return r/ti.sqrt(tw)
def silver(c): return np.stack([c*.985,c,c*1.02],-1).astype(np.float32)   # 银盐照片的中性灰，极淡的冷调
@ti.func
def segd(p,a,b): # 点到线段的距离和沿线参数
    d=b-a; k=sat((p-a).dot(d)/ti.max(d.dot(d),1e-9)); return v2((p-a-d*k).norm(),k)
@ti.data_oriented
class Lines(Silver): # 带线段表的体积：S0、S1 为端点，SP 为 (半径, 强度, 芯的亮度, 0)
    def __init__(s,*a,nseg=8,**k): super().__init__(*a,**k); s.n=nseg; s.S0=ti.Vector.field(3,ti.f32,nseg); s.S1=ti.Vector.field(3,ti.f32,nseg); s.SP=ti.Vector.field(4,ti.f32,nseg); s.P=ti.field(ti.f32,12)
    def lines(s,L):
        a=np.zeros((s.n,3),np.float32); b=a.copy(); c=np.zeros((s.n,4),np.float32)
        for i,(p,q,r) in enumerate(L): a[i],b[i],c[i]=p,q,r
        s.S0.from_numpy(a); s.S1.from_numpy(b); s.SP.from_numpy(c)
