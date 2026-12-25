"""Taichi 着色函数库：噪声、细胞噪声、平滑函数、贴图采样、模糊。同一份代码在 CPU 和显卡上得到同样的画面。
坐标一律先换算到 1 附近再传进来（f32 精度）；跨很多数量级的镜头用 zoom3：每个倍频只在它的波长和画面宽度可比时才出现。"""
import numpy as np, taichi as ti, taichi.math as tm
v2,v3,v4=tm.vec2,tm.vec3,tm.vec4
@ti.func
def sat(x): return ti.min(ti.max(x,0.),1.)
@ti.func
def ss(a,b,x): t=sat((x-a)/(b-a)); return t*t*(3-2*t)
@ti.func
def mix(a,b,t): return a+(b-a)*t
@ti.func
def rot2(p,a): c,s=ti.cos(a),ti.sin(a); return v2(c*p[0]-s*p[1],s*p[0]+c*p[1])
# ---------- 整数散列 ----------
@ti.func
def _h(n): # n: u32
    n=(n^(n>>16))*ti.u32(0x45d9f3b); n=(n^(n>>16))*ti.u32(0x45d9f3b); return n^(n>>16)
@ti.func
def hash2(i,j,s): return _h(ti.cast(i,ti.u32)*ti.u32(73856093)^_h(ti.cast(j,ti.u32)*ti.u32(19349663)^ti.cast(s,ti.u32)*ti.u32(83492791)))
@ti.func
def hash3(i,j,k,s): return hash2(i,j,ti.cast(hash2(k,s,7),ti.i32))
@ti.func
def u01(h): return ti.cast(h&ti.u32(0xffffff),ti.f32)/16777216.
@ti.func
def rnd2(i,j,s): return u01(hash2(i,j,s))
@ti.func
def rnd3(i,j,k,s): return u01(hash3(i,j,k,s))
# ---------- 梯度噪声，输出约 -1..1 ----------
@ti.func
def _g3(h,x,y,z): # 12 个棱方向
    a=ti.cast(h&ti.u32(15),ti.i32); u=x if a<8 else y; v=y if a<4 else (x if a==12 or a==14 else z); return (u if (a&1)==0 else -u)+(v if (a&2)==0 else -v)
@ti.func
def noise3(p,s):
    i=ti.floor(p); f=p-i; I=i.cast(ti.i32); u=f*f*f*(f*(f*6-15)+10); r=0.
    for a,b,c in ti.static(ti.ndrange(2,2,2)):
        w=(u[0] if a else 1-u[0])*(u[1] if b else 1-u[1])*(u[2] if c else 1-u[2]); r+=w*_g3(hash3(I[0]+a,I[1]+b,I[2]+c,s),f[0]-a,f[1]-b,f[2]-c)
    return r*1.05
@ti.func
def noise2(p,s):
    i=ti.floor(p); f=p-i; I=i.cast(ti.i32); u=f*f*f*(f*(f*6-15)+10); r=0.
    for a,b in ti.static(ti.ndrange(2,2)):
        th=6.2831853*rnd2(I[0]+a,I[1]+b,s); w=(u[0] if a else 1-u[0])*(u[1] if b else 1-u[1]); r+=w*(ti.cos(th)*(f[0]-a)+ti.sin(th)*(f[1]-b))
    return r*1.55
@ti.func
def turn(p,o): # 逐倍频旋转，避免格点方向重合
    a=o*2.399963; c,s=ti.cos(a),ti.sin(a); q=v3(c*p[0]-s*p[1],s*p[0]+c*p[1],p[2]); return v3(q[0],.8*q[1]-.6*q[2],.6*q[1]+.8*q[2])
@ti.func
def fbm3(p,s,n,g=.5,lac=2.03):
    r=0.; a=1.; f=1.
    for o in range(n): r+=a*noise3(turn(p*f,o)+ti.cast(o,ti.f32)*v3(7.13,3.71,5.17),s+o); a*=g; f*=lac
    return r
@ti.func
def fbm2(p,s,n,g=.5,lac=2.03):
    r=0.; a=1.; f=1.
    for o in range(n): r+=a*noise2(rot2(p*f,o*2.4)+ti.cast(o,ti.f32)*v2(7.13,3.71),s+o); a*=g; f*=lac
    return r
@ti.func
def ridge3(p,s,n,g=.5,lac=2.07): # 0..1，脊线锐利
    r=0.; a=1.; f=1.; w=1.; t=0.
    for o in range(n): v=1-ti.abs(noise3(turn(p*f,o)+ti.cast(o,ti.f32)*v3(3.13,9.71,1.17),s+o))*1.6; v=ti.max(v,0.); v*=v; r+=a*w*v; w=sat(v*1.7); t+=a; a*=g; f*=lac
    return r/t
@ti.func
def ridge2(p,s,n,g=.5,lac=2.07):
    r=0.; a=1.; f=1.; w=1.; t=0.
    for o in range(n): v=1-ti.abs(noise2(rot2(p*f,o*2.4)+ti.cast(o,ti.f32)*v2(3.13,9.71),s+o))*1.6; v=ti.max(v,0.); v*=v; r+=a*w*v; w=sat(v*1.7); t+=a; a*=g; f*=lac
    return r/t
@ti.func
def fbm2l(p,s,px,n,g=.5,lac=2.03):
    """带细节限制的分形噪声：px 是 p 坐标里一个像素的大小，比两个像素还细的倍频自动淡出，推拉时不闪烁"""
    r=0.; a=1.; f=1.
    for o in range(n):
        w=sat(1.6-px*f*3.2)
        if w<=0.: break
        r+=a*w*noise2(rot2(p*f,o*2.4)+ti.cast(o,ti.f32)*v2(7.13,3.71),s+o); a*=g; f*=lac
    return r
@ti.func
def fbm3l(p,s,px,n,g=.5,lac=2.03):
    r=0.; a=1.; f=1.
    for o in range(n):
        w=sat(1.6-px*f*3.2)
        if w<=0.: break
        r+=a*w*noise3(turn(p*f,o)+ti.cast(o,ti.f32)*v3(7.13,3.71,5.17),s+o); a*=g; f*=lac
    return r
# ---------- 细胞噪声 ----------
@ti.func
def worley2(p,s,jit=1.):
    """返回 (F1, F2, 最近点编号 0..1, 0) 与指向最近点的向量"""
    i=ti.floor(p); I=i.cast(ti.i32); a=9.; b=9.; h=0.; d=v2(0.,0.)
    for y,x in ti.static(ti.ndrange((-1,2),(-1,2))):
        q=i+v2(x,y)+.5+(v2(rnd2(I[0]+x,I[1]+y,s),rnd2(I[0]+x,I[1]+y,s+1))-.5)*jit-p; e=q.norm()
        if e<a: b=a; a=e; h=rnd2(I[0]+x,I[1]+y,s+2); d=q
        elif e<b: b=e
    return v4(a,b,h,0.),d
@ti.func
def worley3(p,s,jit=1.):
    i=ti.floor(p); I=i.cast(ti.i32); a=9.; b=9.; h=0.
    for z,y,x in ti.static(ti.ndrange((-1,2),(-1,2),(-1,2))):
        q=i+v3(x,y,z)+.5+(v3(rnd3(I[0]+x,I[1]+y,I[2]+z,s),rnd3(I[0]+x,I[1]+y,I[2]+z,s+1),rnd3(I[0]+x,I[1]+y,I[2]+z,s+3))-.5)*jit-p; e=q.norm()
        if e<a: b=a; a=e; h=rnd3(I[0]+x,I[1]+y,I[2]+z,s+2)
        elif e<b: b=e
    return v3(a,b,h)
# ---------- 跨数量级的噪声 ----------
@ti.func
def zoom3(q,L,s,flow,lo,hi,H):
    """q: 以画面宽为 1 的坐标；L: log2(画面宽)。第 k 个倍频的波长是 2^k，只有波长在画面宽的 2^lo 到 2^hi 之间才参与，两端平滑进出。
    flow: 每个倍频沿第三维流动的量；H: 幅度随波长的指数。返回 (带符号的和, 脊线和)"""
    k0=ti.floor(L+lo); n=ti.cast(hi-lo,ti.i32)+2; r=0.; g=0.; tw=1e-6
    for j in range(n):
        k=k0+j; e=L-k; w=ss(-hi-.0,-hi+1.6,e)*ss(-lo+.0,-lo-1.6,e); a=w*ti.pow(2.,-e*H); K=ti.cast(k,ti.i32); f=ti.pow(2.,e)
        o=v3(rnd2(K,1,s),rnd2(K,2,s),rnd2(K,3,s))*17.3; m=noise3(turn(q*f,K%97)+o+v3(0.,0.,flow*(1+.35*(K%3))),s+K%4096); r+=a*m; v=ti.max(1-ti.abs(m)*1.7,0.); g+=a*v*v; tw+=a
    return v2(r/ti.sqrt(tw),g/tw)
# ---------- 贴图 ----------
@ti.func
def tex2(f,u,v): # 双线性；u 方向循环（经度），v 方向夹住
    h,w=f.shape[0],f.shape[1]; x=u*w-.5; y=v*h-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); i0=((I%w)+w)%w; i1=(((I+1)%w)+w)%w; j0=ti.max(ti.min(J,h-1),0); j1=ti.max(ti.min(J+1,h-1),0)
    return (f[j0,i0]*(1-a)+f[j0,i1]*a)*(1-b)+(f[j1,i0]*(1-a)+f[j1,i1]*a)*b
@ti.func
def tex2c(f,u,v): # 双线性；两个方向都夹住
    h,w=f.shape[0],f.shape[1]; x=u*w-.5; y=v*h-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); i0=ti.max(ti.min(I,w-1),0); i1=ti.max(ti.min(I+1,w-1),0); j0=ti.max(ti.min(J,h-1),0); j1=ti.max(ti.min(J+1,h-1),0)
    return (f[j0,i0]*(1-a)+f[j0,i1]*a)*(1-b)+(f[j1,i0]*(1-a)+f[j1,i1]*a)*b
def field(a,vec=False): # numpy 数组放进显存
    a=np.asarray(a,np.float32); f=ti.Vector.field(a.shape[-1],ti.f32,a.shape[:-1]) if vec else ti.field(ti.f32,a.shape); f.from_numpy(a); return f
