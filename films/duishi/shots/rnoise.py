"""tix.py 里噪声函数的“真函数”版本：结果逐位相同，但编译时不展开，着色器编译从几分钟降到几秒。在 from shortkit.tix import * 之后导入即可覆盖同名函数。"""
import taichi as ti, taichi.math as tm; import shortkit.tix as X
V2,V3=tm.vec2,tm.vec3
@ti.real_func
def _n3(p:V3,s:ti.i32)->ti.f32: return X.noise3(p,s)
@ti.real_func
def _n2(p:V2,s:ti.i32)->ti.f32: return X.noise2(p,s)
@ti.func
def noise3(p,s): return _n3(p,s)
@ti.func
def noise2(p,s): return _n2(p,s)
@ti.real_func
def _f3(p:V3,s:ti.i32,px:ti.f32,n:ti.i32,g:ti.f32,lac:ti.f32)->ti.f32:
    r=0.; a=1.; f=1.
    for o in range(n):
        w=X.sat(1.6-px*f*3.2)
        if w<=0.: break
        r+=a*w*_n3(X.turn(p*f,o)+ti.cast(o,ti.f32)*V3(7.13,3.71,5.17),s+o); a*=g; f*=lac
    return r
@ti.real_func
def _f2(p:V2,s:ti.i32,px:ti.f32,n:ti.i32,g:ti.f32,lac:ti.f32)->ti.f32:
    r=0.; a=1.; f=1.
    for o in range(n):
        w=X.sat(1.6-px*f*3.2)
        if w<=0.: break
        r+=a*w*_n2(X.rot2(p*f,o*2.4)+ti.cast(o,ti.f32)*V2(7.13,3.71),s+o); a*=g; f*=lac
    return r
@ti.real_func
def _r3(p:V3,s:ti.i32,n:ti.i32,g:ti.f32,lac:ti.f32)->ti.f32:
    r=0.; a=1.; f=1.; w=1.; t=0.
    for o in range(n): v=1-ti.abs(_n3(X.turn(p*f,o)+ti.cast(o,ti.f32)*V3(3.13,9.71,1.17),s+o))*1.6; v=ti.max(v,0.); v*=v; r+=a*w*v; w=X.sat(v*1.7); t+=a; a*=g; f*=lac
    return r/t
@ti.real_func
def _r2(p:V2,s:ti.i32,n:ti.i32,g:ti.f32,lac:ti.f32)->ti.f32:
    r=0.; a=1.; f=1.; w=1.; t=0.
    for o in range(n): v=1-ti.abs(_n2(X.rot2(p*f,o*2.4)+ti.cast(o,ti.f32)*V2(3.13,9.71),s+o))*1.6; v=ti.max(v,0.); v*=v; r+=a*w*v; w=X.sat(v*1.7); t+=a; a*=g; f*=lac
    return r/t
@ti.func
def fbm3(p,s,n,g=.5,lac=2.03): return _f3(p,s,0.,n,g,lac)
@ti.func
def fbm2(p,s,n,g=.5,lac=2.03): return _f2(p,s,0.,n,g,lac)
@ti.func
def fbm3l(p,s,px,n,g=.5,lac=2.03): return _f3(p,s,px,n,g,lac)
@ti.func
def fbm2l(p,s,px,n,g=.5,lac=2.03): return _f2(p,s,px,n,g,lac)
@ti.func
def ridge3(p,s,n,g=.5,lac=2.07): return _r3(p,s,n,g,lac)
@ti.func
def ridge2(p,s,n,g=.5,lac=2.07): return _r2(p,s,n,g,lac)
@ti.real_func
def _r(i:ti.i32,j:ti.i32,k:ti.i32,s:ti.i32)->ti.f32: return X.rnd3(i,j,k,s)
@ti.func
def worley3(p,s,jit=1.): # 动态循环，编译快；向量返回值的真函数在处理器后端会崩溃，所以这里保持内联
    i=ti.floor(p); I=i.cast(ti.i32); a=9.; b=9.; h=0.
    for q in range(27):
        x,y,z=q%3-1,(q//3)%3-1,q//9-1; e=(i+V3(x,y,z)+.5+(V3(_r(I[0]+x,I[1]+y,I[2]+z,s),_r(I[0]+x,I[1]+y,I[2]+z,s+1),_r(I[0]+x,I[1]+y,I[2]+z,s+3))-.5)*jit-p).norm()
        if e<a: b=a; a=e; h=_r(I[0]+x,I[1]+y,I[2]+z,s+2)
        elif e<b: b=e
    return V3(a,b,h)
@ti.func
def worley2(p,s,jit=1.):
    i=ti.floor(p); I=i.cast(ti.i32); a=9.; b=9.; h=0.; d=V2(0.,0.)
    for q in range(9):
        x,y=q%3-1,q//3-1; w=i+V2(x,y)+.5+(V2(X.rnd2(I[0]+x,I[1]+y,s),X.rnd2(I[0]+x,I[1]+y,s+1))-.5)*jit-p; e=w.norm()
        if e<a: b=a; a=e; h=X.rnd2(I[0]+x,I[1]+y,s+2); d=w
        elif e<b: b=e
    return tm.vec4(a,b,h,0.),d
@ti.real_func
def _r2l(p:V2,s:ti.i32,px:ti.f32,n:ti.i32,g:ti.f32,lac:ti.f32)->ti.f32:
    r=0.; a=1.; f=1.; w=1.; t=0.
    for o in range(n):
        k=X.sat(1.6-px*f*3.2); v=.42
        if k>0.: v=1-ti.abs(_n2(X.rot2(p*f,o*2.4)+ti.cast(o,ti.f32)*V2(3.13,9.71),s+o))*1.6; v=ti.max(v,0.); v=.42+(v*v-.42)*k
        r+=a*w*v; w=X.sat(v*1.7); t+=a; a*=g; f*=lac
    return r/t
@ti.func
def ridge2l(p,s,px,n,g=.5,lac=2.07): # 带细节限制：比像素还细的倍频收敛到平均值，推拉时不闪烁
    return _r2l(p,s,px,n,g,lac)
