"""可平铺的三维噪声贴图：烘一次，之后一次三线性查表顶替五个倍频的梯度噪声，体积渲染的细节因此便宜一个量级。
通道 0 是脊状噪声（0..1，脊线锐利），通道 1 是分形噪声（约 -1..1）。查表坐标以基波波长为单位，每 P 个波长重复一次；使用时把坐标转个角度，重复就看不出来。"""
import taichi as ti
from shortkit.tix import *; from shortkit.tix import _g3
@ti.data_oriented
class Tex3:
    def __init__(s,N=192,P=4,seed=71,gr=.58,gf=.55,octs=5): s.N,s.P=N,P; s.f=ti.Vector.field(2,ti.f32,(N,N,N)); s._bake(seed,gr,gf,octs)
    @ti.func
    def _n(s,p,per,sd):
        i=ti.floor(p); f=p-i; I=i.cast(ti.i32); u=f*f*f*(f*(f*6-15)+10); r=0.
        for c in range(8):
            a,b,d=c&1,(c>>1)&1,c>>2; w=(u[0] if a==1 else 1-u[0])*(u[1] if b==1 else 1-u[1])*(u[2] if d==1 else 1-u[2]); r+=w*_g3(hash3((I[0]+a)%per,(I[1]+b)%per,(I[2]+d)%per,sd),f[0]-a,f[1]-b,f[2]-d)
        return r*1.05
    @ti.kernel
    def _bake(s,seed:ti.i32,gr:ti.f32,gf:ti.f32,octs:ti.i32):
        for x,y,z in s.f:
            p=v3(x,y,z)*(s.P/s.N); r=0.; a=1.; w=1.; t=0.; q=0.; b=1.; f=1.; per=s.P
            for o in range(octs):
                n=s._n(p*f+(o+1)*v3(.37,.61,.23),per,seed+o); v=ti.max(1-ti.abs(n)*1.6,0.); v*=v; r+=a*w*v; w=sat(v*1.7); t+=a; a*=gr; q+=b*n; b*=gf; f*=2; per*=2
            s.f[x,y,z]=v2(r/t,q)
    @ti.func
    def at(s,p):
        x=p*(s.N/s.P); i=ti.floor(x); w=x-i; I=i.cast(ti.i32)%s.N; J=(I+1)%s.N
        a=mix(s.f[I[0],I[1],I[2]],s.f[I[0],I[1],J[2]],w[2]); b=mix(s.f[I[0],J[1],I[2]],s.f[I[0],J[1],J[2]],w[2]); c=mix(s.f[J[0],I[1],I[2]],s.f[J[0],I[1],J[2]],w[2]); d=mix(s.f[J[0],J[1],I[2]],s.f[J[0],J[1],J[2]],w[2]); return mix(mix(a,b,w[1]),mix(c,d,w[1]),w[0])
