"""Lumen：自写的体积渲染器（Taichi）。同一份代码在 CPU、CUDA、Vulkan、Metal 上都能跑。
思路：先把侧光在介质里的透射率烘焙成一张三维光照网格，再沿视线一次积分。没有随机弹射，所以没有噪点，帧间稳定。
平行投影：与片中视场小于 1° 的所有尺度一致。"""
import numpy as np, time, os
import taichi as ti
_on=[]
def init(gpu=None): # 一个进程只初始化一次：Taichi 再次初始化会清空已有的数据，几个镜头共用渲染器时就会出错
    if _on: return
    _on.append(1)
    if gpu is None: gpu=os.environ.get('SHORTS_GPU','auto')
    ti.init(arch=ti.cpu if gpu in ('0','cpu') else ti.gpu if gpu!='auto' else ti.gpu,default_fp=ti.f32,log_level=ti.ERROR,offline_cache=True)
@ti.data_oriented
class Volume:
    def __init__(s,shape,size,W,H):
        s.nx,s.ny,s.nz=shape; s.size=ti.Vector(size); s.W,s.H=W,H
        s.d=ti.field(ti.f32,shape); s.hs=tuple(max(v//2,1) for v in shape); s.l=ti.field(ti.f32,s.hs); s.a=ti.field(ti.f32,s.hs); s.h=ti.field(ti.f32,s.hs); s.img=ti.Vector.field(4,ti.f32,(H,W))
    def load(s,arr): s.d.from_numpy(np.asarray(arr,np.float32))
    @ti.func
    def samp(s,f,p): # p: 世界坐标
        n=ti.Vector([f.shape[0],f.shape[1],f.shape[2]]); q=(p/s.size+.5)*n-.5; r=0.
        i=ti.floor(q).cast(int); w=q-i; inside=True
        for k in range(3): 
            if q[k]<-1 or q[k]>n[k]: inside=False
        if inside:
            for dx,dy,dz in ti.static(ti.ndrange(2,2,2)):
                a=ti.max(ti.min(i+ti.Vector([dx,dy,dz]),n-1),0); r+=(w[0] if dx else 1-w[0])*(w[1] if dy else 1-w[1])*(w[2] if dz else 1-w[2])*f[a]
        return r
    @ti.kernel
    def light(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,sigma:ti.f32,step:ti.f32,n:ti.i32,spread:ti.f32,ms:ti.f32):
        L=ti.Vector([lx,ly,lz]).normalized(); c=s.size/ti.Vector([s.hs[0],s.hs[1],s.hs[2]])
        for I in ti.grouped(s.h):
            v=0.
            for dx,dy,dz in ti.static(ti.ndrange(2,2,2)): v+=s.d[ti.min(I*2+ti.Vector([dx,dy,dz]),ti.Vector([s.nx-1,s.ny-1,s.nz-1]))]
            s.h[I]=v/8
        for I in ti.grouped(s.l):
            p=(I.cast(float)+.5)*c-s.size/2; tau=0.; t=step*.5
            for k in range(n): tau+=s.samp(s.h,p+L*t)*step*(1+k*spread); t+=step*(1+k*spread)
            tau*=sigma; s.l[I]=ti.exp(-tau)+ms*ti.exp(-tau*.22) # 后一项近似多次散射
    @ti.kernel
    def ambient(s,sigma:ti.f32,r:ti.f32):
        c=s.size/ti.Vector([s.hs[0],s.hs[1],s.hs[2]])
        for I in ti.grouped(s.a):
            p=(I.cast(float)+.5)*c-s.size/2; o=0.
            for a,b,e in ti.static(ti.ndrange(3,3,3)):
                if ti.static(not(a==1 and b==1 and e==1)): o+=s.samp(s.h,p+ti.Vector([a-1.,b-1.,e-1.])*r)
            s.a[I]=ti.exp(-o/26*sigma*r*2.2)
    @ti.kernel
    def render(s,fw:ti.f32,sigma:ti.f32,albedo:ti.f32,step:ti.f32,key:ti.f32,amb:ti.f32,g:ti.f32,cx:ti.f32,cy:ti.f32,edge:ti.f32):
        fh=fw*s.H/s.W; n=int(s.size[2]/step)
        for y,x in s.img:
            px=(x+.5)/s.W*fw-fw/2+cx; py=fh/2-(y+.5)/s.H*fh+cy; j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y))
            T=1.; C=0.; Zm=0.; Wm=1e-6
            for k in range(n):
                p=ti.Vector([px,py,s.size[2]/2-(k+j)*step]); d=s.samp(s.d,p)
                if d>1e-3:
                    dt=d*sigma*step; a=1-ti.exp(-dt); L=s.samp(s.l,p); A=s.samp(s.a,p)
                    pw=1-edge*ti.exp(-d*2.) # 边缘薄处略暗，保留体积感
                    C+=T*a*albedo*(key*L*pw+amb*A); Wm+=T*a; Zm+=T*a*p[2]; T*=1-a
                    if T<.004: break
            s.img[y,x]=ti.Vector([C,1-T,Zm/Wm,T])
def write_exr(path,a):
    """半精度、无损。新版 OpenEXR（3.4 起）有 HTJ2K，写得比 ZIP 快一倍，文件还小一点；没有就照旧用 ZIP"""
    import OpenEXR; a=np.ascontiguousarray(a,np.float16) if np.max(a)<6e4 else np.ascontiguousarray(a,np.float32); c=getattr(OpenEXR,'HTJ2K256_COMPRESSION',OpenEXR.ZIP_COMPRESSION)
    OpenEXR.File({'compression':c,'type':OpenEXR.scanlineimage},{'RGB':a}).write(path)
