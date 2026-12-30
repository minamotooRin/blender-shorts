"""正交俯视光栅化：把网格画成高度、法线和贴图坐标，供自写着色使用。没有随机采样，所以没有噪点。"""
import numpy as np
from numba import njit
@njit(fastmath=True,cache=True)
def tri(Z,A,P,F,V,W,H,fw,cx,cy):
    """P 顶点(n,3) 世界坐标；V 顶点属性(n,k)；Z 高度缓冲，A 属性缓冲(H,W,k)"""
    k=V.shape[1]; s=W/fw
    for f in range(len(F)):
        a,b,c=F[f,0],F[f,1],F[f,2]; x0=(P[a,0]-cx)*s+W/2-.5; y0=H/2-(P[a,1]-cy)*s-.5; x1=(P[b,0]-cx)*s+W/2-.5; y1=H/2-(P[b,1]-cy)*s-.5; x2=(P[c,0]-cx)*s+W/2-.5; y2=H/2-(P[c,1]-cy)*s-.5
        d=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if abs(d)<1e-9: continue
        i0=max(int(np.floor(min(y0,y1,y2))),0); i1=min(int(np.ceil(max(y0,y1,y2))),H-1); j0=max(int(np.floor(min(x0,x1,x2))),0); j1=min(int(np.ceil(max(x0,x1,x2))),W-1)
        for i in range(i0,i1+1):
            for j in range(j0,j1+1):
                u=((j-x0)*(y2-y0)-(x2-x0)*(i-y0))/d; v=((x1-x0)*(i-y0)-(j-x0)*(y1-y0))/d; w=1-u-v
                if u<-1e-4 or v<-1e-4 or w<-1e-4: continue
                z=w*P[a,2]+u*P[b,2]+v*P[c,2]
                if z>Z[i,j]:
                    Z[i,j]=z
                    for q in range(k): A[i,j,q]=w*V[a,q]+u*V[b,q]+v*V[c,q]
def quads(ny,nx,wrap=False):
    i=np.arange(ny*nx).reshape(ny,nx)
    if wrap: i=np.concatenate([i,i[:,:1]],1)
    a,b,c,d=i[:-1,:-1].ravel(),i[:-1,1:].ravel(),i[1:,1:].ravel(),i[1:,:-1].ravel(); return np.concatenate([np.stack([a,b,c],-1),np.stack([a,c,d],-1)]).astype(np.int32)
class Raster:
    def __init__(s,W,H,fw,k=5,cx=0.,cy=0.): s.W,s.H,s.fw,s.cx,s.cy=W,H,fw,cx,cy; s.Z=np.full((H,W),-1e9,np.float32); s.A=np.zeros((H,W,k),np.float32); s.k=k
    def draw(s,P,F,V): V=np.asarray(V,np.float32); tri(s.Z,s.A,np.asarray(P,np.float32),F,V,s.W,s.H,s.fw,s.cx,s.cy)
class Depth:
    """在显卡上光栅化一整批网格（面的连接关系固定，顶点逐帧变）。每个像素只记最高的那个三角形的编号，属性由着色程序按编号和重心坐标去取。
    同高时取编号小的，与上面逐个画的结果相同。要先初始化 Taichi"""
    def __init__(s,W,H,F):
        import taichi as ti; s.W,s.H=W,H; s.key=ti.field(ti.i64,(H,W)); s.F=ti.Vector.field(3,ti.i32,len(F)); s.F.from_numpy(np.asarray(F,np.int32)); s.go,s.z=_depth()
    def draw(s,P,fw,cx=0.,cy=0.): s.P=np.ascontiguousarray(P,np.float32); s.go(s.key,s.F,s.P,fw,cx,cy); return s
    def height(s): o=np.empty((s.H,s.W),np.float32); s.z(s.key,o); return o
_D=[]
def _depth():
    if _D: return _D[0]
    import taichi as ti; A2=ti.types.ndarray(dtype=ti.f32,ndim=2); T=ti.template(); f8=ti.f64
    @ti.kernel
    def go(key:T,F:T,P:A2,fw:f8,cx:f8,cy:f8):
        H,W=key.shape; s=W/fw
        for i,j in key: key[i,j]=ti.i64(-(2**63-1))
        for f in F:
            t=F[f]; a,b,c=t[0],t[1],t[2]; x0=(P[a,0]-cx)*s+W*.5-.5; y0=H*.5-(P[a,1]-cy)*s-.5; x1=(P[b,0]-cx)*s+W*.5-.5; y1=H*.5-(P[b,1]-cy)*s-.5; x2=(P[c,0]-cx)*s+W*.5-.5; y2=H*.5-(P[c,1]-cy)*s-.5; d=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
            if ti.abs(d)>=1e-9:
                i0=ti.max(ti.cast(ti.floor(ti.min(y0,y1,y2)),ti.i32),0); i1=ti.min(ti.cast(ti.ceil(ti.max(y0,y1,y2)),ti.i32),H-1); j0=ti.max(ti.cast(ti.floor(ti.min(x0,x1,x2)),ti.i32),0); j1=ti.min(ti.cast(ti.ceil(ti.max(x0,x1,x2)),ti.i32),W-1)
                for i in range(i0,i1+1):
                    for j in range(j0,j1+1):
                        u=((j-x0)*(y2-y0)-(x2-x0)*(i-y0))/d; v=((x1-x0)*(i-y0)-(j-x0)*(y1-y0))/d; w=1-u-v
                        if u>=-1e-4 and v>=-1e-4 and w>=-1e-4:
                            z=ti.bit_cast(ti.cast(w*P[a,2]+u*P[b,2]+v*P[c,2],ti.f32),ti.i32); z=z if z>=0 else z^0x7fffffff; ti.atomic_max(key[i,j],(ti.cast(z,ti.i64)<<32)|ti.cast(0x7fffffff-f,ti.i64))      # 高度的二进制按大小排好序放在高位，编号放在低位
    @ti.kernel
    def z(key:T,o:A2):
        for i,j in key: o[i,j]=height(key[i,j])
    return _D.append((go,z)) or _D[0]
def _funcs():
    import taichi as ti
    @ti.func
    def height(k): # 从 key 取回高度；没有画到的地方是 -1e9
        z=ti.cast(k>>32,ti.i32); z=z if z>=0 else z^0x7fffffff; return ti.bit_cast(z,ti.f32) if k>ti.i64(-(2**63-1)) else ti.cast(-1e9,ti.f32)
    @ti.func
    def bary(k,F:ti.template(),P:ti.template(),i,j,W,H,fw): # 这个像素落在哪个三角形上：三个顶点的编号和各自的权重
        t=F[0x7fffffff-ti.cast(k&0x7fffffff,ti.i32)]; a,b,c=t[0],t[1],t[2]; s=ti.cast(W,ti.f64)/fw; ax,ay,bx,by,cx,cy=[ti.cast(v,ti.f64)*s for v in (P[a,0],P[a,1],P[b,0],P[b,1],P[c,0],P[c,1])]; X=j-W*.5+.5-ax; Y=H*.5-i-.5-ay
        bx-=ax; by-=ay; cx-=ax; cy-=ay; d=bx*cy-cx*by; u=(X*cy-cx*Y)/d; v=(bx*Y-X*by)/d; return t,ti.Vector([ti.cast(1-u-v,ti.f32),ti.cast(u,ti.f32),ti.cast(v,ti.f32)])
    return height,bary
try: height,bary=_funcs()
except ImportError: pass
