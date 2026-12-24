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
