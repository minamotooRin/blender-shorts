"""镜头永远不动，所以镜头看出去的天空可以按距离分层烘焙，对任何焦距都严格成立。
把周期性的宇宙网密度场切成若干同心薄壳贴图（等距鱼眼）。
用法 python skybake.py 贴图边长 输出.npz"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, sys, os, time
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation as Rot
from shortkit.paths import cache
C=str(cache('duishi'))
def prep(path):
    g=np.load(path).astype(np.float32); a=gaussian_filter(g,.7,mode='wrap'); b=gaussian_filter(g,2.2,mode='wrap'); w=np.clip((b-.35)/1.2,0,1); d=a*w+b*(1-w)
    m=[d]
    for _ in range(4): q=m[-1]; m.append(q.reshape(q.shape[0]//2,2,q.shape[1]//2,2,q.shape[2]//2,2).mean((1,3,5)))
    return m
@njit(fastmath=True,inline='always')
def tri(g,x,y,z):
    n=g.shape[0]; x=x*n-.5;y=y*n-.5;z=z*n-.5; a=np.floor(x);b=np.floor(y);c=np.floor(z); fx=x-a;fy=y-b;fz=z-c
    i=int(a)%n;j=int(b)%n;k=int(c)%n; i1=(i+1)%n;j1=(j+1)%n;k1=(k+1)%n
    return ((g[i,j,k]*(1-fz)+g[i,j,k1]*fz)*(1-fy)+(g[i,j1,k]*(1-fz)+g[i,j1,k1]*fz)*fy)*(1-fx)+((g[i1,j,k]*(1-fz)+g[i1,j,k1]*fz)*(1-fy)+(g[i1,j1,k]*(1-fz)+g[i1,j1,k1]*fz)*fy)*fx
@njit(parallel=True,fastmath=True)
def slab(m0,m1,m2,m3,m4,n,fov,M,off,L,R,d0,d1,ns):
    """薄层：两个距离之间的平均密度(以宇宙平均为 1)。薄层才能保住纤维的反差。"""
    o=np.zeros((n,n),np.float32); cell=L/m0.shape[0]; h=(d1-d0)/ns; pix=fov/n
    for i in prange(n):
        for j in range(n):
            u=(j+.5)/n*2-1; v=1-(i+.5)/n*2; r=np.sqrt(u*u+v*v); th=r*fov/2
            if th>=np.pi/2: continue
            s=np.sin(th)/max(r,1e-9); dx,dy,dz=u*s,v*s,-np.cos(th); far=2*R*np.cos(th)
            a=dx*M[0,0]+dy*M[1,0]+dz*M[2,0]; b=dx*M[0,1]+dy*M[1,1]+dz*M[2,1]; c=dx*M[0,2]+dy*M[1,2]+dz*M[2,2]; e=0.; jit=((i*7919+j*104729)%1013)/1013.
            for q in range(ns):
                t=d0+(q+jit)*h
                if t>far: break
                lod=np.log2(max(t*pix/cell,1.)); x=off[0]+t*a/L;y=off[1]+t*b/L;z=off[2]+t*c/L; k=int(lod); f=lod-k
                if k>=4: g=tri(m4,x,y,z)
                else:
                    A=m0 if k==0 else m1 if k==1 else m2 if k==2 else m3; B=m1 if k==0 else m2 if k==1 else m3 if k==2 else m4
                    g=tri(A,x,y,z)*(1-f)+tri(B,x,y,z)*f
                e+=g
            o[i,j]=e/ns
    return o
if __name__=='__main__':
    n=int(sys.argv[1]); OUT=sys.argv[2]; R=13890.; t0=time.time(); near,far=prep(C+'/web230_grid.npy'),prep(C+'/web500_grid.npy')
    M=Rot.from_euler('xyz',[float(v) for v in os.environ.get('ROT','.61,1.03,.37').split(',')]).as_matrix(); off=np.array([float(v) for v in os.environ.get('OFF','.13,.41,.27').split(',')])
    D=np.array([float(v) for v in os.environ.get('DIST','55,100,180,320,560,1000,1800,3300,6000,11000').split(',')]); out=[]
    for d in D:
        T_=float(np.clip(.20*d,14,38)); g,L=(near,230.) if d<450 else (far,500.); out.append(slab(*g,n,np.pi,M,off,L,R,d-T_/2,d+T_/2,int(T_/(L/384)*1.3)+4))
    np.savez(OUT,slabs=np.array(out,np.float32),dist=D); print('bake',round(time.time()-t0),'s')
