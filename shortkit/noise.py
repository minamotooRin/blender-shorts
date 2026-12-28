"""带限噪声工具：每个倍频单独带限，脊线才会连续锐利，而不是颗粒。"""
import numpy as np, scipy.fft as sf
from numba import njit, prange
def band2(n,k0,seed,w=.35):
    r=np.random.default_rng(seed); k=np.hypot(np.fft.fftfreq(n)[:,None],np.fft.rfftfreq(n)[None])*n
    a=sf.irfft2(sf.rfft2(r.standard_normal((n,n)))*np.exp(-.5*((k-k0)/(k0*w))**2),s=(n,n)); return (a/a.std()).astype(np.float32)
def band3(n,k0,seed,w=.35):
    r=np.random.default_rng(seed); f=np.fft.fftfreq(n)*n; k=np.sqrt(f[:,None,None]**2+f[None,:,None]**2+(np.fft.rfftfreq(n)*n)[None,None]**2)
    a=sf.irfftn(sf.rfftn(r.standard_normal((n,n,n),dtype=np.float32),workers=4)*np.exp(-.5*((k-k0)/(k0*w))**2),s=(n,n,n),workers=4); return (a/a.std()).astype(np.float32)
@njit(parallel=True,fastmath=True,cache=True)
def samp2(T,u,v):
    """三次卷积采样周期贴图；u,v 以整张贴图为 1 个周期"""
    n=T.shape[0]; h,w=u.shape; o=np.empty((h,w),np.float32)
    for i in prange(h):
        for j in range(w):
            x=u[i,j]*n; y=v[i,j]*n; a=np.floor(x); b=np.floor(y); fx=x-a; fy=y-b; a=int(a); b=int(b)
            wx=(-.5*fx+fx*fx-.5*fx**3,1-2.5*fx*fx+1.5*fx**3,.5*fx+2*fx*fx-1.5*fx**3,-.5*fx*fx+.5*fx**3)
            wy=(-.5*fy+fy*fy-.5*fy**3,1-2.5*fy*fy+1.5*fy**3,.5*fy+2*fy*fy-1.5*fy**3,-.5*fy*fy+.5*fy**3)
            s=0.
            for q in range(4):
                r=0.
                for p in range(4): r+=wx[p]*T[(b+q-1)%n,(a+p-1)%n]
                s+=wy[q]*r
            o[i,j]=s
    return o
class Tex:
    def __init__(s,n=1024,k=8,seeds=8): s.t=[band2(n,k,100+i) for i in range(seeds)]; s.k=k
    def __call__(s,u,v,freq=1.,i=0): # freq: 单位长度内的特征数
        f=freq/s.k; u,v=np.asarray(u*f+.137*i,np.float64),np.asarray(v*f+.311*i,np.float64); o=samp2(s.t[i%len(s.t)],np.atleast_2d(u),np.atleast_2d(v)); return o[0] if u.ndim==1 else o
def fbm(T,u,v,f,oct=5,g=.5,lac=2.03,i0=0): return sum(g**o*T(u,v,f*lac**o,i0+o) for o in range(oct))
def ridged(T,u,v,f,oct=5,g=.55,lac=2.07,sharp=2.,i0=0):
    s=0;w=1.;amp=1.;tot=0
    for o in range(oct):
        r=np.clip(1-np.abs(T(u,v,f*lac**o,i0+o))*.9,0,1)**sharp; s=s+amp*w*r; w=np.clip(r*1.6,0,1); tot+=amp; amp*=g
    return s/tot
