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
def samp2(T,u,v,f,pu,pv):
    """三次卷积采样周期贴图：u·f+pu、v·f+pv 以整张贴图为 1 个周期。贴图边长须是 2 的幂"""
    n=T.shape[0]; m=n-1; h,w=u.shape; o=np.empty((h,w),np.float32)
    for i in prange(h):
        for j in range(w):
            x=(u[i,j]*f+pu)*n; y=(v[i,j]*f+pv)*n; a=np.floor(x); b=np.floor(y); g=x-a; q=y-b; a=int(a); b=int(b)
            x0=g*(-.5+g*(1-.5*g)); x1=1+g*g*(1.5*g-2.5); x2=g*(.5+g*(2-1.5*g)); x3=g*g*(.5*g-.5)
            y0=q*(-.5+q*(1-.5*q)); y1=1+q*q*(1.5*q-2.5); y2=q*(.5+q*(2-1.5*q)); y3=q*q*(.5*q-.5)
            a0=(a-1)&m; a1=a&m; a2=(a+1)&m; a3=(a+2)&m; A=T[(b-1)&m]; B=T[b&m]; C=T[(b+1)&m]; D=T[(b+2)&m]
            o[i,j]=y0*(x0*A[a0]+x1*A[a1]+x2*A[a2]+x3*A[a3])+y1*(x0*B[a0]+x1*B[a1]+x2*B[a2]+x3*B[a3])+y2*(x0*C[a0]+x1*C[a1]+x2*C[a2]+x3*C[a3])+y3*(x0*D[a0]+x1*D[a1]+x2*D[a2]+x3*D[a3])
    return o
F2=lambda a:np.ascontiguousarray(np.atleast_2d(a),np.float32 if np.asarray(a).dtype==np.float32 else np.float64)
class Tex:
    def __init__(s,n=1024,k=8,seeds=8): s.t=np.stack([band2(n,k,100+i) for i in range(seeds)]); s.k=k
    def __call__(s,u,v,freq=1.,i=0): # freq: 单位长度内的特征数
        f=freq/s.k; o=samp2(s.t[i%len(s.t)],F2(u),F2(v),f,.137*i,.311*i); return o[0] if np.ndim(u)==1 else o
def fbm(T,u,v,f,oct=5,g=.5,lac=2.03,i0=0): return sum(g**o*T(u,v,f*lac**o,i0+o) for o in range(oct))
def ridged(T,u,v,f,oct=5,g=.55,lac=2.07,sharp=2.,i0=0):
    s=0;w=1.;amp=1.;tot=0
    for o in range(oct):
        r=np.clip(1-np.abs(T(u,v,f*lac**o,i0+o))*.9,0,1)**sharp; s=s+amp*w*r; w=np.clip(r*1.6,0,1); tot+=amp; amp*=g
    return s/tot
