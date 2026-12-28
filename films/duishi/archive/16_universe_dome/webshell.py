"""把引力模拟的粒子直接投到天球薄壳上（等距鱼眼 180°）。密处点得细、疏处抹得柔，纤维和节点才有锐利的细节。
用法 python webshell.py 贴图边长 输出.npz    环境变量 DIST=各壳距离Mpc TH=各壳厚度Mpc"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3))]
import numpy as np, time
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation as Rot
from shortkit.paths import cache
@njit(parallel=True,fastmath=True)
def shell(pos,cls,nc,L,off,M,n,d0,d1,nt):
    g=np.zeros((nt,nc,n,n),np.float32); N=len(pos); K=int(np.ceil(d1/L))+1
    for t in prange(nt):
        for i in range(N*t//nt,N*(t+1)//nt):
            x0=pos[i,0]-off[0];y0=pos[i,1]-off[1];z0=pos[i,2]-off[2]
            for a in range(-K,K+1):
                x=x0+a*L
                if abs(x)>d1: continue
                for b in range(-K,K+1):
                    y=y0+b*L; q=x*x+y*y
                    if q>d1*d1: continue
                    for c in range(-K,K+1):
                        z=z0+c*L; r2=q+z*z
                        if r2>d1*d1 or r2<d0*d0: continue
                        w=-(x*M[2,0]+y*M[2,1]+z*M[2,2])
                        if w<=0: continue
                        r=np.sqrt(r2); u=(x*M[0,0]+y*M[0,1]+z*M[0,2])/r; v=(x*M[1,0]+y*M[1,1]+z*M[1,2])/r; s=np.sqrt(u*u+v*v)+1e-9; th=np.arctan2(s,w/r)/(np.pi/2)
                        px=(u/s*th+1)/2*n-.5; py=(1-v/s*th)/2*n-.5; ix=int(np.floor(px)); iy=int(np.floor(py))
                        if ix<0 or iy<0 or ix>=n-1 or iy>=n-1: continue
                        fx=px-ix; fy=py-iy; W=th*np.pi/2/s/r2; k=cls[i]
                        g[t,k,iy,ix]+=W*(1-fx)*(1-fy); g[t,k,iy,ix+1]+=W*fx*(1-fy); g[t,k,iy+1,ix]+=W*(1-fx)*fy; g[t,k,iy+1,ix+1]+=W*fx*fy
    o=np.zeros((nc,n,n),np.float32)
    for y in prange(n):
        for t in range(nt):
            for k in range(nc):
                for x in range(n): o[k,y,x]+=g[t,k,y,x]
    return o
if __name__=='__main__':
    n=int(sys.argv[1]); OUT=sys.argv[2]; C=cache('duishi'); f=lambda k,d:np.array([float(v) for v in os.environ.get(k,d).split(',')]); D=f('DIST','90,170,300,520'); TH=f('TH','14,16,20,26'); off=f('OFF','.13,.41,.27'); M=Rot.from_euler('xyz',f('ROT','.61,1.03,.37')).as_matrix(); out=[]; box=None; NT=int(os.environ.get('NUMBA_NUM_THREADS','4'))
    for d,T in zip(D,TH):
        b='web230' if d<250 else 'web500'
        if b!=box: z=np.load(C/f'{b}.npz'); pos,dens,L=z['pos'],z['dens'],float(z['L']); box=b; lev=np.array([1.,3.,9.,30.]); cls=np.searchsorted(lev,dens).astype(np.int8); hs=[.62,.42,.26,.15,.09]  # 各密度级的平滑长度 (粒子间距的倍数 → Mpc)
        t=time.time(); g=shell(pos,cls,5,L,off*L,M,n,d-T/2,d+T/2,NT); nb=len(pos)/L**3; pix=np.pi/n; sp=L/256*1.45; m=np.zeros((n,n),np.float32)
        for k in range(5): m+=gaussian_filter(g[k],max(hs[k]*sp/d/pix*(1.7 if k==0 else 1.),.55))
        u=(np.arange(n)+.5)/n*2-1; m/=nb*T*pix*pix; out.append(m); print(int(d),'Mpc',round(time.time()-t,1),'s mean',round(float(m[n//4:-n//4,n//4:-n//4].mean()),2),'max',round(float(m.max()),1),flush=True)
    np.savez(OUT,slabs=np.array(out,np.float32),dist=D)
