"""粒子网格法 N 体模拟：从高斯随机场出发，按 ΛCDM 引力演化出今天的宇宙网。
用法: python nbody.py [N粒子边长] [M力网格边长] [盒子边长 Mpc] [步数] [种子] [输出.npz]
输出: pos(float32, Mpc), dens(每个粒子处的局域密度), 供第 33、34 段使用。
第 7 个参数写 near 时，初始密度场里再加上我们周围真实存在的大结构（受约束的初始条件，位置见 nearby.py）：约五十个星系团、连着它们的纤维、宇宙长城、牧夫座空洞等；其余仍是随机场，之后全靠引力自己演化。"""
import sys, time, numpy as np, scipy.fft as sf
import numba; from numba import njit, prange
N,M,L,NS,SEED,OUT = int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
Om,Ol,h,ns,s8,Ob = .3111,.6889,.6766,.9665,.8102,.049
E=lambda a:np.sqrt(Om/a**3+Ol)
def growth(a):
    aa=np.linspace(1e-4,a,4000); return E(a)*np.trapezoid(1/(aa*E(aa))**3,aa)
D0=growth(1.)
D=lambda a:growth(a)/D0
f=lambda a:(np.log(D(a*1.001))-np.log(D(a*.999)))/(np.log(1.001)-np.log(.999))
def T(k): # BBKS + Sugiyama, k in 1/Mpc
    G=Om*h*np.exp(-Ob*(1+np.sqrt(2*h)/Om)); q=np.maximum(k/(h*G),1e-9)
    return np.log(1+2.34*q)/(2.34*q)*(1+3.89*q+(16.1*q)**2+(5.46*q)**3+(6.71*q)**4)**-.25
kk=np.logspace(-4,2,4000); P=kk**ns*T(kk)**2; x=kk*8/h; W=3*(np.sin(x)-x*np.cos(x))/x**3
A=s8**2/np.trapezoid(P*W**2*kk**2/(2*np.pi**2),kk)
def kgrid(n,cell):
    k=2*np.pi*np.fft.fftfreq(n,cell).astype(np.float32); kz=2*np.pi*np.fft.rfftfreq(n,cell).astype(np.float32)
    return k[:,None,None],k[None,:,None],kz[None,None,:]
t0=time.time(); rng=np.random.default_rng(SEED)
near=sys.argv[7:]==['near']; N0=min(160,N) if near else N; w=rng.standard_normal((N0,)*3,dtype=np.float32); dk=sf.rfftn(w,workers=4)
if N0<N: # 受约束的模拟：长波永远取自同一份 160 格的随机数，所以低分辨率校准过的位置，换到高分辨率仍然对得上；再细的波另取一份
    lo=dk*np.float32((N/N0)**1.5); w=np.random.default_rng(SEED+1).standard_normal((N,N,N),dtype=np.float32); dk=sf.rfftn(w,workers=4); n0=N0//2; i=np.r_[0:n0,N-n0+1:N]; j=np.r_[0:n0,N0-n0+1:N0]; dk[np.ix_(i,i,np.arange(n0))]=lo[np.ix_(j,j,np.arange(n0))]; del lo
del w
kx,ky,kz=kgrid(N,L/N); k2=kx**2+ky**2+kz**2; k2[0,0,0]=1
k=np.sqrt(k2); dk*=np.sqrt(A*k**ns*T(k)**2*(N/L)**3).astype(np.float32); dk[0,0,0]=0
if near: import nearby; dk*=(1-.70*np.exp(-(k*10.)**2)).astype(np.float32); dk+=sf.rfftn(nearby.field(N,L),workers=4)      # 随机场里最长的那些波压低一些，大处由真实的位置说了算
ai=1/31.; Di=D(ai); q=(np.arange(N)+.5)*L/N
psi=[sf.irfftn(1j*kk_*dk/k2,s=(N,N,N),workers=4).astype(np.float32) for kk_ in (kx,ky,kz)]
del dk,k,k2
pos=np.empty((N**3,3),np.float32); mom=np.empty_like(pos)
for i,g in enumerate(np.meshgrid(q,q,q,indexing='ij',copy=False)):
    pos[:,i]=((g+Di*psi[i])%L).ravel(); mom[:,i]=(ai**2*E(ai)*f(ai)*Di*psi[i]).ravel()
del psi
@njit(parallel=True,fastmath=True)
def cic(pos,M,c):
    nt=min(numba.get_num_threads(),4); rho=np.zeros((nt,M,M,M),np.float32); n=len(pos)
    for t in prange(nt):
        for p in range(t*n//nt,(t+1)*n//nt):
            x=pos[p,0]/c-.5;y=pos[p,1]/c-.5;z=pos[p,2]/c-.5
            i=int(np.floor(x));j=int(np.floor(y));l=int(np.floor(z));fx=x-i;fy=y-j;fz=z-l
            for a in range(2):
                for b in range(2):
                    for d in range(2):
                        rho[t,(i+a)%M,(j+b)%M,(l+d)%M]+=(fx if a else 1-fx)*(fy if b else 1-fy)*(fz if d else 1-fz)
    out=np.zeros((M,M,M),np.float32)
    for i in prange(M):
        for t in range(nt): out[i]+=rho[t,i]
    return out
@njit(parallel=True,fastmath=True)
def interp(g,pos,c):
    M=g.shape[0]; o=np.empty(len(pos),np.float32)
    for p in prange(len(pos)):
        x=pos[p,0]/c-.5;y=pos[p,1]/c-.5;z=pos[p,2]/c-.5
        i=int(np.floor(x));j=int(np.floor(y));l=int(np.floor(z));fx=x-i;fy=y-j;fz=z-l;s=0.
        for a in range(2):
            for b in range(2):
                for d in range(2):
                    s+=(fx if a else 1-fx)*(fy if b else 1-fy)*(fz if d else 1-fz)*g[(i+a)%M,(j+b)%M,(l+d)%M]
        o[p]=s
    return o
cell=L/M; KX,KY,KZ=kgrid(M,cell); K2=KX**2+KY**2+KZ**2; K2[0,0,0]=1
def kick(a,dt):
    d=cic(pos,M,cell); d*=M**3/len(pos); d-=1
    dk=sf.rfftn(d,workers=4); del d; dk*=-1.5*Om/a/K2; dk[0,0,0]=0
    for i,kk_ in enumerate((KX,KY,KZ)):
        g=sf.irfftn(-1j*kk_*dk,s=(M,M,M),workers=4).astype(np.float32); mom[:,i]+=interp(g,pos,cell)*dt
al=np.linspace(np.log(ai),0,NS+1); 
for s in range(NS):
    a0,a1=np.exp(al[s]),np.exp(al[s+1]); am=np.sqrt(a0*a1); dl=al[s+1]-al[s]
    pos+=mom*(dl/2/E(a0)/a0**2); pos%=L
    kick(am,dl/E(am)); pos+=mom*(dl/2/E(a1)/a1**2); pos%=L
    if s%5==0: print(s,round(a1,3),round(time.time()-t0),'s',flush=True)
d=cic(pos,M,cell); d*=M**3/len(pos); dens=interp(d,pos,cell)
np.savez(OUT,pos=pos,dens=dens,L=L); np.save(OUT.replace('.npz','_grid.npy'),d.astype(np.float16)); print('done',round(time.time()-t0),'s','dens pct',np.percentile(dens,[1,25,50,75,95,99.9]))
