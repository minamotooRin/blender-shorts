"""粒子网格法 N 体模拟：从高斯随机场出发，按 ΛCDM 引力演化出今天的宇宙网。
用法: python nbody.py [N粒子边长] [M力网格边长] [盒子边长 Mpc] [步数] [种子] [输出.npz]
输出: pos(float32, Mpc), dens(每个粒子处的局域密度), 供第 33、34 段使用。
第 7 个参数写 wall 时，初始密度场里再加上我们附近真实存在的几处大结构（受约束的初始条件）：正中的后发座星系团、横贯画面的长城、右上方的牧夫座空洞；其余仍是随机场，之后全靠引力自己演化。"""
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
w=rng.standard_normal((N,N,N),dtype=np.float32); dk=sf.rfftn(w,workers=4); del w
def wall(): # 今天的线性密度（未塌缩时的值）；坐标以盒子中心为原点，x 向右、y 向上、z 朝镜头，单位 Mpc
    q=((np.arange(N)+.5)/N-.5)*L; x,y,z=np.meshgrid(q,q,q,indexing='ij',sparse=True); e=lambda t:np.exp(-.5*t*t)
    d=(y-.42*z-9*np.sin(z/24.+x/57.)-(.07*x+33*np.sin(x/70.+.25)+7*np.sin(x/27.+1.2)))*.84; lump=1+.42*np.sin(x/17.+z/31.+.6)*np.sin(z/19.-x/43.)+.25*np.sin(x/9.3+2.*np.sin(z/23.)); along=1/(1+np.exp((np.abs(x+8)-205)/14)); deep=1/(1+np.exp((np.abs(z+.10*x)-62-14*np.sin(x/41.+1.))/10))   # 一道略呈 S 形的帘幕：长约 420，纵深约 130，朝镜头斜着
    o=(3.0*lump*e(d/7.)-1.15*e((d-38)/19)-1.15*e((d+38)/19))*along*deep; r2=x*x+y*y+z*z; o=o+4.8*np.exp(-r2/(2*6.5**2)); o=o-1.9*np.exp(-((x-85)**2+(y-98)**2+(z-8)**2)/(2*34.**2))
    return (o-o.mean()).astype(np.float32)
kx,ky,kz=kgrid(N,L/N); k2=kx**2+ky**2+kz**2; k2[0,0,0]=1
k=np.sqrt(k2); dk*=np.sqrt(A*k**ns*T(k)**2*(N/L)**3).astype(np.float32); dk[0,0,0]=0
if sys.argv[7:]==['wall']: dk+=sf.rfftn(wall(),workers=4)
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
