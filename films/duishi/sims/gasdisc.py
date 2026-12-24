"""二维等温气体盘：在外部给定的引力场里演化，带超新星反馈。由 galaxy_live.py 调用。"""
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
U=977.8
@njit(inline='always')
def mm(a,b): return 0. if a*b<=0 else (a if abs(a)<abs(b) else b)
@njit(inline='always')
def lim(a,b,c): return mm(.5*(c-a),2*mm(b-a,c-b))
@njit(parallel=True,fastmath=True)
def sweep(d,u,v,dt,dx,cs):
    """沿最后一维，MUSCL-HLL；d 密度 u 法向 v 切向，原地更新"""
    n,m=d.shape; k=dt/dx
    for i in prange(n):
        dL=np.empty((m,3),np.float32); dR=np.empty((m,3),np.float32); F=np.empty((m+1,3),np.float32); D=d[i];A=u[i];B=v[i]
        for j in range(m):
            a=j-1 if j>0 else 0; b=j+1 if j<m-1 else m-1
            r=D[j]; un=A[j]; w=B[j]; sr=lim(D[a],r,D[b]); su=lim(A[a],un,A[b]); sv=lim(B[a],w,B[b])
            r2=max(r-.5*k*(un*sr+r*su),1e-6); u2=un-.5*k*(un*su+cs*cs*sr/r); v2=w-.5*k*un*sv
            dL[j,0]=max(r2-.5*sr,1e-6);dL[j,1]=u2-.5*su;dL[j,2]=v2-.5*sv; dR[j,0]=max(r2+.5*sr,1e-6);dR[j,1]=u2+.5*su;dR[j,2]=v2+.5*sv
        for j in range(m+1):
            a=max(j-1,0); b=min(j,m-1); rl=dR[a,0];ul=dR[a,1];rr=dL[b,0];ur=dL[b,1]; sl=min(ul,ur)-cs; s_=max(ul,ur)+cs
            fl0=rl*ul; fr0=rr*ur; fl1=rl*(ul*ul+cs*cs); fr1=rr*(ur*ur+cs*cs)
            if sl>=0: f0=fl0;f1=fl1
            elif s_<=0: f0=fr0;f1=fr1
            else: w=1/(s_-sl); f0=(s_*fl0-sl*fr0+sl*s_*(rr-rl))*w; f1=(s_*fl1-sl*fr1+sl*s_*(fr0-fl0))*w
            F[j,0]=f0;F[j,1]=f1;F[j,2]=f0*(dR[a,2] if f0>0 else dL[b,2])
        for j in range(m):
            r=D[j]; rn=max(r-k*(F[j+1,0]-F[j,0]),1e-6); A[j]=(r*A[j]-k*(F[j+1,1]-F[j,1]))/rn; B[j]=(r*B[j]-k*(F[j+1,2]-F[j,2]))/rn; D[j]=rn
@njit(parallel=True,fastmath=True)
def acc(gx,gy,ax,ay,n,L,LS):
    M=ax.shape[0]; ds=LS/M; dx=L/n
    for i in prange(n):
        y=((i+.5)*dx-L/2+LS/2)/ds-.5; b=int(y); fy=y-b
        for j in range(n):
            x=((j+.5)*dx-L/2+LS/2)/ds-.5; a=int(x); fx=x-a
            gx[i,j]=(ax[b,a]*(1-fx)+ax[b,a+1]*fx)*(1-fy)+(ax[b+1,a]*(1-fx)+ax[b+1,a+1]*fx)*fy; gy[i,j]=(ay[b,a]*(1-fx)+ay[b,a+1]*fx)*(1-fy)+(ay[b+1,a]*(1-fx)+ay[b+1,a+1]*fx)*fy
@njit(fastmath=True)
def bubble(d,u,v,age,ci,cj,Rb,ve,dx):
    n=d.shape[0]; q=int(Rb*1.35/dx)+2; mass=0.; ns=0
    for i in range(max(ci-q,0),min(ci+q+1,n)):
        for j in range(max(cj-q,0),min(cj+q+1,n)):
            r=np.hypot(i-ci,j-cj)*dx
            if r<Rb: mass+=d[i,j]*.85; d[i,j]*=.15; age[i,j]=1.
            elif r<Rb*1.3: ns+=1
    for i in range(max(ci-q,0),min(ci+q+1,n)):
        for j in range(max(cj-q,0),min(cj+q+1,n)):
            r=np.hypot(i-ci,j-cj)*dx
            if 0<r<Rb*1.3:
                if r>=Rb and ns>0: d[i,j]+=mass/ns
                u[i,j]+=ve*(j-cj)*dx/r; v[i,j]+=ve*(i-ci)*dx/r
class Gas:
    def __init__(s,n,L,rng,cs=9.,sn=16.):
        s.n,s.L,s.dx,s.cs,s.rng,s.sn=n,L,L/n,cs,rng,sn; x=((np.arange(n)+.5)*s.dx-L/2).astype(np.float32); s.X,s.Y=np.meshgrid(x,x); r=np.hypot(s.X,s.Y); s.r=r
        f=np.random.default_rng(1).standard_normal((n,n)).astype(np.float32); z=lambda w:(lambda a:a/a.std())(gaussian_filter(f,w/s.dx))
        s.d=((np.exp(-r/5.5)/(1+np.exp((r-15.)/.9))+2e-3)*np.exp(.5*z(.06))*np.exp(.4*z(.25))).astype(np.float32); s.age=np.zeros((n,n),np.float32); s.u=None; s.t=0.; s.it=0; s.gx=np.empty((n,n),np.float32); s.gy=np.empty((n,n),np.float32)
    def advance(s,ax,ay,star,LS,DT,ext,rot):
        if s.u is None: vc=np.interp(s.r,*rot).astype(np.float32); s.u=vc*s.Y/(s.r+1e-6); s.v=-vc*s.X/(s.r+1e-6)
        acc(s.gx,s.gy,ax,ay,s.n,s.L,LS); ex,ey=ext(s.X,s.Y); s.gx+=ex.astype(np.float32); s.gy+=ey.astype(np.float32)
        vm=min(float(np.sqrt((s.u**2+s.v**2)[s.d>3e-3].max())),420.); k=int(np.ceil(DT*(vm+s.cs)/(.45*s.dx))); dt=DT/k
        for _ in range(k):
            s.u+=.5*dt*s.gx; s.v+=.5*dt*s.gy
            def X(): sweep(s.d,s.u,s.v,dt,s.dx,s.cs)
            def Y():
                a,b,c=(np.ascontiguousarray(q.T) for q in (s.d,s.v,s.u)); sweep(a,b,c,dt,s.dx,s.cs); s.d,s.v,s.u=(np.ascontiguousarray(q.T) for q in (a,b,c))
            (X(),Y()) if s.it%2 else (Y(),X()); s.u+=.5*dt*s.gx; s.v+=.5*dt*s.gy; s.it+=1
        sp=np.sqrt(s.u**2+s.v**2); h=sp>430
        if h.any(): s.u[h]*=430/sp[h]; s.v[h]*=430/sp[h]
        s.t+=DT; m=DT*U
        if s.t*U>25: # 恒星形成率 ∝ Σ^1.6，大质量恒星死亡处炸出空腔
            q=s.d[::4,::4]; w=np.where(q>.12,q**1.6,0).ravel(); ne=s.rng.poisson(m*s.sn*min(1.,w.sum()*s.dx**2*16/6.))
            if ne and w.sum()>0:
                for c in s.rng.choice(w.size,ne,p=(w/w.sum()).astype(np.float64)/(w/w.sum()).astype(np.float64).sum()):
                    i,j=np.unravel_index(c,q.shape); bubble(s.d,s.u,s.v,s.age,int(i*4+s.rng.integers(4)),int(j*4+s.rng.integers(4)),max(2.2*s.dx,.045*(1+s.rng.pareto(2.6))) if s.rng.random()<.93 else s.rng.uniform(.12,.34),s.rng.uniform(14,30),s.dx)
        s.age*=np.exp(-m/12.)
