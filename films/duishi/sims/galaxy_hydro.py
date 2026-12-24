"""第 30 段 气体演化：旋转势场（棒+旋臂）中的二维等温流体，加超新星反馈。给尘埃丝、羽状支脉和空腔提供真实动力学。
用法 python galaxy_hydro.py 网格 时长Myr 输出前缀   单位 kpc, km/s, kpc/(km/s)=978 Myr"""
import numpy as np, sys, time, os
from numba import njit, prange
n=int(sys.argv[1]); TM=float(sys.argv[2]); OUT=sys.argv[3]; L=34.; dx=L/n; U=977.8; cs=9.
x=(np.arange(n)+.5)*dx-L/2; X,Y=np.meshgrid(x,x,indexing='xy'); rng=np.random.default_rng(2)
@njit(parallel=True,fastmath=True)
def force(n,dx,L,t,gx,gy,ramp):
    pt=np.tan(12.8*np.pi/180)
    def phi(x,y):
        r=np.sqrt(x*x+y*y)+1e-6; th=np.arctan2(y,x)
        # 盘面顺时针转(角速度取负)
        p=.5*225**2*np.log(r*r+.35**2)
        ob=-(38.)*t; os_=-(21.)*t
        A=-.095*225**2*(r/2.4)**2/(1+(r/2.4)**2)**2.1; p+=ramp*A*np.cos(2*(th-ob-.49))
        env=1/(1+np.exp(-(r-3.6)/.5))*np.exp(-r/11.)
        ph=np.log(r/4.3)/pt
        p-=ramp*env*(620.*np.cos(2*(th-os_-ph-.49))+520.*np.cos(4*(th-os_-ph-.49)))
        return p
    h=dx*.5
    for i in prange(n):
        for j in range(n):
            xx=(j+.5)*dx-L/2; yy=(i+.5)*dx-L/2
            gx[i,j]=-(phi(xx+h,yy)-phi(xx-h,yy))/dx; gy[i,j]=-(phi(xx,yy+h)-phi(xx,yy-h))/dx
@njit(inline='always')
def mm(a,b): return 0. if a*b<=0 else (a if abs(a)<abs(b) else b)
@njit(inline='always')
def lim(a,b,c):
    # MC 限制器
    d=.5*(c-a); return mm(d,2*mm(b-a,c-b))
@njit(parallel=True,fastmath=True)
def sweep(d,u,v,dt,dx,cs):
    """沿最后一维；d 密度 u 法向速度 v 切向速度"""
    n,m=d.shape; D=np.empty_like(d);Un=np.empty_like(d);V=np.empty_like(d); k=dt/dx
    for i in prange(n):
        F=np.empty((m+1,3)); dL=np.empty((m,3)); dR=np.empty((m,3))
        for j in range(m):
            a=j-1 if j>0 else 0; b=j+1 if j<m-1 else m-1
            r=d[i,j]; un=u[i,j]; sr=lim(d[i,a],r,d[i,b]); su=lim(u[i,a],un,u[i,b]); sv=lim(v[i,a],v[i,j],v[i,b])
            # 半步预测
            r2=r-.5*k*(un*sr+r*su); u2=un-.5*k*(un*su+cs*cs*sr/r); v2=v[i,j]-.5*k*un*sv; r2=max(r2,1e-6)
            dL[j,0]=max(r2-.5*sr,1e-6);dL[j,1]=u2-.5*su;dL[j,2]=v2-.5*sv; dR[j,0]=max(r2+.5*sr,1e-6);dR[j,1]=u2+.5*su;dR[j,2]=v2+.5*sv
        for j in range(m+1):
            a=max(j-1,0); b=min(j,m-1); rl,ul,vl=dR[a,0],dR[a,1],dR[a,2]; rr,ur,vr=dL[b,0],dL[b,1],dL[b,2]
            sl=min(ul,ur)-cs; s_=max(ul,ur)+cs
            fl0=rl*ul; fr0=rr*ur; fl1=rl*(ul*ul+cs*cs); fr1=rr*(ur*ur+cs*cs)
            if sl>=0: f0,f1=fl0,fl1
            elif s_<=0: f0,f1=fr0,fr1
            else: w=1/(s_-sl); f0=(s_*fl0-sl*fr0+sl*s_*(rr-rl))*w; f1=(s_*fl1-sl*fr1+sl*s_*(rr*ur-rl*ul))*w
            F[j,0]=f0;F[j,1]=f1;F[j,2]=f0*(vl if f0>0 else vr)
        for j in range(m):
            r=d[i,j]; rn=max(r-k*(F[j+1,0]-F[j,0]),1e-6); D[i,j]=rn; Un[i,j]=(r*u[i,j]-k*(F[j+1,1]-F[j,1]))/rn; V[i,j]=(r*v[i,j]-k*(F[j+1,2]-F[j,2]))/rn
    return D,Un,V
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
            if r<Rb*1.3 and r>0:
                if r>=Rb and ns>0: d[i,j]+=mass/ns
                u[i,j]+=ve*(j-cj)*dx/r; v[i,j]+=ve*(i-ci)*dx/r
r=np.hypot(X,Y); vc=np.sqrt(225**2*r*r/(r*r+.35**2)); 
d=np.exp(-r/5.)*(1/(1+np.exp((r-14.)/.8)))+2e-3; f=np.random.default_rng(1).standard_normal((n,n)); import scipy.ndimage as nd
d*=np.exp(.5*(lambda a:a/a.std())(nd.gaussian_filter(f,.06/dx)))*np.exp(.4*(lambda a:a/a.std())(nd.gaussian_filter(f,.25/dx)))
u=vc*Y/(r+1e-9); v=-vc*X/(r+1e-9)     # 顺时针
gx=np.empty((n,n));gy=np.empty((n,n)); age=np.zeros((n,n)); t=0.;T=TM/U;it=0;t0=time.time(); nout=0
while t<T:
    vm=np.sqrt((u*u+v*v)[d>3e-3].max()) if it%20==0 else vm
    dt=min(.42*dx/(min(vm,420)+cs),T-t); force(n,dx,L,t,gx,gy,min(1.,t*U/60.)); u+=.5*dt*gx; v+=.5*dt*gy
    if it%2: 
        d,u,v=sweep(d,u,v,dt,dx,cs); a,b,c=sweep(d.T.copy(),v.T.copy(),u.T.copy(),dt,dx,cs); d,v,u=a.T.copy(),b.T.copy(),c.T.copy()
    else:
        a,b,c=sweep(d.T.copy(),v.T.copy(),u.T.copy(),dt,dx,cs); d,v,u=a.T.copy(),b.T.copy(),c.T.copy(); d,u,v=sweep(d,u,v,dt,dx,cs)
    u+=.5*dt*gx; v+=.5*dt*gy; sp=np.sqrt(u*u+v*v); hot=sp>450
    if hot.any(): u[hot]*=450/sp[hot]; v[hot]*=450/sp[hot]
    # 超新星反馈：概率正比 Σ^1.6
    if t*U>40 and it%4==0:
        s=d[::4,::4]; p=np.where(s>.12,s**1.6,0).ravel(); ne=rng.poisson(4*dt*U*float(os.environ.get('SN','1.1'))*min(1.,p.sum()*dx*dx*16/6.))
        if ne and p.sum()>0:
            for q in rng.choice(p.size,ne,p=p/p.sum()):
                i,j=np.unravel_index(q,s.shape); bubble(d,u,v,age,int(i*4+rng.integers(4)),int(j*4+rng.integers(4)),max(2.2*dx,.045*(1+rng.pareto(2.6))) if rng.random()<.93 else rng.uniform(.12,.28),rng.uniform(14,30),dx)
    age*=np.exp(-dt*U/12.); t+=dt; it+=1
    if it%500==0: print(it,round(t*U,1),'Myr',round(time.time()-t0),'s','dmax',round(d.max(),2),flush=True)
np.savez(OUT+'.npz',d=d.astype(np.float32),age=age.astype(np.float32),L=L); 
import cv2; cv2.imwrite(OUT+'.png',(np.clip(np.log10(d/3e-3)/3.,0,1)*255).astype(np.uint8)[::-1]); print('done',it,round(time.time()-t0),'s')
