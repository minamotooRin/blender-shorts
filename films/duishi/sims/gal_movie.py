"""银河转一圈：与 galaxy_live.py 同一套方程、同一组初始条件，只是继续往后算，并每隔几百万年存一次恒星与气体，供“银河”一段逐帧插值。
存成 前缀.npz：d 气体面密度、age 恒星诞生以来的扰动、star 恒星质量、t 时刻（百万年）、w 各半径处花纹转动的角速度（弧度/百万年）。
用法 python gal_movie.py 恒星数(百万) 气体网格 气体开始Myr 总时长Myr 输出前缀 [起存Myr] [间隔Myr]"""
import numpy as np, sys, time, os, scipy.fft as sf
from numba import njit, prange
from scipy.ndimage import gaussian_filter
NS=int(float(sys.argv[1])*1e6); n=int(sys.argv[2]); T0,TM=float(sys.argv[3]),float(sys.argv[4]); OUT=sys.argv[5]
U=977.8; G=4.30091e-6; rng=np.random.default_rng(int(os.environ.get('SEED','7'))); e=lambda k,v:float(os.environ.get(k,v))
Md,Rd,V0,Rh,Mb,ab=e('MD',4.4e10),2.7,e('V0',190),e('RH',3.2),e('MB',.9e10),.35; Q=e('Q',1.15); eps=e('EPS',.16)
M=512; LS=44.; ds=LS/M; k=np.fft.fftfreq(2*M)*2*M*ds; kx,ky=np.meshgrid(k,k,indexing='xy'); r2=kx*kx+ky*ky+eps**2
Kx=sf.rfft2((-G*kx/r2**1.5).astype(np.float32),workers=4); Ky=sf.rfft2((-G*ky/r2**1.5).astype(np.float32),workers=4)
@njit(parallel=True,fastmath=True)
def dep(p,m,M,ds,L,nt):
    g=np.zeros((nt,M,M),np.float32); N=len(p)
    for t in prange(nt):
        for i in range(N*t//nt,N*(t+1)//nt):
            x=(p[i,0]+L/2)/ds-.5; y=(p[i,1]+L/2)/ds-.5; a=int(np.floor(x)); b=int(np.floor(y)); fx=x-a; fy=y-b
            if a<0 or b<0 or a>=M-1 or b>=M-1: continue
            g[t,b,a]+=m*(1-fx)*(1-fy); g[t,b,a+1]+=m*fx*(1-fy); g[t,b+1,a]+=m*(1-fx)*fy; g[t,b+1,a+1]+=m*fx*fy
    o=np.zeros((M,M),np.float32)
    for i in prange(M):
        for t in range(nt):
            for j in range(M): o[i,j]+=g[t,i,j]
    return o
@njit(fastmath=True,inline='always')
def ext(x,y,V0,Rh,Mb,ab,G): # 固定的晕与核球
    r2=x*x+y*y; a=-V0*V0/(r2+Rh*Rh)-G*Mb/(r2+ab*ab)**1.5; return a*x,a*y
@njit(parallel=True,fastmath=True)
def kick(p,v,ax,ay,M,ds,L,dt,V0,Rh,Mb,ab,G,drift):
    for i in prange(len(p)):
        x=(p[i,0]+L/2)/ds-.5; y=(p[i,1]+L/2)/ds-.5; a=int(np.floor(x)); b=int(np.floor(y)); fx=x-a; fy=y-b; gx,gy=ext(p[i,0],p[i,1],V0,Rh,Mb,ab,G)
        if 0<=a<M-1 and 0<=b<M-1:
            w0=(1-fx)*(1-fy);w1=fx*(1-fy);w2=(1-fx)*fy;w3=fx*fy; gx+=ax[b,a]*w0+ax[b,a+1]*w1+ax[b+1,a]*w2+ax[b+1,a+1]*w3; gy+=ay[b,a]*w0+ay[b,a+1]*w1+ay[b+1,a]*w2+ay[b+1,a+1]*w3
        v[i,0]+=gx*dt; v[i,1]+=gy*dt; p[i,0]+=v[i,0]*drift; p[i,1]+=v[i,1]*drift
def field(s):
    f=sf.rfft2(s,s=(2*M,2*M),workers=4); return sf.irfft2(f*Kx,workers=4)[:M,:M].copy(),sf.irfft2(f*Ky,workers=4)[:M,:M].copy()
# 指数盘初始条件：Toomre Q 控制冷热，冷盘长旋臂
u=rng.random(NS); R=np.linspace(0,22,4000); C=1-(1+R/Rd)*np.exp(-R/Rd); r=np.interp(u*C[-1],C,R); th=rng.uniform(0,2*np.pi,NS); p=np.stack([r*np.cos(th),r*np.sin(th)],-1).astype(np.float32); m=Md/NS
s=dep(p,m,M,ds,LS,4); ax,ay=field(s); xs=(np.arange(M)+.5)*ds-LS/2; XX,YY=np.meshgrid(xs,xs); RR=np.hypot(XX,YY); ex,ey=ext(XX,YY,V0,Rh,Mb,ab,G)
ar=-((ax+ex)*XX+(ay+ey)*YY)/RR; b=(RR/.1).astype(int).ravel(); arp=np.bincount(b,ar.ravel(),260)/np.maximum(np.bincount(b,minlength=260),1); rb=(np.arange(len(arp))+.5)*.1; arp=gaussian_filter(arp,1.5)[:230]; rb=rb[:230]
vc=np.sqrt(np.maximum(arp*rb,1)); om=vc/rb; ka=np.sqrt(np.maximum(4*om**2+rb*np.gradient(om**2,rb),1e-3)); sig=Md/(2*np.pi*Rd**2)*np.exp(-rb/Rd); sr=np.minimum(3.36*G*sig*Q/ka,.45*vc)
print('vc',[(round(q,1),int(np.interp(q,rb,vc))) for q in (.5,1,2,4,8,14)],'sigR',[(q,int(np.interp(q,rb,sr))) for q in (1,3,6,10)],flush=True)
S=np.interp(r,rb,sr); Vc=np.interp(r,rb,vc); gm=np.interp(r,rb,ka/(2*om)); va2=np.maximum(Vc**2-S**2*(np.clip(gm**2,0,9)-1+2*r/Rd),(.3*Vc)**2)
vr=S*rng.standard_normal(NS); vt=-(np.sqrt(va2)+S*gm*rng.standard_normal(NS)); v=np.stack([vr*np.cos(th)-vt*np.sin(th),vr*np.sin(th)+vt*np.cos(th)],-1).astype(np.float32); del u,r,th,S,Vc,gm,va2,vr,vt
def png(a,f,lo,hi):
    import cv2; cv2.imwrite(f,(np.clip((np.log10(np.maximum(a,1e-9))-lo)/(hi-lo),0,1)*255).astype(np.uint8)[::-1])
SA,SK=int(sys.argv[6]),int(sys.argv[7]); SN={'t':[],'star':[],'d':[],'age':[]}
dt=1./U; t=0.; t0=time.time(); step=0; gas=None; snaps=[]
while t*U<TM-1e-6:
    kick(p,v,ax,ay,M,ds,LS,dt/2,V0,Rh,Mb,ab,G,dt); s=dep(p,m,M,ds,LS,4); ax,ay=field(s); kick(p,v,ax,ay,M,ds,LS,dt/2,V0,Rh,Mb,ab,G,0.); t+=dt; step+=1
    if step>=SA and (step-SA)%SK==0 and gas is not None: q=dep(p,m,1536,LS/1536,LS,4); SN['t'].append(step); SN['star'].append((q/1e5).astype(np.float32)); SN['d'].append(gas.d.astype(np.float32).copy()); SN['age'].append(np.clip(gas.age,0,4).astype(np.float16))
    if n and t*U>T0:
        if gas is None:
            sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import gasdisc; gas=gasdisc.Gas(n,34.,rng)
        gas.advance(ax,ay,s,LS,dt,lambda X,Y:ext(X,Y,V0,Rh,Mb,ab,G),(rb,vc))
    if step%50==0: print(step,'Myr',round(time.time()-t0),'s',flush=True)
# 花纹的转动：相邻两张在极坐标里做互相关
from scipy.ndimage import map_coordinates
D=np.stack(SN['d']); L=gas.L; nr,na=64,1440; rr=(np.arange(nr)+.5)*18/nr; an=np.arange(na)/na*2*np.pi; A,R_=np.meshgrid(an,rr); N=D.shape[1]; pol=np.stack([map_coordinates(np.log(np.maximum(gaussian_filter(x,1.5),3e-3)),[(R_*np.sin(A)/L+.5)*N-.5,(R_*np.cos(A)/L+.5)*N-.5],order=1,mode='nearest') for x in D]); pol-=pol.mean(-1,keepdims=True); F=np.fft.rfft(pol,axis=-1); X=(np.conj(F[:-1])*F[1:]); c=np.zeros((nr,X.shape[2]),complex)
for i in range(nr): c[i]=X[:,max(i-3,0):i+4].sum((0,1))
cc=np.fft.irfft(c,axis=-1); mx=int(na*.045*SK/(2*np.pi))+2; cc=np.roll(cc,mx,-1)[:,:2*mx+1]; k=cc.argmax(-1); w=(k-mx)/na*2*np.pi/SK; w=gaussian_filter(w,3.,mode='nearest'); print('花纹角速度 km/s/kpc',[(round(a,1),round(float(b)*977.8,1)) for a,b in zip(rr[::8],w[::8])])
np.savez(OUT+'.npz',t=np.array(SN['t']),d=D.astype(np.float16),age=np.stack(SN['age']),star=np.stack([q.reshape(768,2,768,2).sum((1,3)) for q in SN['star']]).astype(np.float16),L=L,LS=LS,w=w,r=rr); print('done',round(time.time()-t0),'s')
