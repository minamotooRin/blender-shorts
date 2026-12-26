"""视网膜血管网，单位微米，原点是全片的视线中心，视神经乳头在 (13200,-7000)，落在瞳孔遮住的地方。
主干先按上下两道血管弓从乳头铺开，绕过正中；其余的由“带路程代价的最小生成树”长出来：组织里缺氧的点一个个接到树上，既省材料又不绕远；动脉、静脉各长一棵树，互相错开。
管径按默里定律由末梢往回加，末端接进毛细血管网（泰森多边形的边）。正中半径约 250 微米没有血管。
用法 python capillaries.py 输出.npz。每行：两端 x y z r，两端路程，编号，类型(0 毛细 1 动脉 2 静脉)"""
import sys, numpy as np; from scipy.spatial import Voronoi, cKDTree; from scipy.interpolate import CubicSpline
g=np.random.default_rng(41); O=np.array([13200.,-7000.]); A,B=14600.,11200.      # 血管铺到瞳孔缘以外一点
wav=[[(g.uniform(0,6.28),6.2832/(l*g.uniform(.7,1.5)),g.uniform(0,6.28),g.uniform(0,6.28),a*g.uniform(.5,1.)) for _ in range(6)] for l,a in ((5200.,190.),(1700.,105.),(620.,30.),(230.,8.),(95.,1.6))]
def bend(P): # 走向上叠加几列缓弯：远看顺畅，近看不直
    P=P.copy()
    for W in wav:
        d=np.zeros_like(P)
        for t,k,f,u,m in W: h=m*np.sin(k*(P[:,0]*np.cos(t)+P[:,1]*np.sin(t))+f); d+=np.stack([h*np.cos(u),h*np.sin(u)],-1)
        P+=d
    return P
def clear(P,r0=250.,r1=820.): # 正中的无血管区：四周的血管往外让开，边缘不规则，越远挤压越少
    r=np.hypot(*P.T)+1e-6; th=np.arctan2(P[:,1],P[:,0]); q=r0*(1+.16*np.sin(2*th+.7)+.11*np.sin(3*th+2.1)+.06*np.sin(5*th+4.)); return P*(1+q*np.exp(-r/r1)/r)[:,None]
def scatter(m0,k,n): # 投点：彼此至少相隔 m0+k·r
    T={}; o=[]; c_=m0+k*A
    for c in np.stack([g.uniform(-A,A,n),g.uniform(-B,B,n)],-1):
        r=np.hypot(*c); m=m0+k*r; i,j=int(c[0]//c_),int(c[1]//c_)
        if (c[0]/A)**2+(c[1]/B)**2<1 and all((c[0]-q[0])**2+(c[1]-q[1])**2>m*m for x in (-1,0,1) for y in (-1,0,1) for q in T.get((i+x,j+y),())): T.setdefault((i,j),[]).append(c); o.append(c)
    return np.array(o)
ARC=([[(13200,-7000),(12000,-1700),(8900,2900),(4300,4900),(-600,4700),(-5200,5400),(-9800,4700),(-14400,5600)],[(13200,-7000),(9200,-6900),(4600,-5500),(300,-4900),(-4300,-5500),(-8600,-5000),(-14200,-6200)],[(13200,-7000),(13600,-300),(10800,5600),(5600,8600),(-1500,8900),(-8200,8600)],[(13200,-7000),(8000,-8700),(1800,-8000),(-5200,-8700),(-10500,-8300)]],
 [[(13200,-7000),(11300,-1000),(7300,3900),(2500,5500),(-2300,5700),(-7200,4600),(-13800,3900)],[(13200,-7000),(8500,-6100),(3800,-4900),(-1000,-5500),(-5600,-4700),(-11200,-5300),(-14400,-4500)],[(13200,-7000),(14200,700),(11800,6900),(6800,9700),(500,10300)],[(13200,-7000),(9100,-9600),(3100,-9800),(-3000,-10400)]])
S=[]; cid=0
for kind,arcs in ((1,ARC[0]),(2,ARC[1])):
    ds=60.; P=[]; pa=[]
    for a in arcs: # 主干
        a=np.array(a,float); t=np.r_[0,np.cumsum(np.hypot(*np.diff(a,axis=0).T))]; q=CubicSpline(t,a)(np.arange(0,t[-1],ds)); q[0]=O; i0=len(P); P+=list(q); pa+=[-1 if i==0 else i0+i-1 for i in range(len(q))]
    P=np.array(P); m=len(P); L=np.zeros(m)
    for i in range(1,m):
        if pa[i]>=0: L[i]=L[pa[i]]+ds*.55
    C=scatter(255.,.013,90000); C=C[np.hypot(*C.T)>330]; d,_=cKDTree(P).query(C); C=C[d>150.]; N=len(C); co=np.full(N,1e9); who=np.zeros(N,int); BF=.32      # 组织里缺氧的点
    for i in range(0,m,2): c=np.hypot(C[:,0]-P[i,0],C[:,1]-P[i,1])+BF*L[i]; k=c<co; co[k]=c[k]; who[k]=i
    P=np.concatenate([P,np.zeros((N,2))]); L=np.r_[L,np.zeros(N)]; todo=np.ones(N,bool)
    for n in range(m,m+N): # 每次接上代价最小的一个点：代价=这一段的长度+一部分到乳头的路程。既省材料又不绕远，长出来就是血管那种锐角分叉的树
        j=int(np.argmin(np.where(todo,co,1e12))); todo[j]=False; i=who[j]; P[n]=C[j]; pa.append(int(i)); L[n]=L[i]+np.hypot(*(C[j]-P[i])); c=np.hypot(C[:,0]-C[j,0],C[:,1]-C[j,1])+BF*L[n]; k=c<co; co[k]=c[k]; who[k]=n
    n=len(P); pa=np.array(pa); ch=[[] for _ in range(n)]; [ch[p].append(i) for i,p in enumerate(pa) if p>=0]; fl=np.zeros(n)
    for i in range(n-1,-1,-1): # 子节点的序号总比父节点大，倒着加一遍就是下游的末梢数
        if not ch[i]: fl[i]=1.
        if pa[i]>=0: fl[pa[i]]+=fl[i]
    R=5.6*(1. if kind==1 else 1.2)*fl**(1/2.45); R=R/(1+(R/(38. if kind==1 else 46.))**3)**(1/3); mc=np.array([max(c,key=lambda x:fl[x]) if c else -1 for c in ch]); f=np.flatnonzero((pa>=0)&(mc>=0)); f=f[f>=m]
    for _ in range(5): Q=P.copy(); Q[f]=.5*P[f]+.25*P[pa[f]]+.25*P[mc[f]]; P=Q      # 磨掉折线的棱角，分叉处一起动，不会脱开
    st=[i for i in range(n) if pa[i]<0]; own={}; line={}
    while st: # 每条血管沿水流最大的支一直走到末梢；其余的支各起一条
        i=st.pop(); c=[i]
        while ch[i]: o=sorted(ch[i],key=lambda x:-fl[x]); st+=o[1:]; i=o[0]; c.append(i)
        cid+=1; own.update(dict.fromkeys(c,cid)); b=pa[c[0]]; c=([b] if b>=0 else [])+c
        if len(c)<2: continue
        p=P[c]; r=R[c].copy(); r[0]=r[1]; r=np.convolve(np.pad(r,1,mode='edge'),np.ones(3)/3,'valid')
        if b>=0: r+=np.maximum(R[b]-r,0)*np.r_[.4,np.zeros(len(c)-1)]      # 分叉口稍稍张开
        s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; t=np.linspace(0,s[-1],max(int(s[-1]/18.),2))
        r=np.interp(t,s,r); r*=np.minimum(1.,.40+.60*(s[-1]-t)/240.)      # 末梢渐细，收进毛细血管网
        if b>=0 and s[-1]<330. and R[b]>13.: continue      # 粗血管上不留短刺
        p=clear(bend(CubicSpline(s,p)(t) if len(c)>2 else p[:1]+(p[1:]-p[:1])*(t/s[-1])[:,None]))
        for _ in range(8): p[1:-1]=.25*p[:-2]+.5*p[1:-1]+.25*p[2:]
        if b>=0 and own[b] in line: q=line[own[b]]; p+=(q[np.argmin(np.hypot(*(q-p[0]).T))]-p[0])*np.exp(-t/140.)[:,None]      # 磨圆以后把起点重新接到母血管上
        line[cid]=p; t=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; z=10+.12*r+(4. if kind==1 else 0.); S.append(np.c_[p[:-1],z[:-1],r[:-1],p[1:],z[1:],r[1:],t[:-1],t[1:],np.full(len(t)-1,cid),np.full(len(t)-1,kind)])
print('动静脉段',sum(map(len,S)),'条',cid)
V=Voronoi(scatter(115.,.010,200000)); X=clear(bend(V.vertices)); k=0; ok=(V.vertices[:,0]/A)**2+(V.vertices[:,1]/B)**2<1      # 毛细血管网：越靠中间网眼越小
for a,b in V.ridge_vertices:
    if a<0 or b<0 or not (ok[a] and ok[b]) or g.random()<.10: continue
    p0,p1=X[a],X[b]; L=np.hypot(*(p1-p0))
    if L<6 or L>600: continue
    m=max(int(L/18),2); t=np.linspace(0,1,m+1); e=(p1-p0)/L; nn=np.array([-e[1],e[0]]); bow=(g.normal(0,.13)*np.sin(np.pi*t)+g.normal(0,.06)*np.sin(2*np.pi*t)+g.normal(0,.025)*np.sin(3*np.pi*t))*L; P=p0+e*(t*L)[:,None]+nn*bow[:,None]; z=2+3*np.sin(np.pi*t)*g.normal(); s=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]; s=g.uniform(0,1e4)+(1 if g.random()<.5 else -1)*s; r=np.full(m+1,g.uniform(2.9,4.1)); k+=1; S.append(np.c_[P[:-1],z[:-1],r[:-1],P[1:],z[1:],r[1:],s[:-1],s[1:],np.full(m,1e5+k),np.zeros(m)])
S=np.concatenate(S).astype(np.float32); np.savez_compressed(sys.argv[1],seg=S); print('段',len(S),'毛细血管',k)
