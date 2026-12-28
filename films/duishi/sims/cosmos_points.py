"""宇宙篇的星系：把引力模拟的粒子摆成一只“碗”。从拉尼亚凯亚到全貌，镜头看的都是这同一批点，所以没有接缝。
碗底是我们周围两亿多秒差距，位置照真实的星系团放（nearby.py 的约束）。镜头从北银极方向往下看，那里前后叠着两层：一层是我们自己这一层（室女座、半人马、矩尺座、英仙–双鱼，深度在零附近），一层是正对着镜头的宇宙长城（深约一亿秒差距），长城右上角接着更深的牧夫座空洞。
左右上下的位置和深度都是真的；为了看得清，只画这两层，两层之间和空洞前面的零散星系没有画。
越往外薄层越向镜头弯起来，弯到半个球为止，碗口就是可观测宇宙的边。镜头一直往后退，碗壁便从画面四周收进来，最后合成一个圆。
两亿多秒差距以外是普通的随机模拟；距离按对数收短，结构画大到 1.5、2.4、3.4 倍，否则全是比像素还细的绒毛。碗壁后面还有两层更远、更暗、更红的网。
粒子之间按初始格点插值，近看也有连续的薄片和细丝。
用法 python cosmos_points.py 受约束模拟.npz 普通模拟.npz 输出.npz
输出：p 列为 x、y、z（兆秒差距，太阳为原点，右、上、朝镜头）；d 为 log10 密度；a 为每个点代表多大一块面积；k 为所在层；near 为碗底中央的平面表；trail 为流痕：每段 25 个点，顺着流的方向，trail_w 为亮度、离汇聚处多近、线距"""
import sys,time; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parent)); import numpy as np, nearby, scipy.fft as sf; from numba import njit,prange; from scipy.spatial.transform import Rotation as Rot
RS=800.; EDGE=np.pi/2*RS
@njit(fastmath=True)
def h3(i,s):
    x=np.uint64(i)*np.uint64(0x9E3779B97F4A7C15)+np.uint64(s)*np.uint64(0xBF58476D1CE4E5B9); x^=x>>np.uint64(30); x*=np.uint64(0xBF58476D1CE4E5B9); x^=x>>np.uint64(27); x*=np.uint64(0x94D049BB133111EB); x^=x>>np.uint64(31); return float(x>>np.uint64(40))/16777216.
@njit(fastmath=True)
def ss(a,b,x): t=min(max((x-a)/(b-a),0.),1.); return t*t*(3-2*t)
GN,GC_=131,4.      # 长城那一层的深度表：131×131 格，每格 4 Mpc
@njit(fastmath=True)
def look(T,x,y): u=min(max(x/GC_+GN//2,0.),GN-1.001); v=min(max(y/GC_+GN//2,0.),GN-1.001); i=int(u); j=int(v); f=u-i; g=v-j; return (T[i,j]*(1-f)+T[i+1,j]*f)*(1-g)+(T[i,j+1]*(1-f)+T[i+1,j+1]*f)*g
@njit(fastmath=True)
def layers(x,y,z,T,B): # 真实的两层各取多厚：T 是长城那一层的中心深度和半厚，B 是牧夫座空洞的中心
    r=np.sqrt(x*x+y*y); a=(1-ss(26.,38.,abs(z+4.)))*(1-ss(80.,150.,r))*ss(34.,62.,np.sqrt((x-B[0])**2+(y-B[1]-6.)**2)); h=look(T[1],x,y); return max(a,1-ss(h-3.,h+4.,abs(z-look(T[0],x,y))))
def tables(): # 长城附近取得厚一些：它是一张有起伏的面，薄了会缺一块
    g=(np.arange(GN)-GN//2)*GC_; x,y=np.meshgrid(g,g,indexing='ij'); e=1/(1+np.exp((np.abs(x-22)-108)/10))/(1+np.exp((np.abs(y-9-.10*x)-44)/9)); return np.stack([nearby.deep(x,y),14+15*e]).astype(np.float64)
@njit(fastmath=True)
def many(r): return 6.*min(1.,max((62./max(r,1.))**1.58,1/6.))      # 碗底正中镜头凑得近，每个粒子多插几个点；往外平滑减少，不能分档，否则档的边界看得见一圈
def copies(M,c0,L,R,Z):
    k=int(np.ceil((R*1.5+L)/L))+1; g=np.arange(-k,k+1); a=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3); q=((a+.5)*L-c0)@M.T; h=np.abs(M).sum(1)*L/2; ok=(np.abs(q[:,0])<R+h[0])&(np.abs(q[:,1])<R+h[1])&(np.abs(q[:,2])<Z+h[2]); return (a[ok]*L).astype(np.float32)
@njit(parallel=True)   # 不开 fastmath：开了会让长城附近的点整片丢失
def pick(pos,dens,N,L,M,c0,cp,g,H,off,ring,nc,cap,own,T,B):
    """ring：内圈起止、外圈起止（碗面上的弧长），两层在重叠处按概率交接；g 放大倍数；H 半厚；off 离碗面多深；nc 每个粒子插成几个"""
    nt=len(cap)-1; O=np.empty((cap[-1],4),np.float32); cnt=np.zeros(nt,np.int64); n3=N**3; ro=(ring[3]+5)/g
    for t in prange(nt):
        n=0
        for q in range(len(cp)):
            for i in range(n3*t//nt,n3*(t+1)//nt):
                x=pos[i,0]+cp[q,0]-c0[0]; y=pos[i,1]+cp[q,1]-c0[1]; z=pos[i,2]+cp[q,2]-c0[2]; w=M[2,0]*x+M[2,1]*y+M[2,2]*z
                if w<(-44. if own else -H-4) or w>(250. if own else H+4): continue
                u=M[0,0]*x+M[0,1]*y+M[0,2]*z; v=M[1,0]*x+M[1,1]*y+M[1,2]*z; r=np.sqrt(u*u+v*v)
                if r>ro: continue
                a=i//(N*N); b=i//N%N; c=i%N; nk=nc; fr=1.
                if own: mm=nc*many(r); nk=int(np.ceil(mm)); fr=mm-(nk-1)
                for k in range(nk):
                    if k==nk-1 and fr<1. and h3(i*131+k,10)>fr: continue
                    f0=h3(i*131+k,1); f1=h3(i*131+k,2); f2=h3(i*131+k,3); sx=sy=sz=sl=0.
                    for e in range(8):
                        da,db,dc=e>>2,(e>>1)&1,e&1; j=((a+da)%N)*N*N+((b+db)%N)*N+(c+dc)%N; G=(f0 if da else 1-f0)*(f1 if db else 1-f1)*(f2 if dc else 1-f2); d0=pos[j,0]-pos[i,0]; d1=pos[j,1]-pos[i,1]; d2=pos[j,2]-pos[i,2]; sx+=G*(d0-L*np.round(d0/L)); sy+=G*(d1-L*np.round(d1/L)); sz+=G*(d2-L*np.round(d2/L)); sl+=G*np.log10(max(dens[j],1e-2))
                    X=x+sx; Y=y+sy; Z=z+sz; s=.05+.55*ss(.5,1.8,sl); s*=.35+1.3*h3(i*131+k,6)**2; an=6.2832*h3(i*131+k,7); rr=np.sqrt(-2*np.log(h3(i*131+k,8)+1e-7)); an2=6.2832*h3(i*131+k,9); X+=s*rr*np.cos(an); Y+=s*rr*np.sin(an); Z+=s*rr*np.cos(an2)   # 密处早已搅匀，散开插值留下的折痕
                    p=(M[0,0]*X+M[0,1]*Y+M[0,2]*Z)*g; q_=(M[1,0]*X+M[1,1]*Y+M[1,2]*Z)*g; h=(M[2,0]*X+M[2,1]*Y+M[2,2]*Z); keep=min(max((H+3-abs(h))/6,0.),1.)
                    if own: keep=layers(p,q_,h,T,B)
                    h*=g; r=np.sqrt(p*p+q_*q_)+1e-6; u_=ss(ring[0],ring[1],r) if ring[1]>0 else 1.; keep*=1-ss(ring[2],ring[3],r); h_=h3(i*131+k,4)
                    if h3(i*131+k,5)>u_ or h_>keep: continue
                    if cap[t]+n>=cap[t+1]: break
                    A=RS-off; th=r/RS; rh=(A-(0. if own else h))*np.sin(th); o=cap[t]+n; O[o,0]=p/r*rh; O[o,1]=q_/r*rh; O[o,2]=RS-A*np.cos(th)+h if own else RS-(A-h)*np.cos(th); O[o,3]=sl; n+=1
        cnt[t]=n
    return O,cnt
TAB=tables()
def level(z,M,c0,g,H,off,ring,nc,est,own=False):
    t0=time.time(); pos,dens,L=z; N=round(len(pos)**(1/3)); cp=copies(M,c0,L,ring[3]/g+3,255. if own else H+4); nt=16; cap=np.linspace(0,int(est),nt+1).astype(np.int64); o,c=pick(pos,dens,N,L,M.astype(np.float64),c0.astype(np.float64),cp,float(g),float(H),float(off),np.array(ring,np.float64),nc,cap,own,TAB,np.array(nearby.V[0][0])); o=np.concatenate([o[cap[t]:cap[t]+c[t]] for t in range(nt)]); print(f'弧长 {ring} 放大 {g} 深 {off}：{len(o)/1e6:.1f} 百万点，最满 {(c/np.diff(cap)).max():.2f}，副本 {len(cp)}，{time.time()-t0:.0f} 秒',flush=True); return o
@njit(parallel=True)
def LK(T,x,y):
    o=np.empty(len(x),np.float32)
    for i in prange(len(x)): o[i]=look(T,x[i],y[i])
    return o
@njit(fastmath=True)
def bi(F,x,y): # 画面上的流向；F 每格 2.5 Mpc
    n=F.shape[0]; u=min(max(x/2.5+n//2,0.),n-1.001); v=min(max(y/2.5+n//2,0.),n-1.001); i=int(u); j=int(v); f=u-i; g=v-j; a=(F[i,j]*(1-f)+F[i+1,j]*f)*(1-g)+(F[i,j+1]*(1-f)+F[i+1,j+1]*f)*g; return a[0],a[1]
@njit(fastmath=True)
def near(Q,H,NX,x,y,d,skip,n0): # 附近 d 以内有没有别的线（skip 以后的点是自己刚走过的，不算）
    c=int(d/1.)+1; i=int(x+160); j=int(y+160)
    for a in range(max(i-c,0),min(i+c+1,320)):
        for b in range(max(j-c,0),min(j+c+1,320)):
            k=H[a,b]
            while k>=0:
                if not (n0<=k and k>=skip) and (Q[k,0]-x)**2+(Q[k,1]-y)**2<d*d: return True
                k=NX[k]
    return False
@njit
def even(F,D,RD,seed,cap=1200000):
    """疏密均匀的流线（Jobard、Lefer 1997 的做法）：一条线走到离别的线太近就停，所以哪里都不会挤成一片。从疏到密分几级，密的一级只填疏的一级留下的空"""
    np.random.seed(seed); Q=np.empty((cap,2)); NX=np.empty(cap,np.int64); H=np.full((320,320),-1); m=0; S=[]; h=.4
    for l in range(len(D)):
        d,R=D[l],RD[l]
        for q in range(int(60*(R/d)**2)):
            r=R*np.sqrt(np.random.random()); a=6.2832*np.random.random(); x0,y0=r*np.cos(a),r*np.sin(a)
            if near(Q,H,NX,x0,y0,d,cap,cap): continue
            T=np.empty((1600,2)); n=0; B=np.empty((800,2)); nb=0; n0=m
            for sg in (-1,1):
                x,y=x0,y0
                for i in range(800):
                    u,v=bi(F,x,y); s=np.sqrt(u*u+v*v)
                    if s<.18: break
                    u2,v2=bi(F,x+sg*h*.5*u/s,y+sg*h*.5*v/s); s2=np.sqrt(u2*u2+v2*v2)+1e-9; x+=sg*h*u2/s2; y+=sg*h*v2/s2
                    if x*x+y*y>158*158 or near(Q,H,NX,x,y,d*.52,cap,cap): break
                    if sg<0: B[nb]=(x,y); nb+=1
                    else: T[n]=(x,y); n+=1
            if (n+nb)*h<3.2*d: continue
            P=np.empty((n+nb+1,2)); 
            for i in range(nb): P[i]=B[nb-1-i]
            P[nb]=(x0,y0); P[nb+1:]=T[:n]
            for i in range(len(P)):
                if m>=cap: break
                Q[m]=P[i]; a=int(P[i,0]+160); b=int(P[i,1]+160); NX[m]=H[a,b]; H[a,b]=m; m+=1
            S.append((P,l))
    return S
def flows(X,dens,L,n=125,R=118.,sm=5.):
    """本动速度流：近处物质的引力把星系往哪里带。取以我们为中心、半径 R 的球里的密度起伏，平滑后解出位移场（线性理论，与速度成正比），整片的平移另按实测定。
    流痕是这个流场在我们这一层（深度零附近）里的流线，切成一段段彗星似的笔触：头朝着去的方向，尾渐渐没掉。拉尼亚凯亚是顺着流走、最后汇到矩尺座–半人马一带的那片区域，只由走向看出来，不画边界，也不分两种颜色。
    返回 每段 25 个点的路径，和每段的 亮度、离汇聚处多近、所在那一级的线距"""
    c=L/n; h=np.histogramdd((X-nearby.MID+L/2)%L,bins=n,range=[[0,L]]*3)[0].astype(np.float32); h=h/h.mean()-1; g=(np.arange(n)+.5)*c-L/2; G=[g+m for m in nearby.MID]; r=np.sqrt(G[0][:,None,None]**2+G[1][None,:,None]**2+G[2][None,None,:]**2)
    k=[2*np.pi*np.fft.fftfreq(n,c),2*np.pi*np.fft.fftfreq(n,c),2*np.pi*np.fft.rfftfreq(n,c)]; k2=k[0][:,None,None]**2+k[1][None,:,None]**2+k[2][None,None,:]**2; h=sf.irfftn(sf.rfftn(h)*np.exp(-k2*sm*sm/2),s=h.shape); h=np.minimum(h,4.)*(1-np.clip((r-R+20)/40,0,1)); k2[0,0,0]=1; hk=sf.rfftn(h); hk[0,0,0]=0
    U=np.stack([sf.irfftn(1j*q*hk/k2,s=h.shape) for q in (k[0][:,None,None],k[1][None,:,None],k[2][None,None,:])],-1); from scipy.ndimage import map_coordinates as mc; at=lambda P:np.stack([mc(U[...,a],((P-nearby.MID+L/2)/c-.5).T,order=1,mode='nearest') for a in range(3)],-1)      # 位移 ψ=ik δ/k²
    ga=.6*nearby.P['norma']+.4*nearby.P['centaurus']; U+=ga/np.linalg.norm(ga)*3.2-at(np.zeros((1,3)))[0]      # 整片的平移由更远处的物质决定，这个小范围算不出来，按实测定：银河正朝巨引源那边走
    q=(np.arange(131)-65)*2.5; x,y=np.meshgrid(q,q,indexing='ij'); F=sum(np.exp(-(z/9.)**2)*at(np.stack([x.ravel(),y.ravel(),np.full(x.size,-4.+z)],-1))[:,:2] for z in (-12.,-8.,-4.,0.,4.,8.,12.)).reshape(131,131,2)/sum(np.exp(-(z/9.)**2) for z in (-12.,-8.,-4.,0.,4.,8.,12.)); print('银河处的流向',at(np.zeros((1,3)))[0].round(1),'；汇聚处',ga.round(0))
    S=even(F.astype(np.float64),np.array([9.,4.5,2.25,1.15]),np.array([155.,150.,105.,55.]),11); r=np.random.default_rng(6); T,W=[],[]
    for P,l in S:
        d=(9.,4.5,2.25,1.15)[l]; a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; s=-r.uniform(0,3)*d; b=np.exp(r.normal(-.1,.45))
        while s<a[-1]-d:
            e=s+d*r.uniform(4.,9.); u=np.linspace(max(s,0),min(e,a[-1]),25); p=np.stack([np.interp(u,a,P[:,i]) for i in (0,1)],-1); T.append(np.c_[p,np.full(25,-4.)]); m=p[12]; v=np.linalg.norm(m-ga[:2]); q=np.hypot(*m); W.append((b*np.exp(r.normal(0,.35))*(1-np.clip((q-70)/85,0,1))**1.3*np.clip((np.hypot(*(m-nearby.V[0][0][:2]))-46)/30,0,1)*(.65+.5*np.exp(-(v/50)**2)),np.exp(-(v/42.)**2),d)); s=e-d*r.uniform(.3,1.6)
    print('流线',len(S),'条，笔触',len(T),'段'); return np.array(T,np.float32),np.array(W,np.float32)
if __name__=='__main__':
    ld=lambda f:(lambda z:(z['pos'],z['dens'],float(z['L'])))(np.load(f)); w=ld(sys.argv[1]); pos,dens,L=w; O=L/2-nearby.MID; P,D,A,K=[],[],[],[]      # O：太阳在盒子里的位置
    def add(o,area,k,mult=None): P.append(o[:,:3]); D.append(o[:,3].astype(np.float16)); A.append((np.full(len(o),area) if mult is None else area/mult).astype(np.float32)); K.append(np.full(len(o),k,np.int8))
    nb=lambda z:len(z[0])/z[2]**3
    # 微调：模拟里每个团离它的真实位置还差一两个兆秒差距，把周围一小片轻轻挪过去
    X=pos-O; X-=L*np.round((X-nearby.MID)/L); big={k:v for k,v in nearby.C.items() if v[3]>=.9 and k not in ('a3556','a2152','a2197','awm7')}; Q,DQ,miss=[],[],[]
    for k in big:
        q=nearby.P[k]; i=np.where((np.abs(X-q)<9.).all(1))[0]; i=i[((X[i]-q)**2).sum(1)<81]; e=X[i[np.argsort(-dens[i])[:max(len(i)//25,30)]]]; c=np.median(e,0); c=e[((e-c)**2).sum(1)<9].mean(0) if (((e-c)**2).sum(1)<9).any() else c; ok=np.linalg.norm(q-c)<6.; Q.append(c if ok else q); DQ.append((q-c)*ok); miss+=[] if ok else [k]
    Q,DQ=np.array(Q,np.float32),np.array(DQ,np.float32); print('微调平均 %.1f Mpc；模拟里没长到位、另补一团的：'%np.linalg.norm(DQ,axis=1).mean(),miss); s0=np.zeros((len(X),1),np.float32); dx=np.zeros_like(X)
    for c,d in zip(Q,DQ): i=np.where((np.abs(X-c)<27).all(1))[0]; g=np.exp(-((X[i]-c)**2).sum(1)/(2*9.**2))[:,None]; s0[i]+=g; dx[i]+=g*d
    X+=dx/np.maximum(s0,1); w=((X+O).astype(np.float32),dens,L); del dx,s0
    trails=flows(X,dens,L)
    q=(np.hypot(X[:,0],X[:,1])<5)&(np.abs(X[:,2])<30); print('银河周围五兆秒差距内的粒子',q.sum())
    nc=5; o=level(w,np.eye(3),O,1.,22.,0.,(0.,0.,190.,245.),nc,130e6,own=True); r=np.hypot(o[:,0],o[:,1])
    m=6*np.clip((62/np.maximum(r,1))**1.58,1/6,1); x,y=o[:,0],o[:,1]; e=1-np.clip((r-80)/70,0,1); hw=LK(TAB[1],x,y); T=2*hw+64*e*e*(3-2*e); add(o,1/(nb(w)*44.*(T/44.)**.55*nc),0,m)
    near=np.stack([o[r<150][:,0],o[r<150][:,1],o[r<150][:,3]],1)[::2]
    def lump(n,R,c,ax,top,seed): # 模拟里最近两个团的核心不够锐，再补一团细的
        g=np.random.default_rng(seed); R=R*np.sqrt((1-g.random(n)*.9996)**(-1/1.05)-1); R=np.minimum(R,8.); v=g.normal(size=(n,3)); v/=np.linalg.norm(v,axis=1)[:,None]; q=v*R[:,None]*ax+c; return np.concatenate([q,np.clip(top-1.1*np.log10(1+R/.36)+g.normal(0,.1,n),.4,3.)[:,None]],1).astype(np.float32)
    one=1/(nb(w)*44.*nc*8); [add(lump(int(26000*nearby.C[k][3]),.8,nearby.P[k],[1.1,.9,1.],2.1,len(k)*7+ord(k[-1])),one,0) for k in miss if k!='virgo']; add(lump(300000,.42,nearby.P['coma'],[1.2,.85,1.],2.9,41),one,0)
    for a,d,n,R in ((187.706,12.391,10000,.45),(186.45,12.95,3500,.3),(187.445,8.,7000,.5),(190.7,11.5,2400,.3)): add(lump(n,R,nearby.film(a,d,d=16.5),[1.,1.,1.6],2.3,int(a)),one,0)
    del w,pos,dens; z=ld(sys.argv[2]); B=nb(z); rot=lambda *a:Rot.from_euler('xyz',a).as_matrix(); L=z[2]; cc=lambda *a:np.array(a)*L
    for k,(M,c,g,H,off,ring,nc,est) in enumerate([(rot(.61,1.03,.37),cc(.13,.41,.27),1.5,18.,0.,(190.,245.,380.,470.),6,20e6),(rot(1.71,.43,2.1),cc(.63,.21,.77),2.4,15.,0.,(380.,470.,680.,840.),6,24e6),(rot(.31,2.03,1.2),cc(.33,.71,.47),3.4,13.,0.,(680.,840.,EDGE-9,EDGE),7,26e6),
        (rot(2.1,.7,.9),cc(.93,.51,.67),2.0,14.,-190.,(0.,0.,600.,780.),1,8e6),(rot(.9,1.9,.2),cc(.23,.51,.87),3.2,13.,-420.,(0.,0.,950.,1100.),1,10e6),(rot(1.2,.2,1.7),cc(.43,.91,.07),3.0,14.,-200.,(600.,780.,950.,1100.),1,10e6)]):
        o=level(z,M,c,g,H,off,ring,nc,est); add(o,g*g/(B*2*H*nc),0 if k<3 else 2 if k==4 else 1)
    P=np.concatenate(P); j=np.random.default_rng(1).permutation(len(P)); np.savez(sys.argv[3],p=P[j].astype(np.float32),d=np.concatenate(D)[j],a=np.concatenate(A)[j],k=np.concatenate(K)[j],near=near.astype(np.float32),trail=trails[0],trail_w=trails[1]); print(len(P)/1e6,'百万点')
