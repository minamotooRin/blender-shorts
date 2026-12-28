"""电子云的体积。画的是径向概率密度 r²|ψ|²：它在原子核处为零，所以核独自悬在黑暗里；往外先是 1s 的一层壳，隔一圈暗隙，再是 2s2p 的一层。
波函数用碳原子 ³P 基态的罗特汉–哈特里–福克斯莱特展开（Clementi 与 Roetti 1974）。这套系数归一、正交，代回去自己积分出的总能量是 -37.6886 哈特里、位力比 -2.0000，与已知的哈特里–福克能量一致；
峰在 .092 埃（1s 壳）和 .644 埃（2s2p 壳），暗隙在 .33 埃，2s 的节面在 .199 埃。
正中是视黄醛的第 11 号碳，sp² 杂化：三瓣在分子平面里，两瓣指向相邻的碳、一瓣指向氢；另外两瓣是平面上下的 π 云。σ 键、π 键按原子轨道线性组合叠加，π 的键级由休克尔方法算出，所以相邻的瓣会真的连成一条。
几条价轨道的概率密度不是相加，而是平方和再开方，偏向最浓的那一条：直接相加按温泽尔德定理正好是球对称的，看不出瓣。密度到不透明度取幂，等密度面的形状、峰和节点都不变。
没有随机数：细薄的层理全部沿着等密度面，每一层是密度相差同样倍数的面。云不发光，只由一盏硬侧光照亮，光走到每一点之前先穿过挡在路上的云。长度单位：埃。"""
import numpy as np, taichi as ti; from math import factorial
from shortkit.tix import *; import retinal_mol as mol
A0=.529177; RT=4.; NT=2048      # 径向表的长度（埃）和格数
HF={'s':([1,1,2,2,2,2],[5.43599,9.48256,1.05749,1.52427,2.68435,4.20096]),'p':([2]*4,[.98073,1.44361,2.60051,6.51003]),
    '1s':('s',[.93262,.06931,.00083,-.00176,.00559,.00382]),'2s':('s',[-.20814,-.01071,.08099,.75045,.33549,-.14765]),'2p':('p',[.28241,.54697,.23195,.01025])}
def radial(o,r): # 约化径向函数 P=rR 与它对埃的导数，r 以玻尔半径计
    k,c=HF[o]; f=[(a*(2*z)**(n+.5)/np.sqrt(factorial(2*n))*np.exp(-z*r),n,z) for a,n,z in zip(c,*HF[k])]; return sum(a*r**n for a,n,z in f),sum(a*(n*r**(n-1)-z*r**n) for a,n,z in f)/A0
PK,PV=6.03,2.24      # 1s 壳（两个电子）和 sp² 一瓣的峰值，用来归一
KEYL=np.array([-.80,.50,.36]); KEYL=KEYL/np.linalg.norm(KEYL)      # 侧光：与后面凝胶的侧光同一个方向
CAM=1.7      # 镜头离焦面几个画面宽，与凝胶相同：先在壳里面，再从壳里退出来，所以壳从四边包进来
SG,PG=.42,1.6      # 几类轨道各占多重：两核之间的 σ 键压低，它在分子平面里，压在正中会挡住原子核；平面上下的 π 云抬高，接下来的分子由它连成
def links(): # 分子里离正中不远的碳：σ 键、π 键级、没有接碳的那一瓣（指向氢）
    X,_,B,ph,nn=mol.scene(0.); P=np.flatnonzero(ph>0); H=np.zeros((len(P),)*2); j={a:k for k,a in enumerate(P)}
    for a,b in B:
        if a in j and b in j: H[j[a],j[b]]=H[j[b],j[a]]=np.exp((1.40-np.linalg.norm(X[a]-X[b]))/.12)
    H[j[mol.NAMES.index('N')],j[mol.NAMES.index('N')]]=1.5; v=np.linalg.eigh(-H)[1][:,:len(P)//2]; D=2*v@v.T
    return X,nn,ph,[(a,b,.60,float(D[j[a],j[b]]) if a in j and b in j else 0.) for a,b in B]
@ti.data_oriented
class Orbitals:
    NA,NB=14,16
    def __init__(s,W,H):
        s.W,s.H=W,H; q=float(np.clip(W/1920,.2,1.)); s.gn=(int(64+112*q),int((64+112*q)*max(H/W,.3)+6),int(56+56*q)); s.steps=int(90+130*q); f3=lambda n:ti.Vector.field(3,ti.f32,n)
        s.tab=ti.Vector.field(6,ti.f32,NT); s.X=ti.Vector.field(4,ti.f32,s.NA); s.N=ti.Vector.field(4,ti.f32,s.NA); s.O=ti.Vector.field(4,ti.f32,s.NA); s.B=ti.Vector.field(4,ti.f32,s.NB); s.Lt=ti.field(ti.f32,s.gn); s.P=ti.field(ti.f32,16); s.img=ti.Vector.field(2,ti.f32,(H,W)); s.n=ti.field(ti.i32,2)
        r=np.arange(NT)/(NT-1)*RT/A0; T=[radial(o,np.maximum(r,1e-9)) for o in ('1s','2s','2p')]; s.tab.from_numpy(np.stack([*[a for a,_ in T],*[b for _,b in T]],-1).astype(np.float32)); s.mol=links()
        # P：0 画面宽 1 1s 壳的浓度 2 价层的浓度 3 层理的相位 4 层理的深浅 5 幂 6 幂（价层） 7 照亮的那一片有多厚 8 影子里的补光 9 影子有多硬
    def atoms(s,T,w): # 摆好这一刻的原子。远处的原子随画面放宽才参与，参与前权重为零
        X,nn,ph,B=s.mol; X=X+mol.wobble(T,len(X)); d=np.linalg.norm(X,axis=1); k=np.argsort(d)[:s.NA]; i={a:j for j,a in enumerate(k)}; g=np.clip((w*1.15+1.0-d[k])/.7,0,1); g=g*g*(3-2*g); g[d[k]<.1]=1.; B=[(i[a],i[b],p,q) for a,b,p,q in B if a in i and b in i][:s.NB]; near={j:[] for j in range(len(k))}
        for a,b,_,_ in B: u=X[k[b]]-X[k[a]]; u=u/np.linalg.norm(u); near[a].append(u); near[b].append(-u)
        O=np.zeros((s.NA,4),np.float32)
        for j,v in near.items():
            if ph[k[j]]>0 and len(v)==2: o=-(v[0]+v[1]); O[j]=[*(o/np.linalg.norm(o)),.6]
        s.X.from_numpy(np.c_[X[k],g].astype(np.float32)); s.N.from_numpy(np.c_[nn[k],ph[k]].astype(np.float32)); s.O.from_numpy(O); b=np.zeros((s.NB,4),np.float32); b[:len(B)]=B; s.B.from_numpy(b); s.n[0]=int((g>0).sum()); s.n[1]=len(B); return X[k],g
    @ti.func
    def orb(s,P,i): # 第 i 个原子：(方向, 距离)，和六个径向值
        d=P-v3(s.X[i][0],s.X[i][1],s.X[i][2]); r=ti.max(d.norm(),1e-5); q=ti.min(r/RT,.9995)*(NT-1); k=ti.cast(q,ti.i32); f=q-k; return v4(d[0]/r,d[1]/r,d[2]/r,r),(s.tab[k]*(1-f)+s.tab[k+1]*f)*(1. if r<RT else 0.)
    @ti.func
    def lobe(s,e,r,u,d,cs,cp): # 一瓣的振幅 cs·P2s + cp·P2p·cosθ 和它的梯度
        c=e.dot(d); return cs*u[1]+cp*u[2]*c,e*(cs*u[4]+cp*u[5]*c)+(d-e*c)*(cp*u[2]/r)
    @ti.func
    def rho(s,P): # 1s 壳与价层的径向概率密度（各以峰值为 1）和梯度
        K=0.; KG=v3(0.); G=1e-9; GG=v3(0.); pi=0.; pg=v3(0.)
        for i in range(s.n[0]):
            g=s.X[i][3]; E,u=s.orb(P,i); r=E[3]
            if r<RT:
                e=v3(E[0],E[1],E[2]); K+=2*g*u[0]*u[0]; KG+=e*(4*g*u[0]*u[3])
                if s.N[i][3]>0.: a,b=s.lobe(e,r,u,v3(s.N[i][0],s.N[i][1],s.N[i][2]),0.,1.7321); pi+=g*a*a; pg+=2*g*a*b
                if s.O[i][3]>0.: a,b=s.lobe(e,r,u,v3(s.O[i][0],s.O[i][1],s.O[i][2]),.57735,1.41421); g*=s.O[i][3]; q=g*a*a; G+=q*q; GG+=q*2*g*a*b
        for j in range(s.n[1]):
            a=ti.cast(s.B[j][0],ti.i32); b=ti.cast(s.B[j][1],ti.i32); xa=v3(s.X[a][0],s.X[a][1],s.X[a][2]); xb=v3(s.X[b][0],s.X[b][1],s.X[b][2]); g=s.X[a][3]; h=s.X[b][3]
            if g+h>0. and ((xa+xb)*.5-P).norm()<RT*.8:
                E,u=s.orb(P,a); F,v=s.orb(P,b); e=v3(E[0],E[1],E[2]); f=v3(F[0],F[1],F[2]); d=(xb-xa).normalized(); m,mg=s.lobe(e,E[3],u,d,.57735,1.41421); n,ng=s.lobe(f,F[3],v,-d,.57735,1.41421); c=2*s.B[j][2]*g*h; q=SG*(g*m*m+h*n*n+c*m*n)
                if q>0.: G+=q*q; GG+=q*SG*(2*g*m*mg+2*h*n*ng+c*(m*ng+n*mg))
                if s.B[j][3]!=0.: m,mg=s.lobe(e,E[3],u,v3(s.N[a][0],s.N[a][1],s.N[a][2]),0.,1.7321); n,ng=s.lobe(f,F[3],v,v3(s.N[b][0],s.N[b][1],s.N[b][2]),0.,1.7321); c=2*s.B[j][3]*g*h; pi+=c*m*n; pg+=c*(m*ng+n*mg)
        pi=ti.max(pi,0.)*PG; pg*=PG; G+=pi*pi; GG+=pi*pg; V=ti.sqrt(G); return v4(KG[0],KG[1],KG[2],K)/PK,v4(GG[0]/V,GG[1]/V,GG[2]/V,V)/PV
    @ti.func
    def layer(s,d,dz,px,fr): # 层理：等密度面，每一层密度差同样的倍数。比一步或一个像素还薄的层自己淡掉
        l=ti.log(ti.max(d[3],1e-6))*1.4427; g=v3(d[0],d[1],d[2])/ti.max(d[3],1e-6)*1.4427; m=1.; A=s.P[4]
        for o in ti.static(range(2)):
            fp=ti.abs(g[2])*dz+g.norm()*px; a=A*ti.exp(-(3.*fr*fp)**2); c=.5+.5*ti.cos(6.28319*(fr*l+s.P[3]*(1+o))); m*=1+a*(c**7/.2095-1); fr*=3.; A*=.4
        return m
    @ti.func
    def slab(s,z): return (1-ss(s.P[7]*.50,s.P[7],-z))*(1-ss(s.P[7]*.25,s.P[7]*.66,z))      # 侧光是一片光幕，厚度随画面放宽，前沿离镜头远些，不挡住壳里的空处；光幕以外是黑的
    @ti.func
    def opac(s,K,V,mk,mv): # 不透明度：浓的壳身，外面再裹几层极淡的薄纱（层理主要在薄纱上）。键的中段两瓣叠加，封顶，免得挡住后面
        c=V/ti.pow(1+V**4,.25); return v2(s.P[1]*(ti.pow(K,s.P[5])*mix(1.,mk,.6)*.5+.45*ti.pow(K,2.3)*mk),s.P[2]*(ti.pow(c,s.P[6])*mix(1.,mv,.7)*.45+.40*ti.pow(c,1.6)*mv))
    @ti.func
    def med(s,P): K,V=s.rho(P); a=s.opac(K[3],V[3],1.,1.); return (a[0]+a[1])*s.slab(P[2])
    @ti.func
    def see(s,x,y,z): m=1-z/(CAM*s.P[0]); return v3(x*m,y*m,z)      # 画面坐标（埃）与纵深 → 位置：真实的近大远小
    @ti.kernel
    def light(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,n:ti.i32): # 光到每一处之前穿过多少云。直接沿光线求密度，不经过网格，影子不糊
        w=s.P[0]; L=v3(lx,ly,lz); a=.52*w; b=a*s.H/s.W+.02*w; c=s.P[7]
        for I in ti.grouped(s.Lt):
            p=s.see(((I[0]+.5)/s.gn[0]*2-1)*a,((I[1]+.5)/s.gn[1]*2-1)*b,((I[2]+.5)/s.gn[2]*2-1)*c); t=0.; h=.012*w; o=0.
            for k in range(n):
                q=p+L*(t+.5*h)
                if ti.abs(q[2])<c: o+=s.med(q)*h
                t+=h; h*=1.085
            s.Lt[I]=o*s.P[9]
    @ti.func
    def tau(s,x,y,z):
        w=s.P[0]; n=v3(s.gn[0],s.gn[1],s.gn[2]); q=v3(x/(.52*w)*.5+.5,y/(.52*w*s.H/s.W+.02*w)*.5+.5,z/s.P[7]*.5+.5)*n-.5; i=ti.floor(q); f=q-i; I=i.cast(ti.i32); r=0.; m=ti.Vector([s.gn[0]-1,s.gn[1]-1,s.gn[2]-1])
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=(f[0] if a else 1-f[0])*(f[1] if b else 1-f[1])*(f[2] if c else 1-f[2])*s.Lt[ti.max(ti.min(I+ti.Vector([a,b,c]),m),0)]
        return r
    @ti.kernel
    def march(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,key:ti.f32):
        w=s.P[0]; L=v3(lx,ly,lz); c=s.P[7]; n=s.steps; dz=2*c/n
        for y,x in s.img:
            px=w/s.W; X=(x+.5-s.W*.5)*px; Y=(s.H*.5-y-.5)*px; j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); T=1.; C=0.
            for k in range(n):
                z=c-(k+j)*dz; P=s.see(X,Y,z); K,V=s.rho(P); lit=s.slab(z); q=px+.010*ti.abs(z)
                if (K[3]+V[3])*lit>.02:
                    mk=s.layer(K,dz,q,1.); mv=s.layer(V,dz,q,2.); r=s.opac(K[3],V[3],mk,mv); a=r[0]*lit; b=r[1]*lit; o=a+b; u=1-ti.exp(-o*dz); g=v3(K[0],K[1],K[2])*(a/ti.max(K[3],1e-6))+v3(V[0],V[1],V[2])*(b/ti.max(V[3],1e-6)); N=-g/(g.norm()+1.5*o/w+1e-6); d=N.dot(L); t=s.tau(X,Y,z); lt=ti.exp(-t)+s.P[8]*ti.exp(-.25*t)
                    f=sat((d+.35)/1.35); e=1-ti.abs(N[2]); C+=T*u*key*lt*(.03+1.25*f*f+.5*e*e*sat(d+.5))*ti.exp(ti.min(z/w,0.)*.9); T*=1-u
                    if T<.01: break
            s.img[y,x]=v2(C,T)
_V={}
E=lambda a,b,x:float(np.clip((np.log(x)-np.log(a))/(np.log(b)-np.log(a)),0,1)); S_=lambda a,b,x:(lambda t:t*t*(3-2*t))(E(a,b,x))
def cloud(W,H,T,f,thin=1.,tight=0.):
    """画面宽 f 埃、全片第 T 秒的电子云：(光, 透过率, 各原子的位置和权重)。交给凝胶时 thin 从 1 降到 0（变稀），tight 从 0 升到 1（往密度最高处收紧）"""
    v=_V.get((W,H)) or _V.setdefault((W,H),Orbitals(W,H)); X,g=v.atoms(T,f); on=S_(.10,.75,f)*1.15
    for i,x in enumerate((f,5.*on*thin,1.05*S_(.30,1.3,f)*(1+(f/1.7)**3)**-.24*thin,.10*np.sin(T*.8),.95,4.,6.+8.*tight,(.36+.26*S_(.22,.75,f))*f,.02,2.6+1.6*(1-S_(.3,1.,f)))): v.P[i]=float(x)
    if on<=0: return np.zeros((H,W),np.float32),np.ones((H,W),np.float32),X,g      # 还在壳里的空处：什么都没有，不必算
    v.light(*map(float,KEYL),26); v.march(*map(float,KEYL),3.4); im=v.img.to_numpy(); return im[...,0],im[...,1],X,g
def speck(W,H,K,f,X,g): # 原子核：缩到一两个像素以下，只剩一个稳稳的光点。r 是核的真实大小（半径 2.4 飞米），接手时大小和总光量都与核本来的样子相接，此后光随画面放宽连续地减弱
    d=(2.1*max(K,.5)/W)**2; r=(4.8e-5/f)**2; x,y=np.meshgrid((np.arange(W)+.5)/W*2-1,(H-2*np.arange(H)-1)/W); a=(.95*d+.33*r)/(d+r)*(1+(f/.09)**2)**-.30; d+=r; o=np.zeros((H,W),np.float32)
    for p,q in zip(X,g):
        m=1/(1-p[2]/(CAM*f)) if p[2]<.6*f else 0.; u,v=p[0]*m/f*2,p[1]*m/f*2
        if q>0 and m>0 and abs(u)<1.05 and abs(v)<1.05*H/W: o+=(a*q*np.exp(-((x-u)**2+(y-v)**2)/d)).astype(np.float32)
    return o
