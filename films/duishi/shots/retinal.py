"""视黄醛转身。视黄醛按真实键长键角搭出，躺在视蛋白七根螺旋围成的口袋里；密度画成冷冻电镜那样柔软的电子密度面，由一盏侧光照亮。
光子的波长是分子的几百倍，所以它不是飞来的光球，而是整个画面一次均匀的明暗起伏。随后第 11、12 号碳之间的双键在约 200 飞秒内扭转，
弯着的链猛地伸直，周围的蛋白随之一震，再慢慢安顿下来。长度单位：埃。"""
import numpy as np, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
import retinal_mol as mol
LOOK={'retinal':[[0,{'ev':-.2,'contrast':1.22}],[2.5,{'ev':-.05,'contrast':1.2}],[10,{'ev':.1,'contrast':1.18}]]}
E=lambda a,b,t:float(lens.sm(a,b,t))
FLASH=(1.7,2.6,3.6); TWIST=4.58   # 明暗起伏的起、峰、止；扭转开始的时刻（秒）
HX=np.array([(1.95,.25),(1.25,-.95),(.15,-.55),(.35,-1.75),(-1.15,-1.35),(-1.45,.25),(-.15,.95)])*10   # 七根螺旋在胞质面的位置，与下一段相同
def align(Y,X,w): # 加权刚体叠合：两端尽量不动，动的是中间
    w=w/w.sum(); a,b=w@Y,w@X; U,_,V=np.linalg.svd((Y-a).T@((X-b)*w[:,None])); d=np.sign(np.linalg.det(U@V)); R=U@np.diag([1,1,d])@V; return (Y-a)@R+b
@ti.data_oriented
class Pocket(Silver):
    def __init__(s,na,nl,bo,*a,**k):
        super().__init__(*a,**k); s.na=na; s.nl=nl; s.nb=len(bo); s.A=ti.Vector.field(4,ti.f32,na); s.X=ti.Vector.field(4,ti.f32,nl); s.N3=ti.Vector.field(3,ti.f32,nl); s.B=ti.Vector.field(2,ti.i32,s.nb); s.B.from_numpy(np.array(bo,np.int32))
        s.g0=(200,124,108); s.h0=.125; s.G0=ti.field(ti.f32,s.g0); s.g1=(176,108,96); s.h1=.30; s.G1=ti.field(ti.f32,s.g1); s.P=ti.field(ti.f32,10); s.c0=ti.Vector.field(3,ti.f32,())
    @ti.kernel
    def ligand(s): # 配体：σ 骨架加 π² 云
        n=v3(s.g0[0],s.g0[1],s.g0[2])
        for I in ti.grouped(s.G0):
            P=(I.cast(ti.f32)+.5-n/2)*s.h0+s.c0[None]; pi=0.; sg=0.
            for i in range(s.nl):
                d=P-v3(s.X[i][0],s.X[i][1],s.X[i][2]); r2=d.dot(d)
                if r2<14.: r=ti.sqrt(r2+1e-4); pi+=s.X[i][3]*d.dot(s.N3[i])*ti.exp(-r*2.05)*4.3; sg+=ti.exp(-r2/.62)
            for j in range(s.nb):
                a=s.X[s.B[j][0]]; b=s.X[s.B[j][1]]; A=v3(a[0],a[1],a[2]); c=v3(b[0],b[1],b[2])-A; d=P-A-c*sat((P-A).dot(c)/c.dot(c)); sg+=ti.exp(-d.dot(d)/.34)*.55
            s.G0[I]=pi*pi*s.P[1]+sg*s.P[2]
    @ti.kernel
    def protein(s):
        for I in ti.grouped(s.G1): s.G1[I]=0.
        n=v3(s.g1[0],s.g1[1],s.g1[2])
        for i in range(s.na):
            a=s.A[i]; q=v3(a[0],a[1],a[2])/s.h1+n/2-.5; c=ti.floor(q).cast(ti.i32); R=8
            for k in range((2*R+1)**3):
                o=ti.Vector([k%(2*R+1)-R,(k//(2*R+1))%(2*R+1)-R,k//((2*R+1)**2)-R]); J=c+o
                if J[0]>=0 and J[1]>=0 and J[2]>=0 and J[0]<s.g1[0] and J[1]<s.g1[1] and J[2]<s.g1[2]: d=(J.cast(ti.f32)-q)*s.h1; s.G1[J]+=a[3]*ti.exp(-d.dot(d)/s.P[7])
    @ti.func
    def tri(s,f,g,q): # 二次 B 样条取样：一阶导数连续，看不出网格
        n=v3(g[0],g[1],g[2]); c=ti.floor(q); w=q-c-.5; I=c.cast(ti.i32); r=0.
        if q.min()>2 and (n-q).min()>2:
            a=.5*(.5-w)**2; m=.75-w*w; z=.5*(.5+w)**2
            for i in range(27): x=i%3; y=(i//3)%3; k=i//9; r+=ti.select(x==0,a[0],ti.select(x==1,m[0],z[0]))*ti.select(y==0,a[1],ti.select(y==1,m[1],z[1]))*ti.select(k==0,a[2],ti.select(k==1,m[2],z[2]))*f[I+ti.Vector([x-1,y-1,k-1])]
        return r
    @ti.func
    def both(s,P): return v2(s.tri(s.G0,s.g0,(P-s.c0[None])/s.h0+v3(s.g0[0],s.g0[1],s.g0[2])/2),s.tri(s.G1,s.g1,P/s.h1+v3(s.g1[0],s.g1[1],s.g1[2])/2))
    @ti.func
    def dens(s,p,px):
        w,T=s.P[0],s.P[3]; P=p*w; pw=px*w; n1=n3(P*.9+v3(0.,T*.3,0.),61); q=P+.16*n1; e=.22+.8*pw; a=s.both(q); b=s.both(q+e*v3(-.803,.421,.421)); f=n3(P*2.3+v3(0.,0.,T*.5),62)*sat(1.7-pw*7.); g=ti.max(1-ti.abs(n3(P*3.1+v3(T*.4,0.,0.),63))*2.,0.)**3*sat(1.7-pw*9.)
        lig=ss(.28,.95,a[0])*(.55+.55*g+.25*f)*(.5+.5*ss(.6,1.8,a[0])); cut=1-ss(s.P[4]-1.5,s.P[4]+1.5,P[2]+1.2*n1); pro=ss(.50,1.15,a[1])*(.40+.32*g+.18*f+.30*ss(1.2,2.8,a[1]))*cut; haze=(.075+.07*n1)*ss(.01,.35,a[1])*cut+.02*ss(.02,.2,a[0])
        d=lig*s.P[5]+pro*s.P[6]+haze; m=(a[0]-b[0])/(e*(.45+a[0]*.9))*lig*s.P[5]+(a[1]-b[1])/(e*(.35+a[1]*.6))*pro*s.P[6]; return v2(d,ti.max(ti.min(m/(d+1e-4),1.),-1.))
class Retinal(Shot):
    def setup(s):
        lumen.init(); X0,Z,B,ph,nn=mol.scene(0.); X1=mol.scene(1.)[0]; s.X0,s.B,s.ph,s.nn0=X0,B,ph,nn; i={n:k for k,n in enumerate(mol.NAMES)}; w=np.full(len(X0),.05); w[[i[n] for n in ('C1','C2','C3','C4','C5','C6','C16','C17','C18')]]=1.; w[[i[n] for n in ('N','CE','CD','CG')]]=2.2; s.wt=w
        path=np.concatenate([s.pose(x)[0] for x in np.linspace(0,1,6)]); r=np.random.default_rng(5); A=[]; H=HX-HX.mean(0)+np.array([1.,2.]); H=H*1.08;
        for h in range(7): # 每根螺旋：主链在半径 2.3 埃处，侧链向外伸 2 到 5 个原子
            for k in range(-11,12):
                z=k*1.5; a=np.radians(100)*k+h; u=np.array([np.cos(a),np.sin(a),0]); c=np.array([*H[h],z])+np.array([.10,.06,0])*z*np.sin(h*2.); A+=[(*(c+2.3*u),1.),(*(c+1.6*np.array([np.cos(a+.9),np.sin(a+.9),0])+[0,0,.7]),.9),(*(c+2.0*np.array([np.cos(a-.8),np.sin(a-.8),0])+[0,0,-.7]),.9)]; v=u.copy(); q=c+2.3*u
                for m in range(r.integers(1,5)): v=v+r.normal(0,.55,3); v/=np.linalg.norm(v); q=q+1.52*v; A.append((*q,.95))
        for m in range(420): # 螺旋之间挤满的侧链和环区，越深越密，透过缝隙看得见下一层
            q=np.array([*(r.uniform(-1,1,2)*[18.,14.]),-13+23*r.random()**1.7]); v=r.normal(0,1,3); v/=np.linalg.norm(v)
            if np.hypot(q[0]/18.5,q[1]/14.5)>1 or np.min(np.hypot(*(H-q[:2]).T))<4.4: continue
            for _ in range(r.integers(2,6)): A.append((*q,.90)); v=v+r.normal(0,.6,3); v/=np.linalg.norm(v); q=q+1.5*v
        A=np.array(A); d=np.min(np.linalg.norm(A[:,None,:3]-path[None],axis=-1),axis=1); A=A[d>3.0]
        g=[(x*4.9+(y%2)*2.45,y*4.25) for y in range(-7,8) for x in range(-8,9)]; g=np.array(g)+r.normal(0,.45,(len(g),2)); dm=np.min(np.linalg.norm(g[:,None]-H[None],axis=-1),axis=1); inside=np.hypot(g[:,0]/17.,g[:,1]/13.)<1; g=g[(dm>7.4)&~inside]          # 周围的脂质尾链，端面朝着镜头
        L=np.array([(x+.6*np.sin(k*.7+x),y+.6*np.cos(k*.9+y),k*1.27,.62) for x,y in g for k in range(-10,11)]); s.A0=np.concatenate([A,L]).astype(np.float64); n=len(s.A0); s.jf=r.uniform(.6,1.4,(n,3)); s.jp=r.uniform(0,6.28,(n,3)); s.d0=np.linalg.norm(s.A0[:,None,:3]-X0[None],axis=-1)
        s.v=Pocket(n,len(X0),B,s.W,s.ctx.H,zh=.42,steps=int(np.clip(90+90*s.W/1920,90,210)))
    def pose(s,iso): # 扭到 iso 时的坐标：环和赖氨酸两端尽量不动
        X=align(mol.scene(iso)[0],s.X0,s.wt) if iso>1e-6 else s.X0; i={n:k for k,n in enumerate(mol.NAMES)}; nn=np.zeros_like(X); last=None
        for n in mol.PI:
            k=i[n]; nb=[X[b if a==k else a]-X[k] for a,b in s.B if k in (a,b)]; v=mol.norm(np.cross(nb[0],nb[1])) if len(nb)>1 else last
            if last is not None and v@last<0: v=-v
            if last is None and v@s.nn0[k]<0: v=-v
            nn[k]=v; last=v
        return X,nn
    def iso(s,t): # 约 0.45 秒扭过去，略过头，再衰减着晃几下
        u=t-TWIST; return 0. if u<=0 else float(lens.sm(0,.42,u))+.09*np.exp(-u/.55)*np.sin(u*11.)*float(lens.sm(.25,.5,u))
    def frame(s,t,w):
        f=w/1e-10; T=s.shot['t0']+t; k=s.iso(t); X,nn=s.pose(k); u=max(t-TWIST-.12,0.); jit=lambda n,a:a*np.sin(T*np.pi*2*.9*s.jf[:n]+s.jp[:n]); X=X+jit(len(X),.05); s.v.X.from_numpy(np.concatenate([X,s.ph[:,None]],1).astype(np.float32)); s.v.N3.from_numpy(nn.astype(np.float32)); s.v.c0[None]=ti.Vector((X.max(0)+X.min(0))/2.)
        A=s.A0.copy(); r=np.linalg.norm(A[:,:3]-X[12],axis=1); e=(A[:,:3]-X[12])/r[:,None]; dX=X-s.X0; near=np.exp(-(s.d0/3.4)**2); push=(near[...,None]*dX[None]).sum(1)/(near.sum(1)[:,None]+.6); wave=np.exp(-((r-17.*u)/4.)**2)*np.exp(-u*1.5)*(u>0)*1.3; ring=.42*np.exp(-u*1.6)*np.sin(np.maximum(u-r/17.,0)*13.)*np.exp(-r/14.)*(u>0)
        A[:,:3]+=jit(len(A),.13)+push*.62*(1-.25*np.exp(-u*2.))+e*(wave+ring)[:,None]; s.v.A.from_numpy(A.astype(np.float32))
        pi=1-E(6.,10.,f)*.75; cut=2.4+11.*E(13.,27.,f)
        for i,x in enumerate((f,1.15*pi,.06+.62*E(5.2,8.5,f),T*.8,cut,1.,E(4.6,8.,f),.95+.30*E(11.,27.,f))): s.v.P[i]=float(x)
        s.v.ligand(); s.v.protein(); a,b,c=FLASH; fl=(E(a,b,t)*(1-E(b,c,t))); im=s.v.render(sig=13.+5.*E(8.,20.,f),key=2.3-.75*E(12.,24.,f),amb=.10,ms=.18,rim=.7,zf=.0,coc=.022,fog=2.0,lam=.85,lsig=9.+3.*E(8.,20.,f)); Xg,Yg=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.ctx.H)); base=.014*(1.1-.45*np.hypot(Xg+.25,Yg))
        return silver((im[...,0]+base*im[...,3]+.035*fl)*(1+1.15*fl))
make=Retinal
