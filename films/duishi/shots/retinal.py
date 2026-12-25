"""视黄醛转身。视黄醛按真实键长键角搭出，躺在视蛋白七根螺旋围成的口袋里；密度画成高分辨率冷冻电镜那样的电子密度面：焦点落在分子链上，由一盏侧光照亮，前后的侧链按景深虚开。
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
        s.g0=(200,124,108); s.h0=.125; s.G0=ti.field(ti.f32,s.g0); s.g1=(176,108,96); s.h1=.30; s.G1=ti.field(ti.f32,s.g1); s.P=ti.field(ti.f32,14); s.o2=ti.field(ti.f32,(s.H,s.W)); s.c0=ti.Vector.field(3,ti.f32,())
    @ti.kernel
    def ligand(s): # 配体：σ 骨架加 π² 云
        n=v3(s.g0[0],s.g0[1],s.g0[2])
        for I in ti.grouped(s.G0):
            P=(I.cast(ti.f32)+.5-n/2)*s.h0+s.c0[None]; pi=0.; sg=0.
            for i in range(s.nl):
                d=P-v3(s.X[i][0],s.X[i][1],s.X[i][2]); r2=d.dot(d)
                if r2<14.: r=ti.sqrt(r2+1e-4); pi+=s.X[i][3]*d.dot(s.N3[i])*ti.exp(-r*2.05)*4.3; sg+=ti.exp(-r2/s.P[10])*s.P[11]
            for j in range(s.nb):
                a=s.X[s.B[j][0]]; b=s.X[s.B[j][1]]; A=v3(a[0],a[1],a[2]); c=v3(b[0],b[1],b[2])-A; d=P-A-c*sat((P-A).dot(c)/c.dot(c)); sg+=ti.exp(-d.dot(d)/s.P[12])*.55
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
    # ---------- 清晰的密度面：沿视线找到等密度面，再用掠射光、近处遮挡和景深成像 ----------
    @ti.func
    def lin(s,f,g,q): # 三线性取样，只用来找面
        c=ti.floor(q); w=q-c; I=c.cast(ti.i32); r=0.
        if q.min()>1 and I[0]<g[0]-2 and I[1]<g[1]-2 and I[2]<g[2]-2:
            for i in range(8): x=i&1; y=(i>>1)&1; k=i>>2; r+=(w[0]*x+(1-w[0])*(1-x))*(w[1]*y+(1-w[1])*(1-y))*(w[2]*k+(1-w[2])*(1-k))*f[I+ti.Vector([x,y,k])]
        return r
    @ti.func
    def quick(s,P): return v2(s.lin(s.G0,s.g0,(P-s.c0[None])/s.h0+v3(s.g0[0],s.g0[1],s.g0[2])/2-.5),s.lin(s.G1,s.g1,P/s.h1+v3(s.g1[0],s.g1[1],s.g1[2])/2-.5))
    @ti.func
    def level(s,a,P): u=ti.max(P[2]-s.P[4]+2.6,0.); return v2(a[0]-s.P[8],a[1]-s.P[9]-.30*u*u) # 正值在密度面以内；蛋白在切面以上渐渐收细、让开
    @ti.func
    def full(s,P,px): # 平滑的密度加上几层真实的起伏：密度图从来不是光滑的管子
        a=s.both(P); n1=n3(P*1.25+v3(0.,0.,s.P[3]*.25),41); n2=n3(P*2.9+v3(s.P[3]*.3,0.,7.),42)*sat(1.7-px*8.); n4=n3(P*6.3+v3(3.,s.P[3]*.4,0.),43)*sat(1.7-px*18.); r=1-ti.abs(n3(P*4.1+v3(9.,0.,s.P[3]*.3),44))*2.; r=ti.max(r,0.)**2*sat(1.7-px*12.); m=1+s.P[13]*(.30*n1+.13*n2+.035*n4+.085*r); return a*m
    @ti.func
    def tex(s,P,px,sd): # 密度面上的细纹：几个倍频，细到像素为止
        r=0.; a=1.; f=1./.62
        for o in range(5):
            g=sat(1.6-px*f*3.)
            if g>0.: r+=a*g*n3(turn(P*f,o)+v3(0.,0.,s.P[3]*.35*(1+o*.4)),sd+o)
            a*=.60; f*=2.03
        return r
    @ti.kernel
    def surf(s,key:ti.f32,amb:ti.f32,fog:ti.f32,veil:ti.f32,lx:ti.f32,ly:ti.f32,lz:ti.f32,coc:ti.f32,glow:ti.f32):
        L=v3(lx,ly,lz).normalized(); H=(L+v3(0.,0.,1.)).normalized(); w=s.P[0]; n=s.steps; dz=2*s.zh/n
        for y,x in s.img:
            p0=v2((x+.5-s.W/2)/s.W,(s.H/2-y-.5)/s.W); j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); px=w/s.W; C=0.; T=1.; Zh=-s.zh; z=s.zh-j*dz; hit=-1; P=v3(0.); haze=0.
            for k in range(n):
                P=v3(p0[0],p0[1],z)*w; a=s.quick(P); e=s.level(a,P); q=ti.max(e[0],e[1])
                if q>-.10: # 贴近了：换成平滑的样条，细分四步，再对半逼近
                    za=z+dz; zb=z; ok=0
                    for m in range(5):
                        zc=z+dz*(1-(m+1)*.25); P=v3(p0[0],p0[1],zc)*w; e=s.level(s.full(P,px),P)
                        if ti.max(e[0],e[1])>0: zb=zc; ok=1; break
                        za=zc
                    if ok==1:
                        for m in range(5):
                            zc=.5*(za+zb); P=v3(p0[0],p0[1],zc)*w; e=s.level(s.full(P,px),P)
                            if ti.max(e[0],e[1])>0: zb=zc
                            else: za=zc
                        P=v3(p0[0],p0[1],zb)*w; e=s.level(s.full(P,px),P); hit=0 if e[0]>=e[1] else 1; Zh=zb; break
                d=(ss(.02,s.P[8],a[0])**2*.9+.35*ss(.05,s.P[9],a[1])**2*(1-ss(s.P[4]-1.,s.P[4]+1.,P[2])))*veil*dz
                if d>1e-5: q3=v3(p0[0],p0[1],z); t=1-ti.exp(-d); C+=T*t*(.55*s.gs(s.Lt,q3)+.10)*ti.exp(-(s.zh-z)*fog*.6); T*=1-t
                z-=dz
                if z<-s.zh: break
            col=0.
            if hit>=0:
                h=ti.max(.045,px*1.5); g=v3(0.)
                for c in ti.static(range(3)): u=v3(1. if c==0 else 0.,1. if c==1 else 0.,1. if c==2 else 0.)*h; a=s.level(s.full(P+u,px),P+u); b=s.level(s.full(P-u,px),P-u); g[c]=(a[hit]-b[hit])
                N=-g/(g.norm()+1e-6); sd=71+hit*9; t0=s.tex(P,px,sd); hh=ti.max(.012,px*1.2); G=v3(s.tex(P+v3(hh,0.,0.),px,sd)-t0,s.tex(P+v3(0.,hh,0.),px,sd)-t0,s.tex(P+v3(0.,0.,hh),px,sd)-t0)/hh; G-=N*G.dot(N); N=(N-G*(.022 if hit==0 else .026)).normalized(); core=0.; back=0.; dd=ti.max(.09,px*1.)
                for c in range(14): a=s.quick(P-v3(0.,0.,dd*(c+.5)*(1+c*.06))); core+=ti.max(a[hit]-s.P[8+hit]*1.15,0.)*dd; back+=sat(a[0]*1.2+a[1])*dd
                fil=1-ti.abs(t0)*1.5; fil=ti.max(fil,0.)**3
                oc=0.; r=.35
                for c in range(4): Q=P+N*r; a=s.quick(Q); oc+=(ss(.05,s.P[8]*1.3,a[0])+ss(.05,s.P[9]*1.3,a[1])*(1-ss(s.P[4]-1.,s.P[4]+1.,Q[2])))*(.42-.07*c); r*=1.75
                sh=0.; r=.30
                for c in range(12): Q=P+(L*r+N*.10); a=s.quick(Q); sh+=(ss(s.P[8]*.35,s.P[8]*1.6,a[0])+ss(s.P[9]*.35,s.P[9]*1.6,a[1])*(1-ss(s.P[4]-.8,s.P[4]+.8,Q[2])))*.42; r+=.26+.05*c
                p=v3(p0[0],p0[1],Zh); far=s.gs(s.Lt,p); am=s.gs(s.Am,p); vis=ti.exp(-1.15*sh)*mix(.55,1.,far); ao=ti.exp(-1.25*oc)*mix(.35,1.,am); nl=N.dot(L); dif=sat((nl+.07)/1.07); thin=ti.exp(-1.6*s.quick(P-L*(-.9))[hit]) # 薄处透光
                ed=1-sat(N[2]); alb=(.50 if hit==0 else .46)*(1+.10*t0+.10*fil); sp=ti.pow(ti.max(N.dot(H),0.),30.)*.42*vis; col=alb*(key*dif**1.55*vis+amb*(.55+.45*N[1]*.6)*ao+.20*thin*far*ao)+sp+(.34 if hit==0 else .20)*ed**2.5*ao*mix(.35,1.,far); col=col*mix(1.,.62,sat(core*1.2) if hit==0 else 0.)+(core*core/(core+.55)*.40*(.35+.65*far)*(.75+.5*fil) if hit==0 else core*.10*ao*far) # 边缘二次电子般的亮边
                col=(col+(glow*.22*ao if hit==0 else 0.))*ti.exp(-ti.max(-Zh+.02,0.)*fog*(1. if hit==1 else .25))
            C+=T*col; s.img[y,x]=v4(C,Zh if hit>=0 else -s.zh*1.15,1. if hit>=0 else 0.,T)
    @ti.kernel
    def dof(s,k:ti.f32,free:ti.f32,cmax:ti.f32,pa:ti.f32,pb:ti.f32,pc:ti.f32): # 景深：按各自的弥散圆收集；前景可以盖住后景，后景不会漏到前景上。焦平面顺着分子倾斜，整条链都合焦
        for y,x in s.img:
            f0=pa*(x+.5-s.W/2)/s.W+pb*(s.H/2-y-.5)/s.W+pc; a=s.img[y,x]; c0=ti.min(ti.max(ti.abs(a[1]-f0)-free,0.)*k,cmax); S=a[0]; W=1.; j=6.2831853*ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y))
            for m in range(72):
                r=ti.sqrt((m+.5)/72)*cmax; th=m*2.399963+j; X=ti.cast(x+r*ti.cos(th),ti.i32); Y=ti.cast(y+r*ti.sin(th),ti.i32)
                if X>=0 and Y>=0 and X<s.W and Y<s.H: b=s.img[Y,X]; c=ti.min(ti.max(ti.abs(b[1]-f0)-free,0.)*k,cmax); c=ti.min(c,c0) if b[1]<a[1]-.004 else c; q=sat(c-r+1.)*(1. if c>.8 else 0.); g=(1-q)*(1. if r>c0 else 0.); S+=q*b[0]+g*a[0]; W+=q+g
            if c0<1.5: # 合焦处的轮廓：深度突变的像素与邻居平均，去掉锯齿
                lo=9.; hi=-9.; q=0.; v=0.; cm=0.
                for m in range(9): X=ti.min(ti.max(x+m%3-1,0),s.W-1); Y=ti.min(ti.max(y+m//3-1,0),s.H-1); b=s.img[Y,X]; g=1. if m==4 else (.55 if m%2==1 else .3); cm=ti.max(cm,ti.abs(b[1]-f0)*(1. if b[1]>a[1] else 0.)); lo=ti.min(lo,b[1]); hi=ti.max(hi,b[1]); v+=g*b[0]; q+=g
                k2=ss(.02,.05,hi-lo)*(1-ss(free,free+3./k,cm)); S=mix(S/W,v/q,k2); W=1.
            s.o2[y,x]=S/W
    def crisp(s,glow,w,X,far):
        s.surf(1.55,.13,3.8,1.2,*map(float,s.L),0.,glow); K=s.W/1920; 
        q=np.exp(-(np.hypot(X[:,0],X[:,1]*1.6)/(.55*w))**2)+1e-3; A=np.c_[X[:,0]/w,X[:,1]/w,np.ones(len(X))]; c=np.linalg.lstsq(np.r_[A*q[:,None],np.diag([.12,.12,.0])],np.r_[X[:,2]/w*q,0,0,0],rcond=None)[0]; c=c*(1-far)+np.array([0,0,(s.P[4]*.55)/w])*far
        s.dof(float(s.W*(.075*(1-far)+.030*far))*float(np.clip(w/11.,.45,1.)),.055+.05*far,float((22.-12.*far)*K),*map(float,c)); return s.o2.to_numpy()
def protein(r,path=None): # 蛋白的原子（埃）：七根螺旋和挤满其间的侧链。下一段的膜盘上用的是同一个蛋白，所以两段能严丝合缝
    A=[]; H=HX-HX.mean(0)+np.array([1.,2.]); H=H*1.08;
    for h in range(7): # 每根螺旋：主链在半径 2.3 埃处，侧链向外伸 2 到 5 个原子
        for k in range(-11,12):
            z=k*1.5; a=np.radians(100)*k+h; u=np.array([np.cos(a),np.sin(a),0]); c=np.array([*H[h],z])+np.array([.10,.06,0])*z*np.sin(h*2.); A+=[(*(c+2.3*u),1.),(*(c+1.6*np.array([np.cos(a+.9),np.sin(a+.9),0])+[0,0,.7]),.9),(*(c+2.0*np.array([np.cos(a-.8),np.sin(a-.8),0])+[0,0,-.7]),.9)]; v=u.copy(); q=c+2.3*u
            for m in range(r.integers(1,5)): v=v+r.normal(0,.55,3); v/=np.linalg.norm(v); q=q+1.52*v; A.append((*q,.95))
    for m in range(900): # 螺旋之间挤满的侧链和环区，越深越密，透过缝隙看得见下一层
        q=np.array([*(r.uniform(-1,1,2)*[18.,14.]),-13+23*r.random()**1.7]); v=r.normal(0,1,3); v/=np.linalg.norm(v)
        if np.hypot(q[0]/18.5,q[1]/14.5)>1 or np.min(np.hypot(*(H-q[:2]).T))<4.4: continue
        for _ in range(r.integers(2,6)): A.append((*q,.90)); v=v+r.normal(0,.6,3); v/=np.linalg.norm(v); q=q+1.5*v
    A=np.array(A)
    if path is not None: d=np.min(np.linalg.norm(A[:,None,:3]-path[None],axis=-1),axis=1); A=A[d>3.0]
    return A[(A[:,0]/25.)**2+(A[:,1]/14.9)**2<1],H   # 收在椭圆里，不碰体素格的直边
class Retinal(Shot):
    def base(s): # 分子骨架与它扭转时扫过的空间
        X0,Z,B,ph,nn=mol.scene(0.); X1=mol.scene(1.)[0]; s.X0,s.B,s.ph,s.nn0=X0,B,ph,nn; i={n:k for k,n in enumerate(mol.NAMES)}; w=np.full(len(X0),.05); w[[i[n] for n in ('C1','C2','C3','C4','C5','C6','C16','C17','C18')]]=1.; w[[i[n] for n in ('N','CE','CD','CG')]]=2.2; s.wt=w
        return np.concatenate([s.pose(x)[0] for x in np.linspace(0,1,6)])
    def setup(s):
        lumen.init(); path=s.base(); X0,B=s.X0,s.B; r=np.random.default_rng(5); A,H=protein(r,path)
        g=[(x*4.9+(y%2)*2.45,y*4.25) for y in range(-7,8) for x in range(-8,9)]; g=np.array(g)+r.normal(0,.45,(len(g),2)); dm=np.min(np.linalg.norm(g[:,None]-H[None],axis=-1),axis=1); inside=np.hypot(g[:,0]/17.,g[:,1]/13.)<1; g=g[(dm>7.4)&~inside]          # 周围的脂质尾链，端面朝着镜头
        L=np.array([(x+.6*np.sin(k*.7+x),y+.6*np.cos(k*.9+y),k*1.27,.62) for x,y in g for k in range(-10,11)]); L=L[(L[:,0]/25.)**2+(L[:,1]/14.9)**2<1]; s.np_=len(A); s.A0=np.concatenate([A,L]).astype(np.float64); n=len(s.A0); s.jf=r.uniform(.6,1.4,(n,3)); s.jp=r.uniform(0,6.28,(n,3)); s.d0=np.linalg.norm(s.A0[:,None,:3]-X0[None],axis=-1)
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
        A[:,:3]+=jit(len(A),.13)+push*.62*(1-.25*np.exp(-u*2.))+e*(wave+ring)[:,None]; A[s.np_:,3]*=1-E(27.,36.,f); s.v.A.from_numpy(A.astype(np.float32))
        pi=1-E(6.,10.,f)*.75; cut=2.4+11.*E(13.,27.,f)
        soft=1-E(.6,2.2,t); PW=.95*soft+(1-soft)*(.74+.34*E(12.,28.,f))
        for i,x in enumerate((f,1.15*pi,.06+.62*E(5.2,8.5,f),T*.8,cut,1.,E(4.6,8.,f),PW,.52,.62,.40+.22*soft,1.+.0*soft,.24+.10*soft,1.)): s.v.P[i]=float(x)
        s.v.ligand(); s.v.protein(); a,b,c=FLASH; fl=(E(a,b,t)*(1-E(b,c,t))); Xg,Yg=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.ctx.H)); base=.014*(1.1-.45*np.hypot(Xg+.25,Yg)); m=E(.2,1.7,t); o=0.
        if m<1: im=s.v.render(sig=13.+5.*E(8.,20.,f),key=2.3-.75*E(12.,24.,f),amb=.10,ms=.18,rim=.7,zf=.0,coc=.022,fog=2.0,lam=.85,lsig=9.+3.*E(8.,20.,f)); o=o+(1-m)*(im[...,0]+base*im[...,3])
        if m>0:
            s.v.P[4]=float(min(cut+1.6,.42*f-.2))
            if m>=1: s.v.bake(); s.v.light(*map(float,s.v.L),9.+3.*E(8.,20.,f),.18,.05)
            o=o+m*(s.v.crisp(E(FLASH[2],TWIST,t)*float(np.exp(-max(t-TWIST,0)/.5)),f,X,E(13.,26.,f))+base)
        return silver((o+.035*fl)*(1+1.15*fl))
make=Retinal
