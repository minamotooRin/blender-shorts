"""电子云。镜头从一个碳原子核退出来：先是裹着原子核的 1s 云，再是上下两层 π 云，它们和相邻原子连成一条通道，这就是能吸收光的共轭链。
链的外形由 retinal_mol.shape 给出，与下一段的视黄醛是同一个；正中是第 11 号碳。颗粒是世界坐标里固定大小的多倍频起伏，越靠近原子核越细；
退远以后颗粒细到像素以下，看上去自然成了连续、致密的表面。近处是真实的透视：前景从画面边缘包进来，退出分子以后渐渐变成平行投影。长度单位：埃。"""
import numpy as np, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
import retinal_mol as mol
LOOK={'electrons':[[0,{'ev':.1,'contrast':1.18}],[4.2,{'ev':-.10,'contrast':1.2}],[9.,{'ev':-.10,'contrast':1.2}]]}
E=lambda a,b,t:float(lens.sm(a,b,t))
THICK=4.56e-12,5.85e-11      # 以下都是画面宽（米），变焦曲线怎么改都对得上。云从稀到浓
CALM=3.16e-11,1.014e-10      # 颗粒翻涌在这两个宽度之间渐渐平息
GEL=3.97e-11,1.34e-10,2.59e-10      # 颗粒从第一个宽度起慢慢抚平；凝胶同时从画面边缘包进来，到第三个宽度只剩凝胶
def drift(tau,T1,T2): x=np.clip((tau-T1)/(T2-T1),0,1); return .55*(min(tau,T1)-T1+1.4+(T2-T1)*(x-x**3+x**4/2))   # 颗粒翻涌走过的路程
@ti.func
def lump(P): return .060*n3(P*1.15,51)+.034*n3(P*2.7+3.,52)+.016*n3(P*6.1+7.,53)   # 分子外形的起伏（埃）：圆柱不是车出来的
A_=lambda k:2.**(-.08*k)*(.62+.38*float(lens.sm(-1,3,k))); GA=sum(A_(k) for k in range(12))
@ti.func
def grain(P,flow,px,k0,k1): # 颗粒：波长 .5 埃起逐级减半的起伏，只算第 k0 到 k1 级。返回 (大于 .05 埃的, 更细的, 原子核近旁用的——越细越强, 这几级里画出来了多少)
    a=0.; b=0.; c=0.; m=0.
    for k in range(k0,k1):
        f=2.*ti.pow(2.,ti.cast(k,ti.f32)); A=ti.pow(f*.5,-.08)*mix(.62,1.,ss(-1.,3.,ti.cast(k,ti.f32))); g=sat(1.8-px*f*3.); m+=A*g
        if g>0.: v=A*g*n3(turn(P*f,k)+v3(3.1*k,1.7*k,flow*(1+.3*(k%3))),401+k); a+=v*(.62 if k<4 else 0.); b+=v*(0. if k<4 else ti.pow(.84,k-4.)); c+=v*ti.min(.30*ti.pow(1.32,ti.cast(k-3,ti.f32)),1.5)
    return v4(a,b,c,m)
@ti.data_oriented
class Cloud(Silver):
    def __init__(s,nc,na,*a,**k):
        super().__init__(*a,**k); s.nc=nc; s.na=na; f4=lambda n:ti.Vector.field(4,ti.f32,n); s.C0,s.C1=f4(nc),f4(nc); s.X=ti.Vector.field(3,ti.f32,na); s.P=ti.field(ti.f32,16); s.F=ti.Vector.field(6,ti.f32,s.gn); s.k0=ti.field(ti.i32,()); s.k1=ti.field(ti.i32,())
    @ti.func
    def deep(s,z): m=ti.max(z,0.); b=ti.min(z,0.); return v3(1-s.P[2]*m*m/(m+.06),z-s.P[7]*b*b/.42,1-2*s.P[7]*b/.42)   # (横向放大的倒数, 纵深, 纵深的变化率)，都以画面宽为 1。焦面以前是透视，前景从四边包进来；焦面以后是平行投影，纵深一直看到分子背后
    @ti.func
    def world(s,p): q=s.deep(p[2]); return v3(p[0]*q[0],p[1]*q[0],q[1])*s.P[0]   # 画面坐标 → 埃
    @ti.kernel
    def field(s): # 随画面一起放宽的网格：到分子表面的距离、1s 云、比画面十分之一还大的起伏
        n=v3(s.gn[0],s.gn[1],s.gn[2])
        for I in ti.grouped(s.F):
            P=s.world(((I.cast(ti.f32)+.5)/n*2-1)*s.box()); S=0.; c=0.
            for i in range(s.nc):
                a=v3(s.C0[i][0],s.C0[i][1],s.C0[i][2]); b=v3(s.C1[i][0],s.C1[i][1],s.C1[i][2]); q=segd(P,a,b); d=q[0]-mix(s.C0[i][3],s.C1[i][3],q[1]); S+=ti.exp(ti.max(-d/.055,-60.))
            for i in range(s.na): c=ti.max(c,ti.exp(-(P-s.X[i]).norm()/.085))
            G=grain(P,s.P[1],0.,0,s.k0[None]); s.F[I]=ti.Vector([-.055*ti.log(S+1e-24)-lump(P)*s.P[8]+s.P[9],c,G[0],G[1],G[2],G[3]])
    @ti.func
    def tri(s,p): # 二次 B 样条：一阶导数连续
        n=v3(s.gn[0],s.gn[1],s.gn[2]); q=(p/s.box()*.5+.5)*n; c=ti.floor(q); w=q-c-.5; I=c.cast(ti.i32); a=.5*(.5-w)**2; m=.75-w*w; z=.5*(.5+w)**2; r=ti.Vector([0.,0.,0.,0.,0.,0.]); M=ti.Vector([s.gn[0]-1,s.gn[1]-1,s.gn[2]-1])
        for i in range(27):
            x=i%3; y=(i//3)%3; k=i//9; r+=ti.select(x==0,a[0],ti.select(x==1,m[0],z[0]))*ti.select(y==0,a[1],ti.select(y==1,m[1],z[1]))*ti.select(k==0,a[2],ti.select(k==1,m[2],z[2]))*s.F[ti.max(ti.min(I+ti.Vector([x-1,y-1,k-1]),M),0)]
        if r[1]>.006 and s.P[0]>.45: # 网格分不清原子核近旁，直接算
            P=s.world(p); near=9.
            for i in range(s.na): near=ti.min(near,(P-s.X[i]).norm())
            r[1]=mix(r[1],ti.exp(-near/.085),ss(.45,.9,s.P[0]))
        return r
    @ti.func
    def lev(s,F,g): # 颗粒与空隙的分界：正值在颗粒里；颗粒不会脱离分子表面单独飘着。返回 (分界值, 离原子核多近)
        c=F[1]; l=ss(.03,1.0,c*1.15); near=ss(.02,.12,c); b=ti.max(ti.max(ti.min(-F[0]/.09,1.1)-22.*ti.max(F[0]-.03,0.),-3.)-3.*ss(.008,.03,c),1.45*l-1.52-3.*(1-ss(.012,.05,c))); return v2(b+s.P[8]*mix((F[2]+g[0])*.85+(F[3]+g[1])*.42,(F[4]+g[2])*1.1,near),near)
    @ti.func
    def rho(s,F,x,mis): # 光学厚度，每埃。1s 云比外面浓得多
        h=.08+mix(.40,1.35,ss(.008,.05,F[1]))*mis*mis; l=ss(.03,1.0,F[1]*1.15); return ss(-h,h,x)*(s.P[3]*ss(.55,-.10,F[0])+s.P[4]*(.12+.88*l*l)*ss(.02,.14,l))
    @ti.func
    def dens(s,p,px):
        F=s.tri(p); d=0.
        if F[0]<.6 or F[1]>.01: P=s.world(p); g=grain(P,s.P[1],px*s.P[0],s.k0[None],s.k1[None]); x=s.lev(F,g); d=s.rho(F,x[0],ti.max(1-(F[5]+g[3])/GA,0.))*s.P[0]*s.P[5]*s.deep(p[2])[2]*(1-ss(s.P[6]-.16,s.P[6]-.01,p[2]))
        return v2(d,0.)
    @ti.func
    def full(s,p,px): F=s.tri(p); return s.lev(F,grain(s.world(p),s.P[1],px*s.P[0],s.k0[None],s.k1[None]))[0]
    @ti.kernel
    def shoot(s,key:ti.f32,zf:ti.f32,coc:ti.f32,hard:ti.f32):
        n=s.steps; dz=(s.P[6]+.42)/n; L=v3(s.L[0],s.L[1],s.L[2]); H=(L+v3(0.,0.,1.)).normalized(); w=s.P[0]
        for y,x in s.img:
            p0=v2((x+.5-s.W/2)/s.W,(s.H/2-y-.5)/s.W); j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); T=1.; C=0.; fl=9.
            for i in range(s.na): fl=ti.min(fl,(p0*w-v2(s.X[i][0],s.X[i][1])).norm())
            for k in range(n):
                z0=s.P[6]-(k+j)*dz; px0=ti.max(1./s.W,.0012)+coc*ti.abs(s.deep(z0)[1]-zf); d0=s.dens(v3(p0[0],p0[1],z0),px0)[0]; nr=9.
                if fl<.3 and dz*w>.003:
                    for i in range(s.na): nr=ti.min(nr,(s.world(v3(p0[0],p0[1],z0))-s.X[i]).norm())
                m=1
                if d0*dz>.12 or nr<.3: m=ti.cast(ti.min(ti.max(ti.max(dz*w/.0015,d0*dz/.12),1.),6.),ti.i32)      # 浓的地方再细分，边缘才不会留下网点
                if d0>1e-3*s.P[5] or nr<.3:
                    for o in range(m):
                        z=z0+dz*(.5-(o+.5)/m); p=v3(p0[0],p0[1],z); dp=s.deep(z); px=ti.max(1./s.W,.0012)+coc*ti.abs(dp[1]-zf); d=d0
                        if m>1: d=s.dens(p,px)[0]
                        a=1-ti.exp(-d*dz/m)
                        if a*T>.0008*s.P[5]:
                            e=.0024+.8*px; q=dp[0]; F=s.tri(p); x0=s.full(p,px); g=v3(x0-s.full(p+v3(e,0.,0.),px),x0-s.full(p+v3(0.,e,0.),px),x0-s.full(p+v3(0.,0.,e),px))/(e*w); g=v3(g[0]/q,g[1]/q,g[2]/dp[2]); gl=g.norm(); N=g/(gl+3.+.8/w); u=N.dot(L); po=p+N*.013; lt=s.gs(s.Lt,po); am=mix(.55,1.,s.gs(s.Am,po))
                            l=ss(.03,1.0,F[1]*1.15); nc=ss(.004,.03,F[1]); hd=mix(1.,hard,nc); f=.5+.5*u;      # 1s 云是松散的颗粒，光照柔；分子表面从头到尾是同一种光
                            sft=.20+1.05*f*f; dif=sat((u+.07)/1.07)**1.35; hrd=1.05*dif+.10; b=(mix(1.45,key,nc)*lt*mix(sft,hrd,hd)+((.07+.05*hd)*(.62+.25*N[1]-.18*N[0])+.26*hd*sat(N.dot(v3(.76,-.44,.48))))*am)*mix(.70,mix(.45,1.,l),ss(.02,.12,F[1]))+hd*(.22*ti.pow(ti.max(N.dot(H),0.),24.)*lt+.16*(1-sat(N[2]))**2.5*N.norm()*am); C+=T*a*b*ti.exp(ti.min(dp[1]*w-.6,0.)*.16)
                        T*=1-a
                    if T<.01: break
            s.img[y,x]=v4(C,1-T,0.,T)
_C={}
def veil(film,W,H,T,w):
    """第 T 秒（全片）、画面宽 w 米时的电子云，返回 (光, 不透明度, _, 透过率)。原子核一段退到几十飞米以后就用它，所以从原子的空到电子云是同一团东西：
    浓度和颗粒都固定在空间里，画面越宽，视线穿过的云越厚，先是隐约的雾，再是一屏颗粒从四边往中间收，直到看见云的边界，它才成为一个越缩越小的球"""
    T1,T2,H1,H2,*TG=[film.when(x) for x in CALM+THICK+GEL]
    if (W,H) not in _C: X,Z,B,ph,nn=mol.scene(0.); _C[W,H]=(X,nn,Cloud(len(mol.shape(X,nn)[0]),len(X),W,H,zh=.68,grid=int(np.clip(72+72*W/1920,84,144)),steps=int(np.clip(120+100*W/1920,120,220))))
    X,nn,v=_C[W,H]; f=w/1e-10; U=X+mol.wobble(T,len(X)); C,_=mol.shape(U,nn); v.C0.from_numpy(C[:,:4].astype(np.float32)); v.C1.from_numpy(C[:,4:].astype(np.float32)); v.X.from_numpy(U.astype(np.float32))
    q=1.54*(1-E(np.log(1.2),np.log(4.4),np.log(f))); breath=1+.10*np.sin(T*2.2)*(1-E(.6,2.,f)); hard=E(np.log(.45),np.log(1.6),np.log(f)); v.L=np.array([-.78,.50,.62])/1.1146; thick=(E(H1,H2,T)**7.6+THIN**4)**.25
    for i,x in enumerate((f,drift(T,T1,T2),q,34.,330.,thick*breath,.67,float(np.clip(.95/f,.42,3.2))/.42-1,1-.92*E(TG[0],TG[1],T),.045*E(TG[0],TG[1],T))): v.P[i]=float(x)      # 最后两项：颗粒的起伏，交给凝胶之前先抚平；外形收紧到与凝胶一样，套合时看不见两道轮廓
    v.k0[None]=max(int(np.floor(np.log2(5./f))),0); v.k1[None]=int(np.ceil(np.log2(250./f)))      # 波长大于画面十分之一的倍频放进网格，细到画面三百分之一为止的逐点计算
    v.field(); v.bake(); v.light(*map(float,v.L),.14,.05,.05); v.shoot(1.85-.40*E(.6,2.2,f),float(1.2*E(1.,3.6,f)/f),.014*(1-.70*E(.7,3.2,f)),hard); return v.img.to_numpy()
THIN=.012     # 云在近处的浓度：画面宽 .01 埃时还几乎透明，.1 埃时已经看不穿
class Electrons(Shot):
    def setup(s): lumen.init()
    def frame(s,t,w):
        T=s.ctx.film.real(s.shot['t0']+t); s.t_=t; TG=[s.ctx.film.when(x) for x in GEL]
        if T>=TG[2]: return s.gel(T,w)
        f=w/1e-10; im=veil(s.ctx.film,s.W,s.H,T,w); Xg,Yg=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); base=.012*(1.1-.45*np.hypot(Xg+.25,Yg)); c=im[...,0]+base*im[...,3]
        d=2.1*max(s.K,.5)/s.W; c=silver(c+.95*np.exp(-(Xg*Xg+Yg*Yg)/(d*d))*(1-E(.6,2.2,f))); R=2.9*GEL[0]/w      # 与别处的套合一样：分界钉在世界里，随画面放宽往正中缩，不是叠化。两边是同一个分子、同样的轮廓
        return lens.nest(c,s.gel(T,w),R,seed=6,gone=1-E(TG[1]+.3,TG[2],T)) if R<2.75 else c
    def gel(s,T,w): # 就是下一段的那个场景：分子、口袋、水都在原处，只是画面还窄。所以交接处两边是同一张画面，没有东西忽然出现
        import cascade; s.next=getattr(s,'next',None) or cascade.Cascade(s.ctx,s.shot); return s.next.frame(s.t_,w)
make=Electrons
