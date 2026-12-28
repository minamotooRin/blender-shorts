"""核物质：从质子里的一个夸克拉远到整个碳原子核，再到原子的空，全程是同一个空间。长度单位：飞米。原点是第一个夸克，始终不动。
材料与开场的弦相同：被一盏侧光照亮的黑绸。每一根丝是一条色场线，从一个夸克出发，落在另一个夸克上；场线的条数守恒，所以越靠近夸克丝越密，密到一点上就是绸面被挑起的那个尖。
夸克没有测出过大小，不画成球；尖也不自己发光，它亮，是因为所有的丝都收在那里，把侧光全接住了。
三个夸克靠得近时，场铺满中间，是一张绷在三个尖上的帆；离得远，场收成 Y 形；一个夸克被拉远，场拧成一束，断开处生出一对新夸克：断开前那一束正好细到一点，断开后这一点分成两个尖，两格之间是连着的。
核子外面的薄雾是测量到的电荷分布，没有边：质子由里到外一路变淡；中子里层亮得集中，隔着一道过零的暗处，外面只剩极淡的一层。相邻核子的雾融在一起。质子和中子的差别只画在这里。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import silver, n3; from shortkit.tix import *
from strings import Veil
E=lambda a,b,t:float(lens.sm(a,b,t)); S_=lambda a,b,x:E(np.log(a),np.log(b),np.log(x))
KEYL=(-.80,.50,.36)      # 侧光：与后面电子云的侧光同一个方向
NM=13; NR=512; RM=2.2      # 12 个核子加一个介子；径向表的格数和长度（飞米）
def charge():
    """质子、中子的电荷密度随半径的变化：由实测的电形状因子（Kelly 2004 的拟合式）做傅里叶变换。质子里外都是正的，由里到外按指数渐渐没掉，没有边。中子里层为正，约 .65 飞米处过零，外层是极淡的一圈负电，照实画几乎看不见，提亮了七倍"""
    hc,M=.19733,.93892; q=np.linspace(1e-4,60,30000); Q=(q*hc)**2; u=Q/4/M**2; Gp=(1-.24*u)/(1+10.98*u+12.82*u**2+21.97*u**3); Gn=1.70*u/(1+3.30*u)/(1+Q/.71)**2; r=np.maximum(np.arange(NR)/(NR-1)*RM,.02)
    f=lambda G:np.array([np.trapezoid(q*q*G*np.sinc(q*x/np.pi)*np.exp(-(q/45)**4),q) for x in r])/(2*np.pi**2); p,n=f(Gp),f(Gn); g=lambda x:(np.maximum(x,0)/1.52)**.75; e=1-np.clip((r-1.3)/(RM-1.35),0,1)**2*(3-2*np.clip((r-1.3)/(RM-1.35),0,1)); return np.stack([g(p)*e,(1.10*g(n)+7.*g(-n))*e],1)
@ti.func
def bez(A,B,K,o,t): a=(1-t)*(1-t); b=2*o*t*(1-t); c=t*t; return (A*a+K*b+B*c)/(a+b+c)
@ti.data_oriented
class Flux(Veil):
    """色场线织成的帆。沉积、自阴影和绸面的光照都用开场那一套（strings.Veil）"""
    def __init__(s,W,H):
        super().__init__(W,H,D=40,LD=28); s.setlight(KEYL); s.F=ti.Vector.field(4,ti.f32,10); s.tab=ti.Vector.field(2,ti.f32,NR); s.tab.from_numpy(charge().astype(np.float32)); s.M=ti.Vector.field(4,ti.f32,NM); s.mg=ti.field(ti.f32,(28,96,96)); s.ts=ti.field(ti.f32,256)
        # F：9 收细处有多圆 0 起点、束有多粗 1 终点、绷紧的程度 2 交汇点、种子 3 收细处、细到几成 4 收细的轴、收细有多宽 5 断口长出的新夸克、断开的进度 6 另一端此刻的位置、哪一半（0 没断，1 质子这一半，2 介子） 8 此刻的交汇点 7 钟、丝的浓淡、近旁转过多少、褶往尖上旋的快慢
    @ti.kernel
    def cut(s): # 断开那一刻，每根丝走到断口时的 t
        A,B,J,X,U=s.F[0],s.F[1],s.F[2],s.F[3],s.F[4]; y=B[3]
        for i in range(256):
            v=i/255.*1.04-.02; o=1+(.6+3.2*y)*v; vv=1-(1-v)*(1-.80*y); a=0.; b=1.
            for k in range(20):
                m=(a+b)*.5
                if (bez(A.xyz,B.xyz,(A.xyz+B.xyz)*.5*(1-vv*1.12)+J.xyz*vv*1.12,o,m)-X.xyz).dot(U.xyz)>0: b=m
                else: a=m
            s.ts[i]=(a+b)*.5
    @ti.func
    def path(s,v,t,l):
        """第 l 层绸上，第 v 根丝在 t 处的位置"""
        A,B,J,X,U,G,I,Q=s.F[0],s.F[1],s.F[2],s.F[3],s.F[4],s.F[5],s.F[6],s.F[7]; y=B[3]; o=1+(.6+3.2*y)*v; vv=1-(1-v)*(1-.80*y); P=v3(0.); T=t; half=ti.cast(I[3],ti.i32)
        if half>0: q=sat((v+.02)/1.04)*255.; k=ti.min(ti.cast(q,ti.i32),254); a=s.ts[k]*(1-q+k)+s.ts[k+1]*(q-k); T=a*t if half==1 else a+(1-a)*t      # 已经断开：先按断开那一刻的样子走到断口
        K=(A.xyz+B.xyz)*.5*(1-vv*1.12)+J.xyz*vv*1.12; P=bez(A.xyz,B.xyz,K,o,T)+s.pleat(P,A.xyz,B.xyz,J.xyz,v,T,l,A[3],J[3],K,o)
        if U[3]>0: c=(P-X.xyz).dot(U.xyz); ax=X.xyz+U.xyz*c; e=ti.min((ti.sqrt((c/U[3])**2+s.F[9][0]**2)-s.F[9][0]),1.); P=ax+(P-ax)*(X[3]+(1-X[3])*e*(2-e))
        if half>0:
            a=I.xyz if half==1 else G.xyz; b=G.xyz if half==1 else I.xyz; j=s.F[8].xyz
            if half==2: d=(b-a); j=(a+b)*.5+v3(-d[1],d[0],.3*d[0])*ti.select(J[3]>50.,-.30,.30)*(1-v)
            K2=(a+b)*.5*(1-v*1.12)+j*v*1.12 if half==1 else j; o2=1+.6*v; P2=bez(a,b,K2,o2,t)+s.pleat(P,a,b,j,v,t,l,A[3],J[3],K2,o2); P=P*(1-G[3])+P2*G[3]
        return s.turn(P)
    @ti.func
    def turn(s,P):
        r=ti.sqrt(P[0]*P[0]+P[1]*P[1])+1e-9; th=s.F[7][2]*(1-ss(ti.log(.003),ti.log(.16),ti.log(r))); c=ti.cos(th); q=ti.sin(th)      # 第一个夸克近旁，丝顺着尺度慢慢转过一个弯，像被风带起的绸
        return v3(P[0]*c-P[1]*q,P[0]*q+P[1]*c,P[2])
    @ti.func
    def pleat(s,P0,A,B,J,v,t,l,R,sd,K,o): # 褶：离尖越近越小，正比于到尖的距离，所以每个尺度上都一样；沿丝往尖上缓缓地旋
        P=bez(A,B,K,o,t); a=(P-A).norm()+1e-9; b=(P-B).norm()+1e-9; h=a*b/(a+b); e=R*(1-ti.exp(-.62*h/R)); n=(B-A).cross(J-(A+B)*.5+v3(0.,0.,1e-6)).normalized(); n*=ti.select(n[2]<0,-1.,1.); d=(B-A).normalized(); c=n.cross(d); g=ti.log(h*.5+1e-9)*s.F[7][3]; T=s.F[7][0]; u=1-v; q=sd*1.7+l*2.399
        z=.58*ti.sin(5.1*u+q+.9*g+.5*T)+.34*ti.sin(11.3*u+2.1*q+1.6*g-.7*T)+.17*ti.sin(23.7*u+3.3*q-2.3*g+.9*T); x=.34*ti.sin(4.3*u+1.3*q+1.2*g-.4*T)+.20*ti.sin(13.1*u+.7*q-1.9*g+.6*T)
        return (n*(z+(l-1.)*.42)+c*x)*e
    @ti.kernel
    def sail(s,mode:ti.i32,l:ti.i32,nv:ti.i32,nt:ti.i32,g:ti.types.ndarray(),w:ti.f32,kap:ti.f32,tip:ti.f32):
        """一族场线。g[j]=(t, dt)；w 画面宽"""
        px=w/s.W if mode==1 else w*s._ls[None]/s.LW; dv=1./nv
        for i,j in ti.ndrange(nv,nt):
            v=(i+.5)*dv; t=g[j,0]; dt=g[j,1]; P=s.path(v,t,ti.cast(l,ti.f32)); p=P/w
            if ti.abs(p[0])<s._mx[None] and ti.abs(p[1])<s._my[None]:
                z=ti.abs(p[2])/s._zh[None]
                if z<.98:
                    et=ti.max(dt*.6,1e-7); T=(s.path(v,ti.min(t+et,1.),l*1.)-P)/ti.max(ti.min(et,1-t),1e-9); V=v3(1.,0.,0.); sp=0.
                    if mode==1: V=(s.path(v+.004,t,l*1.)-P)/.004; sp=V.norm()/w*s.W
                    A,B=s.F[0].xyz,s.F[1].xyz; H=s.F[6][3]; rc=s.F[5][3]; X0=s.F[3].xyz; e0=ti.select(H==1.,A*(1-rc)+s.F[6].xyz*rc,ti.select(H==2.,X0*(1-rc)+s.F[5].xyz*rc,A)); e1=ti.select(H==1.,X0*(1-rc)+s.F[5].xyz*rc,ti.select(H==2.,B*(1-rc)+s.F[6].xyz*rc,B)); ra=(P-s.turn(e0)).norm(); rb=(P-s.turn(e1)).norm(); rp=ti.min(ra,rb)/w*s.W; r=ra*rb/(ra+rb+1e-9)
                    a=ti.max(1+s.F[7][1]*s.weave(v,sp),.0); c=noise2(v2(v*3.1+s.F[2][3]*3.+l*7.,ti.log(r+1e-9)*1.15),17)*.75+noise2(v2(v*9.+l*3.,ti.log(r+1e-9)*2.6+s.F[2][3]),23)*.45; a*=ti.max(1+1.0*c,.10)*(.35+.65*ss(0.,.45,v))*(1-ss(.78,.98,z))
                    m=kap*w*T.norm()*dt*dv/(px*px)*a
                    if m>0:
                        if mode==0: s.putl(p,ti.min(m,2.))
                        else: k=ti.exp(-(rp/(3.*s.W/1920.+.6))**2)*tip; s.put(p,m,s.shade(T,V,p)*(1-k)+k*(.9+2.2*ti.exp(-.25*s.getl(p)*s._ksh[None])))
    @ti.func
    def weave(s,v,sp): # 丝的疏密分级：只有在画面上隔得开的那一级看得见，拉远时疏密不变
        g=0.
        for o in ti.static(range(7)):
            d=.42*.25**o; e=sp*d; w=ss(2.4,7.,e)*(1-ss(20.,52.,e)); x=v/d; q=ti.math.fract(x+.22*ti.sin(x*1.7)+.1*ti.sin(x*.43))-.5; g+=w*(ti.exp(-(q/.17)**2)/.30-1)
        return g
    # ---------- 薄雾 ----------
    @ti.func
    def rho(s,P,ph): # (朝外的方向, 浓度)。位置先轻轻揉一揉，雾就没有正圆的轮廓；两个核子挨近的地方另有一层把它们连起来的雾：核子之间交换介子，密度本来就不落到零
        o=0.; G=v3(0.); m=1e9
        for i in range(12): m=ti.min(m,(P-s.M[i].xyz).norm_sqr())
        if m<RM*RM*1.2:
            q=P*1.05; P1=P+(.30*ss(.15,1.1,ti.sqrt(m)))*v3(n3(q+v3(3.1,ph,1.7),81),n3(q+v3(ph,7.3,-2.2),82),n3(q+v3(-4.4,1.9,ph),83)); H=0.; hm=0.
            for i in range(12):
                c=s.M[i]; d=P1-c.xyz; r=ti.max(d.norm(),1e-4); h=ti.exp(-r*r/.95); H+=h; hm=ti.max(hm,h); G+=d/r*h*.25
                if r<RM*.99: x=r/RM*(NR-1); k=ti.cast(x,ti.i32); f=x-k; m_=ti.cast(c[3],ti.i32); a=s.tab[k][m_]; b=s.tab[k+1][m_]; o+=a*(1-f)+b*f; G+=d/r*(a*(1-f)+b*f)
            o+=.42*(H-hm)
        return v4(G[0],G[1],G[2],o)
    @ti.kernel
    def mlight(s,w:ti.f32,k:ti.f32,ph:ti.f32): # 雾自己挡住的光，算在低分辨率的光空间里
        n=v3(28,96,96); L=s._ls[None]
        for y,x in ti.ndrange(96,96):
            c=0.
            for z in range(28): q=v3((x+.5)/96-.5,(y+.5)/96-.5,.5-(z+.5)/28)*L; p=s.l[0]*q[0]+s.l[1]*q[1]+s.l[2]*q[2]; c+=s.rho(p*w,ph)[3]*k*w*L/28; s.mg[z,y,x]=c
    @ti.func
    def mget(s,p):
        L=s._ls[None]; q=v3((p.dot(s.l[0])/L+.5)*96-.5,(p.dot(s.l[1])/L+.5)*96-.5,(.5-p.dot(s.l[2])/L)*28-1.); q=ti.max(ti.min(q,v3(94.9,94.9,26.9)),v3(0.,0.,0.)); i=ti.cast(q,ti.i32); f=q-i; r=0.
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=s.mg[i[2]+a,i[1]+b,i[0]+c]*(f[2] if a else 1-f[2])*(f[1] if b else 1-f[1])*(f[0] if c else 1-f[0])
        return r
    @ti.kernel
    def merge(s,out:ti.types.ndarray(),tau:ti.types.ndarray(),rad:ti.types.ndarray(),w:ti.f32,k:ti.f32,key:ti.f32,ph:ti.f32):
        zh=s._zh[None]; dz=2*zh/(s.D-1); L=s.l[2]
        for y,x in ti.ndrange(s.H,s.W):
            T=1.; C=0.; X=(x+.5)/s.W-.5; Y=(s.H*.5-y-.5)/s.W; jt=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y))-.5
            for d in range(s.D):
                t=tau[d,y,x]; r=rad[d,y,x]
                if k>0:
                    p=v3(X,Y,(.5-(d+jt)/(s.D-1))*2*zh); q=s.rho(p*w,ph)
                    if q[3]>.004:
                        g=v3(q[0],q[1],q[2]); Q=p*w; m=k*w*dz*q[3]*ti.max(1+.55*n3(v3(Q[0]*1.5+Q[1]*.6,Q[1]*2.3-Q[0]*.4,Q[2]*1.7+ph),71)+.40*n3(v3(Q[0]*2.2+Q[1]*1.6,Q[1]*6.1-Q[0]*2.4,Q[2]*3.3-ph),72)*(1-ss(4.,9.,w)),.15); f=sat((g.dot(L)/q[3]+.50)/1.50); e=key*ti.exp(-s.mget(p)-.8*s.getl(p)*s._ksh[None])*(.10+1.15*f*f); t+=m; r+=m*e
                if t>1e-6: a=1-ti.exp(-t); C+=T*a*r/t; T*=1-a
                if T<.004: break
            out[y,x]=C
# 碳 12 的 12 个核子：每四个一组、边长 1.76 飞米的四面体就是一个 α 粒子（两个质子两个中子），三个 α 排成边长 3.8 飞米的三角形。坐标以第 0 个核子（前面一直在看的那个质子）为原点，它在最前面；双数是质子，单数是中子
NUC=np.array([[0,0,0],[1.71,-.08,.44],[.82,1.43,.62],[1.21,.82,-.99],[-1.79,-2.35,-2.36],[-.49,-3.13,-1.46],[-.82,-1.41,-1.23],[-.11,-1.98,-2.74],[-1.72,1.05,-2.26],[-3.45,1.28,-2.01],[-2.3,2.04,-.92],[-2.52,.29,-.89]])
C0=np.array([0.,-.21,0.]); NEAR=1; SNAP=25.99      # 质子中心；介子飞向的那个邻居（中子）；场绷断的一刻
def turnz(a): c,k=np.cos(a),np.sin(a); return np.array([[c,-k,0],[k,c,0],[0,0,1]])
def arm(f): x=(f/1.49)**.6; return .42*x/(1+x**3)**(1/3)      # 三个夸克离得多远：起先挨得近，彼此几乎自由，随后散开到平常的距离。比画面张开得慢，所以在画面里始终是往里收的
_V={}   # 几段共用一个渲染器，编译一次
class Core(Shot):
    def setup(s):
        lumen.init(); s.v=_V.get((s.W,s.H)) or _V.setdefault((s.W,s.H),Flux(s.W,s.H)); g=np.random.default_rng(12); s.arm=[]; s.w0=s.ctx.film.width
        for i in range(12): # 其余核子的三个夸克：各有各的朝向，平面大致对着镜头
            a=g.uniform(0,6.28); h=g.uniform(0,6.28); n=g.uniform(.2,1.2)*np.array([np.cos(h),np.sin(h)]); L=[]
            for k in range(3): b=a+2.094*k+g.uniform(-.35,.35); l=g.uniform(.33,.47); v=np.array([np.cos(b),np.sin(b),0.]); v[2]=v[0]*n[0]+v[1]*n[1]; L.append(v*l/np.linalg.norm(v))
            s.arm.append(L)
    def cluster(s,T): # 12 个中心：三个 α 各自轻轻颤动、涨缩，整个核极慢地转；质子不动
        N=NUC-NUC.mean(0); o=[]; R=turnz(.045*(T-29))
        for k in range(3):
            q=N[4*k:4*k+4]; c=q.mean(0); a=.10*np.sin(.7*T+k*2.1)
            for j in range(4): o.append(c*(1+.025*np.sin(.9*T+k*2.1))+turnz(a)@(q[j]-c)*(1+.035*np.sin(1.3*T+j*1.7+k)))
        o=np.array(o)@R.T; return o-o[0]+C0
    def quarks(s,T,f): # 第一个质子的三个夸克。第一个在原点；第三个被拉远
        at=lambda a,l,z:np.array([l*np.cos(np.radians(a)),l*np.sin(np.radians(a)),z*l]); d=arm(f); A=np.zeros(3); h=20*S_(1.,2.4,f); B=at(212+h+3*np.sin(.8*T),d*(1+.04*np.sin(1.1*T)),.22); D=at(-33-h+3*np.sin(.9*T+1),d,-.18); u=np.clip((T-24.1)/(SNAP-24.1),0,1); C=at(-33+27*u**1.6,d+.36*u**2.4,-.18+.10*u); return A,B,C,D
    def families(s,T,f,N):
        """这一刻的全部场线：每族 (F 的 8 行, 粗细的等级)。R 是束的粗细"""
        A,B,C,D=s.quarks(T,f); d=arm(f); R=.30*d/.42; J=(A+B+D)/3; z=np.zeros(3); O=[]; s.dots=[(A,1.),(B,1.)]; row=lambda p,x:[*p,x]; q7=[.55*T,1.,.95,1.]
        fam=lambda a,b,j,sd,y=.15,r=R,X=z,rh=1.,U=z,wd=0.,G=z,rec=0.,I=z,half=0,K=z,soft=0.:O.append(np.array([row(a,r),row(b,y),row(j,sd),row(X,rh),row(U,wd),row(G,rec),row(I,half),q7,row(K,0.),[soft,0.,0.,0.]],np.float32))
        fam(A,B,J,1.)
        if T<=SNAP: u=np.clip((T-24.1)/(SNAP-24.1),0,1); X=J+(C-J)*.44; U=(C-J)/np.linalg.norm(C-J); L=np.linalg.norm(C-J); k=dict(y=.15+.75*u**1.3,r=R*(1-.35*u),X=X,rh=1-u**2.2,U=U,wd=.42*L,soft=.9*(1-u)); fam(A,C,J,1.,**k); fam(B,C,J,1.,**k); s.dots+=[(C,1.),(X,u**9)]
        else:
            f0=s.f0; a,b,c,_=s.quarks(SNAP,f0); d0=arm(f0); R0=.30*d0/.42*.65; j0=(a+b+s.quarks(SNAP,f0)[3])/3; L=np.linalg.norm(c-j0); X=j0+(c-j0)*.44; U=(c-j0)/L; h=T-SNAP; rec=1-np.exp(-(h/.42)**1.25); go=N[NEAR]-c+np.array([-.1,.0,-.05]); m=E(27.0,32.,T); mv=go*m+np.array([0,.14,0])*np.sin(np.pi*m)
            D1=X+(D-X)*rec+(D-X)*.25*np.exp(-h/.5)*np.sin(h*7)*rec; Q1=c+mv; Q0=X+(c-X)*.45*rec+mv; k=dict(y=.90,X=X,rh=0.,U=U,wd=.42*L,rec=rec); rr=R0+(R-R0)*rec
            k['K']=J; fam(a,c,j0,1.,r=rr,G=D1,I=A,half=1,**k); fam(B,c,j0,1.,r=rr,G=D1,I=B,half=1,**k)
            if m<1: s.fade=1-E(.72,1.,m); fam(a,c,j0,1.,r=R0,G=Q0,I=Q1,half=2,**k); fam(B,c,j0,51.,r=R0,G=Q0,I=Q1,half=2,**k)
            s.dots+=[(X*(1-rec)+D1*rec,1.),(X*(1-rec)+Q0*rec,s.fade),(c*(1-rec)+Q1*rec,s.fade)] if m<1 else [(D1,1.)]
        s.mid=J
        if f>.9:
            for i in range(1,12):
                q=[N[i]+turnz(.25*np.sin(.5*T+i))@v*(1+.08*np.sin(1.2*T+i*2.+k*1.9)) for k,v in enumerate(s.arm[i])]; g=sum(q)/3; s.dots+=[(v,1.) for v in q]
                for k in range(3): fam(q[k],q[(k+1)%3],g,3.+i,r=.26)
        return O
    def grid(s,F,w):
        """沿丝取样的位置：只取落在画面里的那几截，按画面上的长度均匀分"""
        t=1/(1+np.exp(-np.linspace(-13,13,420))); e=t[:,None]; half=int(F[6,3]); o=[]
        for v in (.02,.35,.7,.98):
            a,b,j=F[0,:3],F[1,:3],F[2,:3]; L=[(a,b)]
            if half: L.append((F[6,:3],F[5,:3]) if half==1 else (F[5,:3],F[6,:3]))
            for a,b in L: k=(a+b)*.5*(1-v)+j*v; p=((1-e)**2*a+2*(1+1.5*v)*e*(1-e)*k+e*e*b)/((1-e)**2+2*(1+1.5*v)*e*(1-e)+e*e); o.append(p/w)
        o=np.array(o); m=float(F[0,3])/w+.02; i=((np.abs(o[...,0])<.56+m)&(np.abs(o[...,1])<.34+m)).any(0); i=i[1:]|i[:-1]; l=np.linalg.norm(np.diff(o,axis=1),axis=2).max(0)*s.W; n=np.where(i,np.ceil(l/.95),0).astype(int); T=[]
        for k in np.nonzero(n)[0]: u=(np.arange(n[k])+.5)/n[k]; T.append(np.stack([t[k]+(t[k+1]-t[k])*u,np.full(n[k],(t[k+1]-t[k])/n[k])],1))
        if not T: return None,0
        x=o[:,np.r_[i,False]|np.r_[False,i]]; sz=np.clip(np.abs(x[None]-x[:,None]).max()+m,.01,1.3)*s.W; return np.concatenate(T).astype(np.float32),int(np.clip(sz/1.05,24,2200))
    def frame(s,t,w):
        T=s.shot['t0']+t; f=w/1e-15
        if f<6e-5: return np.zeros((s.H,s.W,3),np.float32)      # 夸克入画以前：纯黑
        F=min(f,20.); k=F/f; v=s.v
        if not hasattr(s,'f0'): s.f0=.8217
        N=s.cluster(T); s.fade=0.; fam=s.families(T,F,N); u=np.clip(np.log(F/6e-5)/np.log(130.),0,1); on=float(u*u*(3-2*u))      # 从纯黑里进来：先是孤零零一个尖，再是极淡的几缕
        ls=max(np.abs(N[:,2]).max()+.6,.1) if F>1.6 else .6*F+.1; zh=float(np.clip(1.25*ls/F,.16,.62)) if F>1.6 else .62; e=min(zh,.6); v.set(zh=zh,ls=2*np.sqrt(.62**2+.4**2+zh**2),mx=.62+.3*e,my=.40+.3*e,kd=.75,ks=1.9,ks2=.8,amb=.016,rim=.20,ksh=1.)
        kap=.052*on*(1. if F<.9 else (.9/F)**.85); G=[(q,*s.grid(q,F)) for q in fam]; tip=1-S_(6.,17.,F)
        for m in (0,1):
            v.clear(m)
            for q,g,nv in G:
                if g is None: continue
                v.F.from_numpy(q)
                if q[6,3]: v.cut()
                h=1 if m else .5; g_=g if m else np.stack([g[::2,0],g[::2,1]*2],1).copy(); a=s.fade if q[6,3]==2 else 1.
                if a>0:
                    for l in range(3): v.sail(m,l,max(int(nv*h),16),len(g_),np.ascontiguousarray(g_),F,kap*a,tip)
            if m==0: v.accum()
        N=np.array(N); N[0]=s.mid; v.M.from_numpy(np.r_[np.c_[N,np.arange(12)%2],[[0,0,-99,0]]].astype(np.float32)); mk=.60*S_(.80,2.5,F)*(1+.8*S_(3.,9.,F))
        if mk>0: v.mlight(F,mk,.11*T)
        ta,ra=v.tau.to_numpy(),v.rad.to_numpy(); c=np.zeros((s.H,s.W),np.float32); v.merge(c,ta,ra,F,mk,.95,.11*T); c*=1.25
        if tip>0: # 尖：每个夸克上丝都收成一点，一两个像素大小，被侧光照亮
            g=1.7*max(s.K,.45); y,x=np.mgrid[:s.H,:s.W]
            for p,a in s.dots:
                q=p[0]/F*s.W+s.W/2-.5; h=s.H/2-p[1]/F*s.W-.5; i=slice(max(int(h-6*g),0),max(int(h+6*g)+2,0)); j=slice(max(int(q-6*g),0),max(int(q+6*g)+2,0)); b=1.9*a*tip*min(on*4.,1.)*np.exp(-((x[i,j]-q)**2+(y[i,j]-h)**2)/(2*g*g)*1.6); c[i,j]=np.maximum(c[i,j],b.astype(np.float32))
        if k<1: # 画面宽超过 20 飞米以后，按 20 飞米拍好，再缩小放回正中，直到成为一粒软点
            g=max(k,1.6/s.W); B=lambda a:cv2.GaussianBlur(a,(0,0),max(.42/g,.3)) if g>.02 else lens.blur(a,.42/g); M2=np.float32([[1/g,0,(1-1/g)*(s.W-1)/2],[0,1/g,(1-1/g)*(s.H-1)/2]]); c=cv2.warpAffine(B(c),M2,(s.W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0.)
            a=S_(1200,4600,f); c=c*(1+3.2*S_(22,450,f))*(1-a)
            if a>0: import orbitals; c=c+a*orbitals.speck(s.W,s.H,s.K,w/1e-10,np.zeros((1,3)),np.ones(1))      # 小到两三个像素才换成光点，在那之前一直是核本来的样子；画法与下一段相同
        return silver(c.astype(np.float32))
make=Core
