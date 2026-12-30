"""夸克四周的场：一层层绷紧的绸，从画外一直收到正中的一点。
量子色动力学在短距离上没有自己的尺度：离夸克十倍远的地方和一百倍远的地方，场的样子一样，只差一个放大率。所以这里的绸按离中心的距离等比排布，每远 e 倍一组，组组不同、统计上相同；
每张绸钉在世界里，变焦拉远一倍，它就缩小一半，与画面宽严格同步。看得见的缩小全由它们承担，夸克自己只是一个没有大小的点。
绸面的画法、灯光和深度合成都借自 strings.py。绸越小越薄，与自身大小成比例，所以越靠近中心也不会越堆越亮，中心不起光团。"""
import numpy as np, taichi as ti
from shortkit import lens
from shortkit.tix import *; from shortkit.silver import n3; from shortkit.tix import v3
NU,NV=40,16      # 每张绸的控制点：沿径向、横向
@ti.data_oriented
class Flux:
    STEP=.55; PER=24; BROAD=4; LONG=2.8      # 每隔多少个 e 倍排一组、一组几张，最长的一张有多长（中心到头）
    def __init__(s,W,H,nmax=2600):
        import strings; s.m=9*max(H//108,2); s.W=W; s.v=strings.Veil(W+2*(s.m*16//9),H+2*s.m); s.N=nmax; s.P=ti.Vector.field(4,ti.f32,(nmax,NU,NV)); s.q=ti.Vector.field(4,ti.f32,nmax); s.lw=ti.field(ti.f32,())
    @ti.kernel
    def build(s,n:ti.i32,A:ti.types.ndarray(),T:ti.f32,am:ti.f32,ax_:v3,b0:ti.f32,b1:ti.f32):
        """控制点：先是一片沿径向伸直的窄绸（方向 + 距离的对数），再让一个等比的流场把它轻轻揉皱"""
        for c,i,j in ti.ndrange(n,NU,NV):
            o=v3(A[c,0],A[c,1],A[c,2]); e=v3(A[c,3],A[c,4],A[c,5]); f=o.cross(e); L0,hl,hw,tw,af=A[c,6],A[c,7],A[c,8],A[c,9],am*A[c,12]
            u=(i-1.)/(NU-3.)*2-1; w=(j-1.)/(NV-3.)*2-1; L=L0+hl*u; a=tw*(L-A[c,14]); y=ti.max(1-u*u,0.)**1.5*A[c,13]; ax=e*ti.cos(a)+f*ti.sin(a)
            d=(o+ax*(hw*w+y)).normalized(); g=v3(0.,0.,0.); m=0.; f_=1.; b=1.
            for k in ti.static(range(3)):
                q=turn(d*1.5*f_+g*.35,k)+v3(.31,.52,.80)*(L*.85*f_**.8)+v3(.05*T,-.03*T,.04*T); g+=b*v3(n3(q,61+k),n3(q+17.3,64+k),n3(q-9.1,67+k)); m+=b*n3(q+31.7,70+k); b*=.36; f_*=2.1
            g-=d*g.dot(d); d=(d+af*g).normalized(); L+=.35*af*m; d=(d+ax_*.72*ss(b0,b1,L)).normalized(); s.P[c,i,j]=v4(d[0],d[1],d[2],L)      # 离得远了，场丝不再四散，渐渐弯向另外两个夸克那边，束成一根管子：色禁闭
    @ti.func
    def pt(s,c,u,w): # 三次 B 样条：位置和两个方向的导数（方向与对数距离先插值，再换成位置）
        x=1+u*(NU-3); y=1+w*(NV-3); i=ti.min(ti.cast(x,ti.i32),NU-3); j=ti.min(ti.cast(y,ti.i32),NV-3); a=x-i; b=y-j
        A=v4((1-a)**3,3*a**3-6*a*a+4,-3*a**3+3*a*a+3*a+1,a**3)/6; B=v4((1-b)**3,3*b**3-6*b*b+4,-3*b**3+3*b*b+3*b+1,b**3)/6; dA=v4(-(1-a)**2,3*a*a-4*a,-3*a*a+2*a+1,a*a)*.5; dB=v4(-(1-b)**2,3*b*b-4*b,-3*b*b+2*b+1,b*b)*.5
        P=v4(0.,0.,0.,0.); U=v4(0.,0.,0.,0.); V=v4(0.,0.,0.,0.)
        for p,q in ti.static(ti.ndrange(4,4)): h=s.P[c,i+p-1,j+q-1]; P+=A[p]*B[q]*h; U+=dA[p]*B[q]*h; V+=A[p]*dB[q]*h
        r=ti.exp(P[3]-s.lw[None]); X=P.xyz*r; return X,(U.xyz+P.xyz*U[3])*r*(NU-3),(V.xyz+P.xyz*V[3])*r*(NV-3),r
    @ti.func
    def thread(s,y,n,k,d): # 绸上的丝：间距分几级，只有画面上隔得开的那一级看得见；每根丝粗细、明暗都不一样。n 是这张绸此处横着有多少像素宽，d 是样点的间隔：丝比样点还细时抹宽到取得准，总量不变，否则样点数一变整段就忽明忽暗
        g=0.
        for o in ti.static(range(7)):
            N=5.*2.6**o; e=n/N; h=ss(1.8,4.,e)*(1-ss(9.,24.,e))
            if h>0.: x=y*N; i=ti.floor(x); q=x-i-.5-.5*(rnd2(ti.cast(i,ti.i32),k,11+o)-.5); a=rnd2(ti.cast(i,ti.i32),k,31+o); w=.09+.12*a; e_=ti.sqrt(w*w+.72*(N*d)**2); g+=h*(ti.exp(-(q/e_)**2)*w/e_*(.2+4.8*a**3)*2.1-.74)
        return g
    @ti.func
    def shade(s,T,V): # 与 strings.py 的丝绸同一种光。那里按朝光、背光一刀两断；这里的丝又细又多，整根翻个面就会在一帧里忽明忽暗，所以朝向改成连续过渡；丝与丝之间也不互相遮光，否则画外新来的一根会把里面的一截突然挡黑
        v=s.v; t=T/ti.max(T.norm(),1e-9); n=t.cross(V); n/=ti.max(n.norm(),1e-9); L=v.l[2]; e=v3(0.,0.,1.); h=(L+e).normalized()
        nl,nv=n.dot(L),n.dot(e); same=ss(-.25,.25,nl*nv); tl=ti.sqrt(ti.max(1-t.dot(L)**2,0.)); th=ti.sqrt(ti.max(1-t.dot(h)**2,0.)); nh=ti.abs(n.dot(h))
        h2=(v3(.78,-.30,.10).normalized()+e).normalized(); t2=ti.sqrt(ti.max(1-t.dot(h2)**2,0.)); r2=ti.pow(t2,40.)*(.25+.75*ti.pow(ti.abs(n.dot(h2)),3.))
        r=v._kd[None]*ti.abs(nl)*(.45+.10*same)*tl+(v._ks[None]*ti.pow(th,60.)*(.10+.90*ti.pow(nh,4.))*(same*.8+.2)+v._ks2[None]*ti.pow(th,22.)*nh*nh*(same*.7+.3))+v._rim[None]*r2+v._amb[None]*(.3+.7*ti.abs(nv))
        return r/(1+r/.6)      # 高光收住，宽一点的绸也看得见丝，不会白成一条
    @ti.kernel
    def lay(s,K:ti.types.ndarray(),mx:ti.i32,C:v3,lm:ti.f32,e0:ti.f32,e1:ti.f32):
        """K 每行是一小片：第几张绸、沿径向的第几格、这一格沿径向和整张横向各取几个样点、横向从第几个取到第几个"""
        v=s.v; px=1./v.W
        for q,i_ in ti.ndrange(K.shape[0],mx):
            c,i0,nu,nv=K[q,0],K[q,1],K[q,2],K[q,3]; i=i_+K[q,4]
            if i<K[q,5]:
                f=ti.math.fract((i+.5)*.61803)
                for j in range(nu):
                    a=(i0+(j+f)/nu)/(NU-3); b=(i+.5)/nv; X,U,V,r=s.pt(c,a,b); p=X+C
                    if ti.abs(p[0])<v._mx[None] and ti.abs(p[1])<v._my[None]:
                        z=ti.abs(p[2])/v._zh[None]; e=ti.min(b,1-b)*2; W=s.q[c][0]*ti.select(s.q[c][2]>0.,ss(0.,.12,a)*(1-ss(.88,1.,a)),ss(0.,.45,a)*(1-ss(.55,1.,a)))*ss(0.,.55,e)*(1-ss(.25,.98,z))*ti.min(1.,r/.13)*ss(.12,.45,ti.sqrt(X[0]*X[0]+X[1]*X[1])/r)
                        W*=ti.max(1+lm*s.thread(b,V.norm()*v.W/v.G,ti.cast(s.q[c][1]*1e6,ti.i32),1./nv),0.)
                        lr=ti.log(r)+s.lw[None]; W*=(1-ss(e0,e1,lr))*(.06+1.5*ss(-.30,.50,n3(v3(lr*2.4,s.q[c][1]*97.,s.q[c][3]),91)))      # 浓淡沿着丝起伏，一段一段的，跟着丝一起往里收
                        if W>0:
                            m=W*r*r/(px*px)/(nu*nv*(NU-3))
                            v.put(p,m,s.shade(U,V))
    def sheets(s,L0,L1,gain,T): # 距离的对数从 L0 到 L1 之间的所有绸；每组用自己的随机数，与从哪儿看无关
        R=[]
        for n in range(int(np.floor((L0-s.LONG)/s.STEP))-1,int(np.ceil((L1+s.LONG)/s.STEP))+1): # 中心在画外、丝头已经伸进来的也要算上，否则整根会在一帧里冒出来
            g=np.random.default_rng((n+100000)*7919+17)
            for k in range(s.PER): # 两种：宽而极薄的绸，和窄而绷直的丝。丝走着走着会分开成两股、再并回来：胶子一时化作一对夸克，又湮灭回去
                o=g.normal(size=3); o[2]*=.75; o/=np.linalg.norm(o); e=np.cross(o,g.normal(size=3)); e/=np.linalg.norm(e); L=(n+g.uniform())*s.STEP; b=k<s.BROAD; hl=g.uniform(1.3,2.4) if b else g.uniform(.9,2.8); hw=g.uniform(.10,.40) if b else .0014*4.4**g.uniform(); tw=g.uniform(-1.,1.); th=.13*g.uniform(.25,1.)**2 if b else 1.05*g.uniform(.2,1.)**2.6*(1. if g.uniform()<1-.45*float(np.clip((L+13.)/9.,0,1)) else .12); f=.65 if b else .42
                R.append([*o,*e,L,hl,hw,tw/hl,th*gain(L),g.uniform(),f,0,L])
                if not b and g.uniform()<.6:
                    for _ in range(1+(g.uniform()<.5)): c=L+g.uniform(-.55,.55)*hl; h=g.uniform(.35,.75); m=g.uniform(.012,.045)*(.7+.3*np.sin(T*g.uniform(.5,1.1)+g.uniform(0,6.28))); q=(.5+.8*g.uniform())*max(th,.18)*gain(c); R+=[[*o,*e,c,h,hw*.8,tw/hl,q,g.uniform(),f,x*m,L] for x in (-1,1)]
        R=np.array(R,np.float32); return R[(R[:,6]+R[:,7]>L0)&(R[:,6]-R[:,7]<L1)&(R[:,10]>1e-4)]
    def draw(s,w,T,gain,C=(0,0,0),sh=0.,axis=(0,-1,0),bend=(90.,91.),end=(90.,91.),am=.30,th=.30,lm=.9,**par):
        """画面宽 w（对数距离用同一个单位）。返回一幅单通道图"""
        v=s.v; m=s.m; w=w*v.W/s.W; C=np.array(C)*s.W/v.W; v.set(**{**v.PAR,**dict(zh=.6,zs=.8,kd=.27,ks=1.0,ks2=.42,amb=.035,rim=.30,mx=.51,my=.29),**par}); W=v.W; A=s.sheets(np.log(w*.6/W),np.log(w*.95),gain,T); n=min(len(A),s.N); A=A[:n]; s.build(n,A,T,am,v3(*axis),*bend)
        s.lw[None]=float(np.log(w)); s.q.from_numpy(np.pad(np.c_[A[:,10]*th,A[:,11],np.abs(A[:,13]),0*A[:,0]+.3*T],((0,s.N-n),(0,0))).astype(np.float32))
        P=s.P.to_numpy()[:n]; e=np.exp(P[...,3:]-np.log(w)); X=(P[...,:3]*e)[...,:2]+np.array(C)[:2]; r4=lambda a,f:f(np.stack([a[:,k:NU-3+k] for k in range(4)]),0)      # 每一格由相邻四行控制点管着
        x0,x1=r4(X.min(2),np.min),r4(X.max(2),np.max); on=(x0[...,0]<v._mx[None])&(x1[...,0]>-v._mx[None])&(x0[...,1]<v._my[None])&(x1[...,1]>-v._my[None])&(r4(e.max((2,3)),np.max)*W>1.)
        du=np.linalg.norm(np.diff(X,axis=1),axis=-1).max(2); du=np.max([du[:,k:NU-3+k] for k in range(3)],0); dv=r4(np.linalg.norm(np.diff(X,axis=2),axis=-1).max(2),np.max)*(NV-3); c,i=np.nonzero(on)
        nu,nv=[np.clip(q[c,i]*W*1.1,a,b*W).astype(np.int64) for q,a,b in ((du,2,4),(dv,6,3))]; j=np.arange(NV-3); g=nv>64; k=np.concatenate([np.stack(q,1) for q in ((c[~g],i[~g],nu[~g],nv[~g],0*nv[~g],nv[~g]),(*[np.repeat(x[g],NV-3) for x in (c,i,nu,nv)],(nv[g][:,None]*j//(NV-3)).ravel(),(nv[g][:,None]*(j+1)//(NV-3)).ravel()))])      # 宽的绸再横着切成十三条，只画落在画面里的
        Y=np.stack([X[:,a:NU-3+a,b:NV-3+b] for a in range(4) for b in range(4)]); y0,y1=Y.min(0)-.01,Y.max(0)+.01; vis=(y0[...,0]<v._mx[None])&(y1[...,0]>-v._mx[None])&(y0[...,1]<v._my[None])&(y1[...,1]>-v._my[None]); n0=int((~g).sum()); on=np.ones(len(k),bool); on[n0:]=vis[c[g],i[g]].ravel(); K=np.ascontiguousarray(k[on].astype(np.int32))
        v.clear(1); s.lay(K,int((K[:,5]-K[:,4]).max(initial=0)),v3(*C),lm,*end); s.count=int((K[:,2].astype(np.int64)*(K[:,5]-K[:,4])).sum())
        return lens.zoomblur(v.image()[...,None],float(np.exp(sh)))[m:-m,m*16//9:-m*16//9,0]      # 四边多画一圈，快门开着时从画外进来的才有得可取
