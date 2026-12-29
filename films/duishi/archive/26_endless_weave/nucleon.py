"""核物质：从三条绸索汇在一起的地方拉远到整个碳原子核，再到原子的空，全程是同一个空间。长度单位：飞米。
上一段的弦网（weave.py）最后收成三条绸索，一直织到三个夸克跟前。夸克没有测出过大小，不画成球，只是雾收到最浓的那一点；雾是色场的能量，沿三条管子连着三个尖，被一盏侧光照着，会给自己投影子。
三个尖挨得近时管子叠在一起，中间最浓；离得远才分得出三条臂，收成 Y 形（格点计算 hep-lat/0606016：没有空心的三角）。交汇点钉在原点，也就是画面正中：镜头只缩放，不平移。
一个夸克被拉住，管子绷细、断开，断口生出一对新夸克：一个弹回来补成 Y 形，另一个随旧的飞走。整件事要留在画面里，所以断开时约 .36 飞米，比格点算出来的 1.1–1.25 飞米短得多。
随后曝光越来越长：雾从三条臂上向四周化开、叠厚，化开的方式由同一批轨迹决定，最后就是走无数趟的平均密度。所以质子没有壳，也没有边。其余核子也是这样来的，三个尖都亮着，直到小得看不见。
质子和中子的物质密度几乎一样，画面也就几乎一样；电荷分布的差别只留了百分之几的明暗。"""
import numpy as np, cv2, taichi as ti, desert; from types import SimpleNamespace; from scipy.spatial.transform import Rotation as Ro
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import silver, n3; from shortkit.tix import *
E=lambda a,b,t:float(lens.sm(a,b,t)); S_=lambda a,b,x:E(np.log(a),np.log(b),np.log(x))
KEYL=(-.80,.50,.36)      # 侧光：与后面电子云的侧光同一个方向
SG=.078      # 场管的半径（飞米）。格点算出来约 .38；照实画，三个尖就全淹在一团里，画面取细到五分之一
RMS=.80      # 夸克到核子中心的方均根距离（飞米）：介于测得的质量半径和电荷半径之间
NS=40; NQ=48; NM=13; NR=256; RT=2.6      # 场管最多几段；最多几个尖；备好几组轨迹（用到 12 组，一个核子一组）；径向表的格数和长度
SNAP=25.99; OPEN=26.45      # 场绷断的一刻；曝光开始变长的一刻
HOLD=.44      # 被拉住的那个夸克停在画面的什么地方（以画面宽为 1）
KS=170      # 长曝光由每个核子的多少个瞬间叠成
# 碳 12 的 12 个核子：每四个一组、边长 1.76 飞米的四面体就是一个 α 粒子（两个质子两个中子），三个 α 排成边长 3.8 飞米的三角形。坐标以第 0 个核子（前面一直在看的那个质子）为原点，它在最前面；双数是质子，单数是中子
NUC=np.array([[0,0,0],[1.71,-.08,.44],[.82,1.43,.62],[1.21,.82,-.99],[-1.79,-2.35,-2.36],[-.49,-3.13,-1.46],[-.82,-1.41,-1.23],[-.11,-1.98,-2.74],[-1.72,1.05,-2.26],[-3.45,1.28,-2.01],[-2.3,2.04,-.92],[-2.52,.29,-.89]])
NEAR=1      # 飞走的那一对夸克去往哪个邻居（中子）
SW=(.40,.28,.38,.85,.72,.32)      # 尖四周的雾：旋臂有多弯、忽松忽紧的幅度、丝在径向上多久变一次、丝、团块、两者相乘各占多少
C0=np.array([.0013,-.0200,.0363])      # 第 0 个核子最后停在哪里
def turnz(a): c,k=np.cos(a),np.sin(a); return np.array([[c,-k,0],[k,c,0],[0,0,1]])
def arm(f): x=(f/1.49)**.6; return .42*x/(1+x**3)**(1/3)      # 下面两个夸克离中心多远：起先挨得近，彼此几乎自由，随后散开到平常的距离
def top(f): x=.135*f**.55; return x/(1+(x/.40)**4)**.25      # 上面那个：画面矮，它近一些，三条臂才都在画面里
CH0,CH1,CHV=27.4,30.0,1.25
def churn(T): # 雾翻涌的钟。雾从三条臂上化开以后，叠成的密度接着翻，核子接着晃，不能就此停住。慢慢起步，到 CH1 走匀
    x=np.clip((T-CH0)/(CH1-CH0),0,1); return float(CHV*((CH1-CH0)*(x**3-x**4/2)+max(T-CH1,0)))
def slide(T): # 切片在纵深里挪了多少格（取小数）。画面宽到七飞米以前，切片的间距跟着画面长，雾最细的那层纹理随之闪动；此后间距不再变，闪动会在一两格里停住。所以从那时起让切片自己慢慢往里挪，再用四秒匀匀地停下
    g=np.linspace(29.6,34.6,501); r=4.6*np.array([E(29.55,29.95,x)*(1-E(30.1,34.4,x)) for x in g]); return float((.5+np.interp(T,g,np.r_[0,np.cumsum((r[1:]+r[:-1])/2)*(g[1]-g[0])]))%1)
class Paths:
    """每个核子里三个夸克的轨迹：以“趟”计的时间的光滑函数，质心不动（谐振子夸克模型的两个内部坐标），另有一个慢慢涨缩的总尺度，长时间平均下来就是由里到外平滑减弱、没有边的密度"""
    def __init__(s,seed=45):
        g=np.random.default_rng(seed); s.a=g.normal(size=(NM,2,3,5)); s.a/=np.sqrt((s.a**2).sum(-1,keepdims=True)/2); s.f=g.uniform(.62,1.38,(NM,2,3,5)); s.p=g.uniform(0,6.28,(NM,2,3,5)); s.b=g.uniform(.13,.41,(NM,3)); s.q=g.uniform(0,6.28,(NM,3))
    def __call__(s,i,t): # 第 i 个核子在 t 趟时三个夸克相对质心的位置 (n,3,3)
        t=np.atleast_1d(t)[:,None,None,None]; y=(s.a[i]*np.cos(6.28319*s.f[i]*t+s.p[i])).sum(-1); g=np.exp(.20*np.sin(6.28319*s.b[i]*t[...,0,0]+s.q[i]).sum(-1)*.8)*.52*RMS/.75; g=g*(1-.34*np.exp(-t[:,0,0,0]/1.5)); r,l=y[:,0]*g[:,None],y[:,1]*g[:,None]
        return np.stack([r/2**.5+l/6**.5,-r/2**.5+l/6**.5,-2*l/6**.5],1)
@ti.data_oriented
class Mist:
    """体积：dep 是落进格子的曝光，den 是加上此刻的场和纹理以后的雾；sh 沿着光的方向累加，给出自己挡住的光"""
    def __init__(s,W,H):
        s.W,s.H=W,H; q=max(2,int(round(W/640))); s.w,s.h,s.d=W//q,H//q,56; s.LN,s.LD=128,40; f=lambda *a:ti.field(ti.f32,a); s.ew,s.eh,s.ed=s.w//2,s.h//2,s.d//2; e=(s.ed,s.eh,s.ew); s.dep=f(*e); s.tmp=f(*e); s.tm2=f(*e); s.den=f(s.d,s.h,s.w); s.sh=f(s.LD,s.LN,s.LN); s.sd=f(s.LD,s.LN,s.LN); s.img=ti.Vector.field(2,ti.f32,(s.h,s.w)); s.sg=ti.field(ti.f32,())
        s.A=ti.Vector.field(4,ti.f32,NS); s.B=ti.Vector.field(4,ti.f32,NS); s.C=ti.Vector.field(4,ti.f32,NS); s.Q=ti.Vector.field(4,ti.f32,NQ); s.M=ti.Vector.field(4,ti.f32,NM); s.tab=ti.field(ti.f32,(2,NR)); s.fl=ti.field(ti.f32,()); s.l=ti.Vector.field(3,ti.f32,3); l=np.array(KEYL); l/=np.linalg.norm(l); u=np.cross([0,0,1.],l); u/=np.linalg.norm(u)
        for i,x in enumerate((u,np.cross(l,u),l)): s.l[i]=x.tolist()
    @ti.kernel
    def drop(s,P:ti.types.ndarray(),zh:ti.f32,ls:ti.f32):
        """把一批点（位置以画面宽为 1，和质量）落进两套格子"""
        cv=1./s.ew/s.ew*(2*zh/s.ed); cl=ls/s.LN*ls/s.LN*ls/s.LD
        for n in range(P.shape[0]):
            p=v3(P[n,0],P[n,1],P[n,2]); m=P[n,3]; q=v3((p[0]+.5)*s.ew-.5,s.eh*.5-p[1]*s.ew-.5,(.5-p[2]/(2*zh))*s.ed-.5); i=ti.floor(q).cast(ti.i32); f=q-i
            for a,b,c in ti.static(ti.ndrange(2,2,2)):
                x=i[0]+a; y=i[1]+b; z=i[2]+c
                if 0<=x<s.ew and 0<=y<s.eh and 0<=z<s.ed: s.dep[z,y,x]+=m/cv*(f[0] if a else 1-f[0])*(f[1] if b else 1-f[1])*(f[2] if c else 1-f[2])
            q=v3((p.dot(s.l[0])/ls+.5)*s.LN-.5,(p.dot(s.l[1])/ls+.5)*s.LN-.5,(.5-p.dot(s.l[2])/ls)*s.LD-.5); i=ti.floor(q).cast(ti.i32); f=q-i
            for a,b,c in ti.static(ti.ndrange(2,2,2)):
                x=i[0]+a; y=i[1]+b; z=i[2]+c
                if 0<=x<s.LN and 0<=y<s.LN and 0<=z<s.LD: s.sd[z,y,x]+=m/cl*(f[0] if a else 1-f[0])*(f[1] if b else 1-f[1])*(f[2] if c else 1-f[2])
    @ti.kernel
    def soft(s): # 五点平滑，磨掉落点的颗粒：三个方向各走一遍
        W=ti.Vector([.0625,.25,.375,.25,.0625])
        for z,y,x in s.dep:
            r=0.
            for k in ti.static(range(5)): r+=W[k]*s.dep[ti.max(ti.min(z+k-2,s.ed-1),0),y,x]
            s.tmp[z,y,x]=r
        for z,y,x in s.dep:
            r=0.
            for k in ti.static(range(5)): r+=W[k]*s.tmp[z,ti.max(ti.min(y+k-2,s.eh-1),0),x]
            s.tm2[z,y,x]=r
        for z,y,x in s.dep:
            r=0.
            for k in ti.static(range(5)): r+=W[k]*s.tm2[z,y,ti.max(ti.min(x+k-2,s.ew-1),0)]
            s.dep[z,y,x]=r
    @ti.func
    def getd(s,p,zh):
        q=v3((p[0]+.5)*s.ew-.5,s.eh*.5-p[1]*s.ew-.5,(.5-p[2]/(2*zh))*s.ed-.5); q=ti.max(ti.min(q,v3(s.ew-1.01,s.eh-1.01,s.ed-1.01)),v3(0.,0.,0.)); i=q.cast(ti.i32); f=q-i; r=0.
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=s.dep[i[2]+c,i[1]+b,i[0]+a]*(f[0] if a else 1-f[0])*(f[1] if b else 1-f[1])*(f[2] if c else 1-f[2])
        return r
    @ti.func
    def field(s,P): # 此刻的场：每一段管子粗细一定，只在尖上收拢；收拢处雾按截面变浓
        o=0.
        for k in range(NS):
            a,b,j=s.A[k],s.B[k],s.C[k]      # a、b：两端位置，强度，绷紧的程度（负数：两头都是夸克）；j：两端还差多少才收成一点，两端是不是接着另一段
            if a[3]>0. and (P-.5*(a.xyz+b.xyz)).norm()<.5*(b.xyz-a.xyz).norm()+3.5*s.sg[None]:
                d=b.xyz-a.xyz; L=d.norm()+1e-9; e=d/L; r0=(P-a.xyz).norm()+j[0]; r1=(P-b.xyz).norm()+j[1]; h=(P-a.xyz).dot(e); u=ti.max(ti.min(h,L),0.); g=s.sg[None]*(1-.45*ti.max(ti.abs(b[3])-1.,0.)); c=1.15
                R=g*(1-ti.exp(-c*r0/g))
                if b[3]<0.: R=ti.min(R,g*(1-ti.exp(-c*r1/g)))
                R=ti.max(R,1e-7); q=ti.exp(-((P-a.xyz-e*u).norm()/R)**2)
                if j[2]>0.: q=mix(q,ti.exp(-((P-a.xyz-e*ti.min(h,L)).norm()/R)**2)*ss(-R,R,h),j[2])      # 与另一段相接的那一头不收口，两段各占一半，合起来正好是一根
                if j[3]>0.: q=mix(q,ti.exp(-((P-a.xyz-e*ti.max(h,0.)).norm()/R)**2)*ss(-R,R,L-h),j[3])
                o+=a[3]*(1-.45*(u/L)**2*ti.select(b[3]>0.,1.,0.))*q*(g/R)
        return o
    @ti.func
    def puff(s,u,L,e): # 四维的噪声：方向三维，加上离尖远近的对数。近处远处各是各的团块，不连成长条。e：一个像素占离尖距离的几分之几，比像素还细的团块渐渐抹平
        o=0.; a=1.; f=1.5; g=1.
        for k in ti.static(range(4)):
            x=L*g+k*7.3; i=ti.floor(x); w=x-i; w=w*w*(3-2*w); q=turn(u*f,k); h=v3(17.31,9.17,23.73); o+=a*(1-ss(.10,.45,e*f))*(n3(q+h*i,31+k)*(1-w)+n3(q+h*(i+1.),31+k)*w)/ti.sqrt(w*w+(1-w)*(1-w)); a*=.62; f*=2.1; g*=2.1
        return o
    @ti.func
    def strand(s,u,L,e): # 顺着旋臂拉长的丝：横向细、沿臂长，比团块长三四倍
        o=0.; a=1.; f=1.25; g=SW[2]
        for k in ti.static(range(4)):
            x=L*g+k*5.1; i=ti.floor(x); w=x-i; w=w*w*(3-2*w); q=turn(u*f,k); h=v3(11.17,23.41,7.93); o+=a*(1-ss(.10,.45,e*f))*(n3(q+h*i,61+k)*(1-w)+n3(q+h*(i+1.),61+k)*w)/ti.sqrt(w*w+(1-w)*(1-w)); a*=.66; f*=2.1; g*=2.0
        return o
    @ti.func
    def grain(s,P,px,T): # 雾的起伏。尖的近旁，起伏随到尖的距离按比例缩小，每个尺度上都差不多：很松的旋臂，由顺着臂拉长的丝和大小不一的团块叠成。旋臂若处处一样紧、又没有团块，它缩小以后和转过一个角度分不出来，看上去就只是在转；所以旋臂忽松忽紧，丝和团块都有头有尾，往中心收才看得出来。离开尖就是平常的烟
        o=0.; w=1.
        for k in range(NQ):
            q=s.Q[k]
            if q[3]>0. and (P-q.xyz).norm()<2.2*q[3]:
                d=P-q.xyz; r=d.norm()+1e-12; W=ti.exp(-(r/q[3])**2)*w
                if W>.01: L=ti.log(r/SG); u=rot2(v2(d[0],d[1])/r,SW[0]*L+SW[1]*(ti.sin(.83*L+k*1.7)+.5*ti.sin(1.71*L+2.+k))+k*2.); e=v3(u[0],u[1],d[2]/r); A=s.strand(e,L+.02*T+k*17.,px/r); B=s.puff(e,L*1.5+.03*T+k*31.,px/r); o+=W*(SW[3]*A+SW[4]*B+SW[5]*A*B); w-=W
        if w>.01:
            q=P/.24+v3(.03*T,0.,.05*T); q+=.55*v3(n3(q*.8,41),n3(q*.8+5.,42),n3(q*.8-7.,43)); a=1.; f=1.
            for k in ti.static(range(6)): e=v3(ti.sin(k*2.4+.6),ti.cos(k*2.4+.6),.7-.35*k)*s.fl[None]*ti.pow(f,.45); o+=w*a*n3(turn(q*f,k)+e,51+k)*(1-ss(.25,.75,px*f/.24)); a*=.70; f*=2.07
        return o
    @ti.func
    def mean(s,P,ph): # 曝光无穷久的密度：径向表由同一批轨迹统计而来。位置先轻轻揉一揉，相邻的雾就自己绞在一起
        o=0.; Q=P+.13*v3(n3(P*.95+v3(3.1,ph,1.7),81),n3(P*.95+v3(ph,7.3,-2.2),82),n3(P*.95+v3(-4.4,1.9,ph),83))
        for i in range(12):
            c=s.M[i]; r=(Q-c.xyz).norm(); x=ti.min(r/RT*(NR-1),NR-1.01); k=ti.cast(x,ti.i32); f=x-k; v=s.tab[0,k]*(1-f)+s.tab[0,k+1]*f; h=ti.exp(-(r/.62)**2); v+=.11*ti.exp(-(r/1.0)**2); o+=c[3]*v*ti.select(i%2==0,1+.05*(1-h),1+.07*h-.05*(1-h))
        return o
    @ti.kernel
    def fill(s,w:ti.f32,zh:ti.f32,ls:ti.f32,wi:ti.f32,wa:ti.f32,am:ti.f32,T:ti.f32,k:ti.f32,ph:ti.f32,of:ti.f32):
        px=w/s.w; kw=k*w*2*zh/s.d; kl=k*w*ls/s.LD
        for z,y,x in s.den:
            p0=v3((x+.5)/s.w-.5,(s.h*.5-y-.5)/s.w,(.5-(z+of)/s.d)*2*zh); P=p0*w; d=s.getd(p0,zh)
            if wi>0.: d+=wi*s.field(P)
            if wa>0.: d+=wa*s.mean(P,ph)
            e=ti.min(1.,ti.min(ti.min(z+.5,s.d-z-.5)/6.,1.)); d*=e
            if d*kw>2e-5: d*=ti.exp(am*(s.grain(P,px,T)-.16*am))
            s.den[z,y,x]=d*kw
        for z,y,x in s.sh:
            q=v3((x+.5)/s.LN-.5,(y+.5)/s.LN-.5,.5-(z+.5)/s.LD)*ls; P=(s.l[0]*q[0]+s.l[1]*q[1]+s.l[2]*q[2])*w; d=s.sd[z,y,x]
            if wi>0.: d+=wi*s.field(P)
            if wa>0.: d+=wa*s.mean(P,ph)
            s.sh[z,y,x]=d*kl
        for y,x in ti.ndrange(s.LN,s.LN):
            c=0.
            for z in range(s.LD): c+=s.sh[z,y,x]; s.sh[z,y,x]=c
    @ti.func
    def getl(s,p,ls):
        q=v3((p.dot(s.l[0])/ls+.5)*s.LN-.5,(p.dot(s.l[1])/ls+.5)*s.LN-.5,(.5-p.dot(s.l[2])/ls)*s.LD-1.2); q=ti.max(ti.min(q,v3(s.LN-1.01,s.LN-1.01,s.LD-1.01)),v3(0.,0.,0.)); i=q.cast(ti.i32); f=q-i; r=0.
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=s.sh[i[2]+c,i[1]+b,i[0]+a]*(f[0] if a else 1-f[0])*(f[1] if b else 1-f[1])*(f[2] if c else 1-f[2])
        return r
    @ti.func
    def lit(s,p,ls,ks): t=s.getl(p,ls)*ks; return .82*ti.exp(-t)+.16*ti.exp(-.28*t)+.012      # 直射光，雾里散开的光，和一点点底
    @ti.kernel
    def march(s,zh:ti.f32,ls:ti.f32,ks:ti.f32,of:ti.f32):
        for y,x in s.img:
            T=1.; C=0.
            for z in range(s.d):
                a=s.den[z,y,x]
                if a>1e-5: p=v3((x+.5)/s.w-.5,(s.h*.5-y-.5)/s.w,(.5-(z+of)/s.d)*2*zh); e=1-ti.exp(-a); C+=T*e*s.lit(p,ls,ks); T*=1-e
            s.img[y,x]=v2(C,T)
_V={}   # 几段共用一个渲染器，编译一次
def table(pa):
    """曝光无穷久的径向密度：把同一批轨迹（尖和三条臂上的雾）走很多趟，数出每一层里落了多少"""
    g=np.random.default_rng(3); R=[]
    for i in range(12):
        X=pa(i,g.uniform(0,4000,6000)); q=X.reshape(-1,3)+g.normal(size=(18000,3))*.09; u=np.sqrt(g.uniform(0,1,(6000,3,1))); a=(X*u).reshape(-1,3)+g.normal(size=(18000,3))*(SG*.62); R+=[np.linalg.norm(q,axis=1),np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)]
    r=np.concatenate(R); e=np.linspace(0,1,120)**1.5*RT; h=np.histogram(r,e)[0]/len(r)/(4/3*np.pi*np.diff(e**3)); c=(e[1:]+e[:-1])/2; h=np.exp(np.interp(np.arange(NR)/(NR-1)*RT,c,cv2.GaussianBlur(np.log(h+1e-6)[None],(0,0),2.2)[0])); return np.stack([np.maximum(h-h[-1],0)]*2).astype(np.float32)
class Core(Shot):
    def shoot(s,t): return desert.shoot(s,t)
    def setup(s):
        lumen.init(); s.pa=Paths(); new=(s.W,s.H) not in _V; s.v=_V.get((s.W,s.H)) or _V.setdefault((s.W,s.H),Mist(s.W,s.H)); new and s.v.tab.from_numpy(table(s.pa)); s.wd=s.ctx.film.width; g=s.ctx.film; s.see=desert.Seen(getattr(g,'f',g).width)
        g=np.random.default_rng(5); JS=s.J=int(40*max(1.,s.W/640)**2); s.S=np.stack([s.pa(i,g.uniform(0,4000,KS)) for i in range(12)]); s.G=g.normal(size=(12,KS,3,JS,3)).astype(np.float32); s.u=np.sqrt((np.arange(JS)+g.random((12,KS,3,JS)))/JS); s.R=Ro.random(12,random_state=11).as_matrix(); s.cut=s.stage(SNAP)
    strings=None
    def silk(s,T,w,d,a,g): # 弦网：上一段的那一张，一直铺到夸克跟前。d、a：三条绸索各到哪里为止（以画面宽为 1）、偏了多少角度；g：浓淡
        if s.strings is None: import strings; f=s.ctx.film; f=getattr(f,'f',f); s.strings=strings.Strings(SimpleNamespace(film=f,W=s.W,H=s.H,fps=s.ctx.fps,q=1.,K=s.K),{'t0':0.}); s.gain=1/strings.FOG
        return s.strings.net(s.ctx.film.when(w),s.see(w)/1e-35,ends=(d,a,g))[...,1]*s.gain
    def stage(s,T): # 三个夸克自己的位置。交汇点一直在原点，也就是画面正中；三个都从画外进来，此后在画面上只往里走。下面右边那个被拉住，断开后由断口生出的那个接替
        at=lambda a,l,z:np.array([l*np.cos(np.radians(a)),l*np.sin(np.radians(a)),z*l]); f=float(np.clip(s.wd(T)/1e-15,.05,20.)); d=arm(f); m=1+1.2*E(27.,30.,T); aD=-24+3*m*np.sin(.75*T+1.)
        A=at(97+3*m*np.sin(.7*T),top(f),.10); B=at(207+3*m*np.sin(.8*T),d*(1+.03*m*np.sin(1.1*T)),.08); D=at(aD,d,-.10); u=np.clip((T-24.5)/(SNAP-24.5),0,1); n=8; l=(d**n+(HOLD*f)**n)**(1/n); C=at(aD+13*u**1.6,l,-.10)
        if T<=SNAP: return np.array([A,B,C]),None,u**1.4,C*d/l      # 断口就在它本来该在的那个距离上
        h=T-SNAP; c,x=s.cut[0][2],s.cut[3]; D1=at(aD+13*np.exp(-(h/.45)**1.5),d*(1-.06*np.exp(-h/.32)*np.sin(h*10)),-.10); cm=(c+x)/2; k=.40+.60*np.exp(-(h/.16)**1.2); go=cm+(NUC[NEAR]-cm)*(1-np.exp(-(h/1.05)**1.45)); return np.array([A,B,D1]),np.array([go+(x-cm)*k,go+(c-cm)*k]),np.exp(-(h/.30)**1.3),x
    def cluster(s,T): # 12 个中心：三个 α 各自轻轻颤动、涨缩，整个核极慢地转；质子不动
        N=NUC-NUC.mean(0); o=[]; h=churn(T); g=E(28.2,31.2,T); R=turnz(.045*(T-29)+.05*h)
        for k in range(3):
            q=N[4*k:4*k+4]; c=q.mean(0); a=.10*np.sin(.7*T+k*2.1)+(.34*g*np.sin(.62*h+k*2.1+.4) if k else 0.)
            for j in range(4): p=j+4*k; o.append(c*(1+.025*np.sin(.9*T+k*2.1))+turnz(a)@(q[j]-c)*(1+.035*np.sin(1.3*T+j*1.7+k))+(.17*g*np.sin(np.array([1.05,.93,1.17])*h*(1+.13*(p%5))+p*np.array([1.9,2.7,3.3])) if p else 0.))
        o=np.array(o)@R.T; return o-o[0]+C0*E(28.2,31.2,T)
    def quarks(s,i,T,X): # 第 i 个核子里三个夸克的位置，相对它的中心。都是同一个 Y 形，朝向各不相同，各自慢慢晃
        if i==0: return X
        a=np.radians(np.array([90,210,330])+9*np.sin(.8*T+i*1.7+np.array([0,2.1,4.2]))); l=.40*(1+.08*np.sin(1.1*T+i*2.3+np.array([0,1.9,3.7]))); return np.stack([l*np.cos(a),l*np.sin(a),.06*np.sin(.9*T+a*2)],1)@s.R[i].T
    def frame(s,t,w):
        T=s.shot['t0']+t; f=w/1e-15; F=float(np.clip(f,.05,20.)); k=min(20./f,1.); v=s.v; on=S_(.10,.32,f); X,Q,y,xc=s.stage(T); c=np.zeros((s.H,s.W),np.float32)
        now=1-E(26.6,31.2,T); e=E(26.3,28.8,T); many=(20**e-1)*20/19      # now：此刻的三条臂还占多少；e：曝光拉得多长；many：叠上去的雾有多少。曝光越长，雾从臂上化得越开、叠得越厚，最后就是平均密度；三个尖一直亮着，直到小得看不见
        if on>0:
            v.fl[None]=churn(T); v.sg[None]=SG*(1-np.exp(-.15*F/SG)); N=s.cluster(T); near=[i for i in range(12) if np.abs(N[i,0])<F*.5+1. and np.abs(N[i,1])<F*.28+1.]; seg=[]; dots=[]; tips=[]
            Y={i:s.quarks(i,T,X)+N[i]*(i>0) for i in near}      # 质子自己的交汇点就在原点
            for i in near:
                J=N[i]*(i>0); a=now*(1+2.*E(26.8,28.6,T))
                if i>0 and T<27.: continue
                for j,x in enumerate(Y[i]):
                    if i==0 and j==2 and T<=SNAP: o=.25*(1-y)**1.5; seg+=[(x,xc,a,-1-y,0,o,0,1),(xc,J,a,1+y,o,0,1,0)]
                    else: seg.append((x,J,a,1+y*(i==0 and j==2)))
                    dots.append((x,1.)); tips.append((6 if i==0 and j==2 and T>SNAP else j if i==0 else 9+3*i+j,x,1.))      # 每个尖有自己的编号，四周的雾就一直是自己的花纹
            if T<=SNAP: dots.append((xc,y**8)); tips.append((3,xc,y**5))
            else: m=(1-E(27.6,29.,T)); seg.append((Q[0],Q[1],.6*m*now,-1-y)); dots+=[(q,m) for q in Q]; tips+=[(4,Q[0],m),(11,Q[1],m)]
            Zm=np.abs(N[:,2]).max()+1.; ls_=max(Zm,.1) if F>1.6 else .6*F+.1; zh=float(np.clip(1.15*ls_/F,.20,.60)) if F>1.6 else .60; zh=zh+(.60-zh)*(1-S_(1.6,2.6,F)); ls=2*np.sqrt(.60**2+.38**2+zh**2)
            A=np.zeros((NS,4),np.float32); B=A.copy(); G=A.copy()
            for i,(a,b,g,z,*j) in enumerate(seg): A[i]=[*a,g if now>.001 else 0]; B[i]=[*b,z]; G[i]=j or 0
            v.A.from_numpy(A); v.B.from_numpy(B); v.C.from_numpy(G); q=np.zeros((NQ,4),np.float32); z=.55*max(arm(min(F,1.5)),.02)*now
            for i,x,a in tips: q[i]=[*x,z*a if z*a>.004*min(F,1.) else 0.]
            v.Q.from_numpy(q); M0=.0060*20*many/20      # .0060：三条臂在平常长度时的总质量
            M=np.zeros((NM,4),np.float32); M[:12,:3]=N; M[:12,3]=1.; v.M.from_numpy(M); wa=E(28.,29.2,T)      # 曝光长到一定程度，叠成的密度就与走无数趟的平均一样了，改用算好的那一份
            v.dep.fill(0.); v.sd.fill(0.)
            if many>0 and wa<1:
                C=[]; JS=s.J      # 每条臂上撒多少点：画幅越大格子越细，点也越多，才没有麻点
                for i in near: Z=Y[i][None]*(1-e)+(s.S[i]+N[i])*e; J=(N[i]*((i>0)*(1-e)+e)); u=s.u[i][...,None]; sig=np.where(np.arange(JS)%5<2,.09,SG*.62)[:,None]*(.35+.65*e); u=np.where((np.arange(JS)%5<2)[:,None],1.,u); C.append(np.c_[(J+(Z[:,:,None]-J)*u+s.G[i]*sig).reshape(-1,3)/F,np.full(KS*3*JS,M0*(1-wa)/(KS*3*JS)/F**3)])
                v.drop(np.concatenate(C).astype(np.float32),zh,ls); v.soft()
            kap=(1.45+.50*S_(.25,.9,F)+.75*E(24.3,25.5,T)*(1-E(26.8,29.5,T)))*on*(1+S_(3.,9.,F)); am=2.3*now**.5+1.0*(1-now**.5); ks=.85+.55*(1-now**.5)+2.2*S_(1.8,5.5,F); v.fill(F,zh,ls,now,wa*M0,am,T,kap,.11*T+.42*churn(T),slide(T)); v.march(zh,ls,ks,slide(T)); a=v.img.to_numpy(); c=cv2.resize(a[...,0],(s.W,s.H),interpolation=cv2.INTER_CUBIC).clip(0)
            tip=(1-S_(6.,17.,F))*on
            if tip>0: # 尖：雾在那里收成一点，一两个像素大小，被侧光照亮，外面一圈极淡的晕
                g=1.35*max(s.K,.45); y_,x_=np.mgrid[:s.H,:s.W]
                for q,a in dots:
                    X_=q[0]/F*s.W+s.W/2-.5; h=s.H/2-q[1]/F*s.W-.5; R=9*g; i=slice(max(int(h-R),0),max(int(h+R)+2,0)); j=slice(max(int(X_-R),0),max(int(X_+R)+2,0)); r=(x_[i,j]-X_)**2+(y_[i,j]-h)**2; b=a*tip*(1.9*np.exp(-r/(2*g*g)*1.6)+.30*np.exp(-r/(2*(3*g)**2))); c[i,j]=np.maximum(c[i,j],b.astype(np.float32))
            c=c*np.clip(c,1e-6,None)**.38*1.45*(1+.30*S_(2.,7.,F))      # 压一压灰，暗处回到纯黑
        g=(1-.65*E(23.8,25.6,T))*(1-E(26.2,27.8,T))
        if g>0: # 绸索织到夸克跟前；雾浓起来，它就留在雾里面当筋骨，慢慢化掉
            p=[X[0],X[1],X[2]]; h=T-SNAP; d=np.array([np.hypot(*q[:2]) for q in p])/f
            if 0<h<.6: d[2]+=(np.hypot(*s.cut[0][2][:2])-np.hypot(*xc[:2]))/f*np.exp(-h/.08)
            c=c+s.silk(T,w,d,np.array([np.arctan2(q[1],q[0]) for q in p]),1.)*g*(1+.30*E(11.60,11.85,T)*(1-E(12.0,15.,T)))      # 片中 13.23 秒的低音：绸面随之亮一亮
        if k<1: # 画面宽超过 20 飞米以后，按 20 飞米拍好，再缩小放回正中，直到成为一粒软点
            g=max(k,1.6/s.W); B=lambda a:cv2.GaussianBlur(a,(0,0),max(.42/g,.3)) if g>.02 else lens.blur(a,.42/g); M2=np.float32([[1/g,0,(1-1/g)*(s.W-1)/2],[0,1/g,(1-1/g)*(s.H-1)/2]]); c=cv2.warpAffine(B(c),M2,(s.W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0.)
            a=S_(1200,4600,f); c=c*(1+3.2*S_(22,450,f))*(1-a)
            if a>0: import orbitals; c=c+a*orbitals.speck(s.W,s.H,s.K,w/1e-10,np.zeros((1,3)),np.ones(1))      # 小到两三个像素才换成光点，在那之前一直是核本来的样子；画法与下一段相同
        return silver(c.astype(np.float32))
make=Core
