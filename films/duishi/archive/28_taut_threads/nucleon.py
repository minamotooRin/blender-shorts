"""核物质：从质子里的一个夸克拉远到整个碳原子核，再到原子的空，全程是同一个空间、同一种材料：一团被一盏侧光照着、会给自己投影子的薄雾。长度单位：飞米。
质子就是三个夸克的长曝光。起先快门极短，看得见三个尖：夸克没有测出过大小，不画成球，只是雾收到最浓的那一点。雾是色场的能量，沿三条粗细一定的管子连着三个尖；
三个尖挨得近时管子叠在一起，中间最浓，看着是一片实心的三角；离得远才分得出三条臂，收成 Y 形（格点计算 hep-lat/0606016：没有空心的三角）。
一个夸克被拉远，管子绷细、断开，断口生出一对新夸克。随后快门不再合上，画面越拉越远，夸克来回得越来越快：尖拖出光迹，光迹一层层叠起来，叠成的就是质子的密度。
密度不是另画的：每一刻的画面都是同一批轨迹从快门打开到此刻的时间平均。所以质子没有壳，也没有边，由里到外渐渐没掉。中子、其余核子和那个介子都是这样来的。
介子由两个夸克曝光而成，大小按实测的电荷半径取核子的 0.78 倍。质子和中子的物质密度几乎一样，画面也就几乎一样；电荷分布的差别只留了百分之几的明暗。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import silver, n3; from shortkit.tix import *
E=lambda a,b,t:float(lens.sm(a,b,t)); S_=lambda a,b,x:E(np.log(a),np.log(b),np.log(x))
KEYL=(-.80,.50,.36)      # 侧光：与后面电子云的侧光同一个方向
SG=.078      # 场管的半径（飞米）。格点算出来约 .38；照实画，三个尖就全淹在一团里，画面取细到五分之一
RMS=.80      # 夸克到核子中心的方均根距离（飞米）：介于测得的质量半径和电荷半径之间
NS=10; NM=13; NR=256; RT=2.6      # 场管最多几段；12 个核子加一个介子；径向表的格数和长度
LT,LS=float(np.log(2.5e-5/SG)),float(np.log(.008/SG))      # 雾的旋臂只在离夸克比 LS 更远的地方才有；再往里近乎沿径向：变焦拉远时，旋臂看上去像在转，不像在缩。LT 是旋臂起先松开的地方，离夸克 0.022 飞米以外的样子仍由它定
def tiny(T): # 夸克没有大小，画面上它是一个还在变细的亮点：按 1920 宽的像素计，半径从一个多像素一路收到三分之一个像素
    return .28*np.exp(.75*max((23.9-T)/14.8,0.)**1.5+.55*np.exp(-max(T-9.1,0.)/.9))
def point(d2,T,K): # 一个尖，d2 是离它多远的平方（像素）。比一个像素还细的时候，光照样一点不少地落进这个像素：越细越暗，而不是越细越粗，走到哪里都不闪
    q=(tiny(T)*K)**2; e=q+.27; return ((2.4+2.2*S_(1.,23.9/9.,max(T,9.)/9.))*q/e*np.exp(-d2/(2*e))).astype(np.float32)
GONE=24.6-1.6,25.6-1.6      # 三个夸克都进画面时，场丝已经化进雾里
NET=1.5e-18,4e-17,.012,.045      # 场丝从离中心多远处起、到哪里长齐，又从哪里起化进雾里、到哪里化完（飞米）
DIM=.25      # 还看不出夸克的那十几个数量级里，雾有多浓
SNAP=25.99; OPEN=26.55      # 场绷断的一刻；快门打开、不再合上的一刻
# 碳 12 的 12 个核子：每四个一组、边长 1.76 飞米的四面体就是一个 α 粒子（两个质子两个中子），三个 α 排成边长 3.8 飞米的三角形。坐标以第 0 个核子（前面一直在看的那个质子）为原点，它在最前面；双数是质子，单数是中子
NUC=np.array([[0,0,0],[1.71,-.08,.44],[.82,1.43,.62],[1.21,.82,-.99],[-1.79,-2.35,-2.36],[-.49,-3.13,-1.46],[-.82,-1.41,-1.23],[-.11,-1.98,-2.74],[-1.72,1.05,-2.26],[-3.45,1.28,-2.01],[-2.3,2.04,-.92],[-2.52,.29,-.89]])
NEAR=1; MES=12      # 介子飞向的那个邻居（中子）；介子排在十二个核子之后
def turnz(a): c,k=np.cos(a),np.sin(a); return np.array([[c,-k,0],[k,c,0],[0,0,1]])
def arm(f): x=(f/1.49)**.6; return .42*x/(1+x**3)**(1/3)      # 三个夸克离得多远：起先挨得近，彼此几乎自由，随后散开到平常的距离
def passes(T): x=np.maximum(np.asarray(T,float)-OPEN,0); return .75*x*x*np.exp(1.55*x)      # 快门打开以后，夸克一共来回了多少趟。钟随拉远越走越快
TT=np.linspace(OPEN,OPEN+6,4000); PT=passes(TT); when=lambda p:np.interp(p,PT,TT)
F0=1.6e-5      # 画面宽小于这个数（飞米）以后，四周的雾在每个尺度上都一样，按 F0 来画，只把花纹的相位接着往里推。这样从弦网一直到夸克，雾一刻不停地往中间缩
SEEN=27.45; RATE=8.      # 从这一刻起，看得见的光迹改按每秒 8 趟往前走，相邻两帧还接得上；真正的钟早已一帧好几趟，照实画就只剩一帧一换的划痕。叠起来的密度始终按真正的钟算
VT=np.gradient(PT,TT); VT=np.where(TT<=SEEN,VT,RATE+(np.interp(SEEN,TT,VT)-RATE)*np.exp(-np.maximum(TT-SEEN,0)/.25)); PV=np.r_[0,np.cumsum((VT[1:]+VT[:-1])/2*np.diff(TT))]
seen=lambda T:float(passes(T)) if T<=SEEN else float(np.interp(T,TT,PV)+passes(SEEN)-np.interp(SEEN,TT,PV))
CH0,CH1,CHV=27.4,30.0,1.25
def churn(T): # 雾翻涌的钟。光迹叠满以后，单独的一趟已经看不出来，雾却不能就此停住：叠成的密度接着翻，核子接着晃。从光迹还看得见的时候慢慢起步，到 CH1 走匀
    x=np.clip((T-CH0)/(CH1-CH0),0,1); return float(CHV*((CH1-CH0)*(x**3-x**4/2)+max(T-CH1,0)))
def slide(T): # 切片在纵深里挪了多少格（取小数）。画面宽到七飞米以前，切片的间距跟着画面长，雾最细的那层纹理随之闪动；此后间距不再变，闪动会在一两格里停住。所以从那时起让切片自己慢慢往里挪，再用四秒匀匀地停下
    g=np.linspace(29.6,34.6,501); r=4.6*np.array([E(29.55,29.95,x)*(1-E(30.1,34.4,x)) for x in g]); return float((.5+np.interp(T,g,np.r_[0,np.cumsum((r[1:]+r[:-1])/2)*(g[1]-g[0])]))%1)
class Paths:
    """每个核子里三个夸克的轨迹：以“趟”计的时间的光滑函数，质心不动（谐振子夸克模型的两个内部坐标），另有一个慢慢涨缩的总尺度，长时间平均下来就是由里到外平滑减弱、没有边的密度"""
    def __init__(s,seed=45):      # 这一组起步时三个尖张得开，头一趟就看得出三道光迹
        g=np.random.default_rng(seed); s.a=g.normal(size=(NM,2,3,5)); s.a/=np.sqrt((s.a**2).sum(-1,keepdims=True)/2); s.f=g.uniform(.62,1.38,(NM,2,3,5)); s.p=g.uniform(0,6.28,(NM,2,3,5)); s.b=g.uniform(.13,.41,(NM,3)); s.q=g.uniform(0,6.28,(NM,3))
    def __call__(s,i,t): # 第 i 个核子在 t 趟时三个夸克相对质心的位置 (n,3,3)
        t=np.atleast_1d(t)[:,None,None,None]; y=(s.a[i]*np.cos(6.28319*s.f[i]*t+s.p[i])).sum(-1); g=np.exp(.20*np.sin(6.28319*s.b[i]*t[...,0,0]+s.q[i]).sum(-1)*.8)*.52*RMS/.75; g=g*(1-.34*np.exp(-t[:,0,0,0]/1.5)); r,l=y[:,0]*g[:,None],y[:,1]*g[:,None]
        if i==MES: r=r*.78; return np.stack([r*.72,-r*.72],1)
        return np.stack([r/2**.5+l/6**.5,-r/2**.5+l/6**.5,-2*l/6**.5],1)
W8=[-1.5,-.5,.5,1.5]
@ti.data_oriented
class Mist:
    """体积：dep 是落进格子的曝光，den 是加上此刻的场和纹理以后的雾；sh 沿着光的方向累加，给出自己挡住的光；fx 是比格子细的光迹，按虚实分四层"""
    def __init__(s,W,H):
        s.W,s.H=W,H; q=max(2,int(round(W/640))); s.w,s.h,s.d=W//q,H//q,56; s.LN,s.LD=128,40; f=lambda *a:ti.field(ti.f32,a); s.ew,s.eh,s.ed=s.w//2,s.h//2,s.d//2; e=(s.ed,s.eh,s.ew); s.dep=f(*e); s.tmp=f(*e); s.tm2=f(*e); s.den=f(s.d,s.h,s.w); s.sh=f(s.LD,s.LN,s.LN); s.sd=f(s.LD,s.LN,s.LN); s.img=ti.Vector.field(2,ti.f32,(s.h,s.w)); s.tz=f(s.d,s.h,s.w); s.fx=f(4,H,W)
        s.A=ti.Vector.field(4,ti.f32,NS); s.B=ti.Vector.field(4,ti.f32,NS); s.C=ti.Vector.field(4,ti.f32,NS); s.Q=ti.Vector.field(4,ti.f32,8); s.M=ti.Vector.field(4,ti.f32,NM); s.tab=ti.field(ti.f32,(2,NR)); s.lo=ti.field(ti.f32,()); s.fl=ti.field(ti.f32,()); s.l=ti.Vector.field(3,ti.f32,3); l=np.array(KEYL); l/=np.linalg.norm(l); u=np.cross([0,0,1.],l); u/=np.linalg.norm(u)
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
            if a[3]>0.:
                d=b.xyz-a.xyz; L=d.norm()+1e-9; e=d/L; r0=(P-a.xyz).norm()+j[0]; r1=(P-b.xyz).norm()+j[1]; h=(P-a.xyz).dot(e); u=ti.max(ti.min(h,L),0.); g=SG*(1-.45*ti.max(ti.abs(b[3])-1.,0.)); c=1.15
                R=g*(1-ti.exp(-c*r0/g))
                if b[3]<0.: R=ti.min(R,g*(1-ti.exp(-c*r1/g)))
                R=ti.max(R,1e-7); q=ti.exp(-((P-a.xyz-e*u).norm()/R)**2)
                if j[2]>0.: q=mix(q,ti.exp(-((P-a.xyz-e*ti.min(h,L)).norm()/R)**2)*ss(-R,R,h),j[2])      # 与另一段相接的那一头不收口，两段各占一半，合起来正好是一根
                if j[3]>0.: q=mix(q,ti.exp(-((P-a.xyz-e*ti.max(h,0.)).norm()/R)**2)*ss(-R,R,L-h),j[3])
                o+=a[3]*(1-.45*(u/L)**2*ti.select(b[3]>0.,1.,0.))*q*(g/R)
        return o
    @ti.func
    def grain(s,P,px,T): # 雾的起伏。尖的近旁，起伏随到尖的距离按比例缩小，绕着尖慢慢旋开，每个尺度上都一样；离开尖就是平常的烟
        o=0.; w=1.
        for k in range(5):
            q=s.Q[k]
            if q[3]>0.:
                d=P-q.xyz; r=d.norm()+1e-12; W=ti.exp(-(r/q[3])**2)*w
                if W>.01: L=ti.log(r/SG)+s.lo[None]; v_=ti.max(L-LS+1.,0.); g_=ti.select(L<LS+1.,LS+v_*v_*.25,L); u=rot2(v2(d[0],d[1])/r,.22*g_+.63*(LT+1.5*ti.log(1.+ti.exp((g_-LT)/1.5)))+.07*T+k*2.); e=v3(u[0],u[1],d[2]/r)*1.35+v3(.31,.52,.80)*(L*.62+.05*T+k*9.); o+=W*(n3(e,31)+.62*n3(turn(e*2.1,1)+v3(3.,0.,L*.5),32)+.40*n3(turn(e*4.3,2)+v3(0.,L*1.1,5.),33)+.22*n3(turn(e*8.7,3)+v3(L*2.,1.,9.),34)); w-=W
        if w>.01:
            q=P/.24+v3(.03*T,0.,.05*T); q+=.55*v3(n3(q*.8,41),n3(q*.8+5.,42),n3(q*.8-7.,43)); a=1.; f=1.
            for k in ti.static(range(6)): e=v3(ti.sin(k*2.4+.6),ti.cos(k*2.4+.6),.7-.35*k)*s.fl[None]*ti.pow(f,.45); o+=w*a*n3(turn(q*f,k)+e,51+k)*(1-ss(.25,.75,px*f/.24)); a*=.70; f*=2.07
        return o
    @ti.func
    def mean(s,P,ph): # 曝光无穷久的密度：径向表由同一批轨迹统计而来。位置先轻轻揉一揉，相邻的雾就自己绞在一起
        o=0.; Q=P+.13*v3(n3(P*.95+v3(3.1,ph,1.7),81),n3(P*.95+v3(ph,7.3,-2.2),82),n3(P*.95+v3(-4.4,1.9,ph),83))
        for i in range(NM):
            c=s.M[i]
            if c[3]>0.:
                r=(Q-c.xyz).norm(); m=1 if i==MES else 0; g=ti.select(m==1,.78,1.); x=ti.min(r/g/RT*(NR-1),NR-1.01); k=ti.cast(x,ti.i32); f=x-k; v=(s.tab[0,k]*(1-f)+s.tab[0,k+1]*f)/g**3; h=ti.exp(-(r/.62)**2); v+=.11*ti.exp(-(r/1.0)**2); o+=c[3]*v*ti.select(i%2==0 or m==1,1+.05*(1-h),1+.07*h-.05*(1-h))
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
                a=s.den[z,y,x]; s.tz[z,y,x]=T
                if a>1e-5: p=v3((x+.5)/s.w-.5,(s.h*.5-y-.5)/s.w,(.5-(z+of)/s.d)*2*zh); e=1-ti.exp(-a); C+=T*e*s.lit(p,ls,ks); T*=1-e
            s.img[y,x]=v2(C,T)
    @ti.kernel
    def trail(s,P:ti.types.ndarray(),zh:ti.f32,ls:ti.f32,ks:ti.f32): # 每行：位置，质量（已换成一个像素上的光学厚度），虚实（0 到 3）
        for n in range(P.shape[0]):
            p=v3(P[n,0],P[n,1],P[n,2]); x=(p[0]+.5)*s.W-.5; y=s.H*.5-p[1]*s.W-.5; i=ti.cast(ti.floor(x),ti.i32); j=ti.cast(ti.floor(y),ti.i32); fx=x-i; fy=y-j
            if 0<=i<s.W-1 and 0<=j<s.H-1:
                a=ti.min(ti.cast((p[0]+.5)*s.w,ti.i32),s.w-1); b=ti.min(ti.cast(s.h*.5-p[1]*s.w,ti.i32),s.h-1); z=ti.max(ti.min(ti.cast((.5-p[2]/(2*zh))*s.d,ti.i32),s.d-1),0); m=P[n,3]*(.25+.75*s.lit(p,ls,ks))*(.2+.8*s.tz[z,b,a]); g=P[n,4]; k=ti.min(ti.cast(g,ti.i32),2); f=g-k
                for c,d,e in ti.static(ti.ndrange(2,2,2)): s.fx[k+c,j+d,i+e]+=m*(f if c else 1-f)*(fy if d else 1-fy)*(fx if e else 1-fx)
_V={}   # 几段共用一个渲染器，编译一次
def table(pa):
    """曝光无穷久的径向密度：把同一批轨迹（尖和三条臂上的雾）走很多趟，数出每一层里落了多少"""
    g=np.random.default_rng(3); R=[]
    for i in range(12):
        X=pa(i,g.uniform(0,4000,6000)); q=X.reshape(-1,3)+g.normal(size=(18000,3))*.09; u=np.sqrt(g.uniform(0,1,(6000,3,1))); a=(X*u).reshape(-1,3)+g.normal(size=(18000,3))*(SG*.62); R+=[np.linalg.norm(q,axis=1),np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)]
    r=np.concatenate(R); e=np.linspace(0,1,120)**1.5*RT; h=np.histogram(r,e)[0]/len(r)/(4/3*np.pi*np.diff(e**3)); c=(e[1:]+e[:-1])/2; h=np.exp(np.interp(np.arange(NR)/(NR-1)*RT,c,cv2.GaussianBlur(np.log(h+1e-6)[None],(0,0),2.2)[0])); return np.stack([np.maximum(h-h[-1],0)]*2).astype(np.float32)
class Core(Shot):
    BETA=.42      # 质量里归夸克自己（光迹）的那一份，其余是场
    def setup(s):
        lumen.init(); s.pa=Paths(); new=(s.W,s.H) not in _V; s.v=_V.get((s.W,s.H)) or _V.setdefault((s.W,s.H),Mist(s.W,s.H)); new and s.v.tab.from_numpy(table(s.pa)); s.g=np.random.default_rng(5); s.wd=s.ctx.film.width; s.G=s.g.normal(size=(1<<20,3)).astype(np.float32); s.U=s.g.uniform(0,1,(1<<20,2)).astype(np.float32); s.c0=s.stage(OPEN)[0].mean(0)
    def stage(s,T): # 快门打开以前，三个夸克自己的位置。第一个起先就在原点；第三个被拉远，断开后由断口生出的那个接替。返回 (三个夸克, 介子的两个夸克, 交汇点, 绷紧的程度, 断口)
        at=lambda a,l,z:np.array([l*np.cos(np.radians(a)),l*np.sin(np.radians(a)),z*l]); f=float(np.clip(s.wd(T)/1e-15,F0,20.)); d=arm(f); h=26*S_(.9,2.4,f)
        A=at(97+4*np.sin(.7*T),.21*f/(1+(f/1.7)**2)**.5*S_(.012,.40,f),.55); B=at(206+h+3*np.sin(.8*T),d*(1+.04*np.sin(1.1*T)),.42); at3=lambda T,d:at(-24+3*np.sin(.9*T+1),d,-.50); D=at3(T,d); u=np.clip((T-24.1)/(SNAP-24.1),0,1)
        if T<=SNAP: C=at(-24+3*np.sin(.9*T+1)+22*u**1.6,d+.36*u**2.4,-.50+.34*u); J=(A+B+D)/3; return np.array([A,B,C]),None,J,u,J+(C-J)*.44
        if not hasattr(s,'cut'): a,_,j,_,x=s.stage(SNAP); s.cut=(a[2],x)
        c,x=s.cut; h=T-SNAP; rec=1-np.exp(-(h/.40)**1.3); J=(A+B+D)/3; D1=x+(D-x)*rec+(D-x)*.22*np.exp(-h/.5)*np.sin(h*7)*rec; Q=np.array([c+(x-c)*.10*rec,x+(c-x)*.55*rec]); return np.array([A,B,D1]),Q,J,1-rec,x
    def cluster(s,T): # 12 个中心：三个 α 各自轻轻颤动、涨缩，整个核极慢地转；质子不动
        N=NUC-NUC.mean(0); o=[]; h=churn(T); g=E(28.2,31.2,T); R=turnz(.045*(T-29)+.05*h)
        for k in range(3):
            q=N[4*k:4*k+4]; c=q.mean(0); a=.10*np.sin(.7*T+k*2.1)+(.34*g*np.sin(.62*h+k*2.1+.4) if k else 0.)
            for j in range(4): p=j+4*k; o.append(c*(1+.025*np.sin(.9*T+k*2.1))+turnz(a)@(q[j]-c)*(1+.035*np.sin(1.3*T+j*1.7+k))+(.17*g*np.sin(np.array([1.05,.93,1.17])*h*(1+.13*(p%5))+p*np.array([1.9,2.7,3.3])) if p else 0.))
        o=np.array(o)@R.T; return o-o[0]+s.c0
    def quarks(s,i,t,N): # 第 i 个核子在 t 趟时的夸克，绝对位置。质子和介子从快门打开那一刻的样子接过来
        X=s.pa(i,t)
        if i in (0,MES):
            t=np.atleast_1d(t); k=np.exp(-t/.35); T=when(t); g=t<3.; X=X.copy()
            if g.any():
                Y0=s.pa(i,0.)[0]; q=np.array([s.stage(x)[0 if i==0 else 1] for x in T[g]]) if g.sum()<40 else None
                if q is None: e=np.linspace(0,min(t.max(),3.),40); Z=np.array([s.stage(x)[0 if i==0 else 1] for x in when(e)]); q=np.stack([[np.interp(t[g],e,Z[:,a,b]) for b in range(3)] for a in range(Z.shape[1])]).transpose(2,0,1)
                c=s.c0 if i==0 else s.stage(OPEN)[1].mean(0); X[g]+=(q-c-Y0)*k[g][:,None,None]
        return X+N[i]
    def expose(s,i,p,N,F,m,W,T):
        """第 i 个核子从快门打开到第 p 趟的曝光。返回落进格子的点，和比格子细的光迹。m 是它的质量；W 只取最近多少趟，更早的归入曝光无穷久的密度"""
        n3_=3 if i<MES else 2; px=F/s.W; sig=lambda a:.115*(1-np.exp(-(a/.42)**.95)); C=[]; L=[]; K=max(s.K,.33)
        # 新近的一段：沿轨迹密密地取。快门打开后不久（so 从 0 到 1），光迹就化开：头上不留亮点，越往后越宽、越淡，留得也越长，几道弯弯的光迹叠着散进雾里
        so=E(26.55,26.92,T); pd=seen(T); A1=min(pd,.55+2.2*so); tau=.42+1.1*so; n=int(np.clip(A1*5.2/px/.8,60,9000)); a=(np.arange(n)+.5)/n*A1; X=s.quarks(i,pd-a,N); w=m*s.BETA/n3_*A1/n/p*(1+.5*so)*(p/pd)**(.8*(1-E(27.8,29.,T)))*(1-so*np.exp(-(a/.22)**2)); age1=A1; sf=lambda a:np.hypot(.011*so,.115*(1-np.exp(-(a/tau)**.95))); sp=sf(a)/px/K; lev=np.interp(np.log(np.maximum(sp,1e-3)),np.log([1.2,3.4,9.6,27.]),[0.,1.,2.,2.999]); fine=1-np.clip((np.log(np.maximum(sp,1e-3))-np.log(11.))/np.log(27/11.),0,1)
        q=np.concatenate([np.c_[X[:,k],w*fine,lev] for k in range(n3_)]); q=q[q[:,3]>0]; q[:,:3]/=F; L.append(q); J=40; e=np.nonzero(fine<1)[0]
        if len(e):
            st=max(len(e)//2000,1); e=e[::st]; r=np.arange(len(e)*J)*7919+i*31337; g=s.G[r%len(s.G)].reshape(len(e),J,3)
            for k in range(n3_): Q=X[e,k][:,None]+np.roll(g,k,1)*sf(a[e])[:,None,None]; C.append(np.c_[Q.reshape(-1,3),np.repeat(w[e]*(1-fine[e])*st/J,J)])
        # 更早的：时间上均匀的格点，格子随趟数变多而放稀，稀的那一级是密的那一级的子集
        old=min(p,W)
        if old>age1:
            x=np.log2(max(old,.6)/700); l=np.floor(x); h=2.**l; fr=x-l; k0=int(np.ceil((p-old)/h)); k1=int(np.floor((p-age1)/h)); k=np.arange(k0,k1+1)
            if len(k): t=k*h; ww=np.where(k%2==0,1+fr,1-fr)*h/p*m; X=s.quarks(i,t,N); a=p-t; J=64; g=s.G[((k[:,None]*J+np.arange(J))*13+i*7717)%len(s.G)]; C+=[np.c_[(X[:,q][:,None]+np.roll(g,q,1)*sig(a)[:,None,None]).reshape(-1,3),np.repeat(ww*s.BETA/n3_/J,J)] for q in range(n3_)]
        # 场：同一批时刻，落在三条臂上
        a0=min(p,.08)
        if (old-a0)*700>old:      # 从零开始一点点加进来；攒够几份才画的话，雾会在一格里忽然亮起来
            x=np.log2(old/700); h=2.**np.floor(x); fr=x-np.floor(x); k=np.arange(int(np.ceil((p-old)/h)),int(np.floor((p-a0)/h))+1); t=k*h; ww=np.where(k%2==0,1+fr,1-fr)*h/p*m*(1-s.BETA); X=s.quarks(i,t,N); c=X.mean(1); J=64; ix=((k[:,None]*J+np.arange(J))*17+i*3511)%len(s.G); g=s.G[ix]; u=np.sqrt(s.U[ix]); a=p-t
            for q in range(n3_): b=X[:,q][:,None]; z=u[...,:1]; R=SG*(1-np.exp(-1.15*(1-z)*np.linalg.norm(X[:,q]-c,axis=1)[:,None,None]/SG)); C.append(np.c_[(c[:,None]*(1-z)+b*z+np.roll(g,q,1)*np.sqrt((R*.7071)**2+sig(a)[:,None,None]**2)).reshape(-1,3),np.repeat(ww/n3_/J,J)])
        return C,L
    def net(s,T,f,X,J,sh): # 夸克四周绷紧的场丝（flux.py）
        import flux
        if not hasattr(s,'fx'): s.fx=flux.Flux(s.W,s.H)
        gain=lambda L:float(lens.sm(np.log(NET[0]),np.log(NET[1]),L))*(1-float(lens.sm(np.log(NET[2]),np.log(NET[3]),L)))
        return s.fx.draw(f,T,gain,C=X[0]/f,sh=sh,axis=(J-X[0])/np.linalg.norm(J-X[0]),bend=(np.log(.0035),np.log(.09)),end=(np.log(.018),np.log(.075)))*(.66+.34*S_(6.3e-6,1.6e-5,f))*(1.5-.5*S_(3e-7,6e-6,f))      # 片中 13.23 秒的低音响起时，场丝一齐亮起来
    def frame(s,t,w,tip=True,sh=None): # tip=False：正中的尖另外画。返回（雾和尖，场丝）：场丝自己带着变焦的拖影，不再叠第二次。sh 是快门打开期间画面宽变了多少（对数）
        T=s.shot['t0']+t; f=w/1e-15
        F=float(np.clip(f,F0,20.)); k=min(20./f,1.); v=s.v; v.lo[None]=float(np.log(min(f/F0,1.))); v.fl[None]=churn(T); p=float(passes(T)); u=np.clip(np.log(F/6e-5)/np.log(130.),0,1); on=float(u*u*(3-2*u)); on=(on**4+(DIM+(.29-DIM)*S_(6.3e-6,6e-5,f))**4)**.25*(.5+.5*S_(.09,.25,f)); N=s.cluster(T)      # 弦网缩成的那个尖一直在正中；到片中 13.23 秒的低音，四周的雾浓起来
        X,Q,J,y,xc=s.stage(T); seg=[]; dots=[]; mes=.42      # 介子的质量：两个夸克的一小团，比核子淡
        if T<=SNAP:
            o=.30*(1-y)**1.5; seg=[(X[0],J,1,1),(X[1],J,1,1),(X[2],xc,1,-1-y,0,o,0,1),(xc,J,1,1+y,o,0,1,0)]; dots=[(X[0],1),(X[1],1),(X[2],1),(xc,y**9)]; tips=[*X,xc,xc]; tw=[1,1,1,y**5,y**5]
        else: jn=np.exp(-(T-SNAP)/.10); seg=[(X[0],J,1,1),(X[1],J,1,1),(X[2],J,1,1+y,0,0,jn,0)]; dots=[(q,1) for q in X]; tips=[X[0],X[1],Q[0],X[2],Q[1]]; tw=[1]*5
        if Q is not None:
            cm=Q.mean(0); mv=E(26.9,29.7,T); tgt=N[NEAR]; go=cm+(tgt-cm)*mv+np.array([0,.16,0])*np.sin(np.pi*mv); N=np.r_[N,[go]]; mes*=1-E(28.5,29.9,T); Q=Q+(go-cm)
            if p<=0: seg.append((Q[0],Q[1],mes+(1-mes)*np.exp(-(T-SNAP)/.22),-1-y,0,0,0,jn)); dots+=[(q,.75+.25*jn) for q in Q]; tips[2],tips[4]=Q
        else: N=np.r_[N,[[0,0,-99]]]; mes=0.
        inst=min(1.,.08/p) if p>0 else 1.; W=34.; Zm=np.abs(N[:12,2]).max()+1.; ls_=max(Zm,.1) if F>1.6 else .6*F+.1; zh=float(np.clip(1.15*ls_/F,.20,.60)) if F>1.6 else .60; zh=zh+(.60-zh)*(1-S_(1.6,2.6,F)); ls=2*np.sqrt(.60**2+.38**2+zh**2)
        if p>0: # 快门打开以后，此刻的场只占最近的一小份。交汇点、绷紧的程度、介子的浓淡都从打开前那一格接着走，换画法时雾才不会一跳
            dJ=J-X.mean(0); X=s.quarks(0,seen(T),N)[0]; J=X.mean(0)+dJ; tips=[X[0],X[1],J,X[2],J]; tw=[1,1,0,1,0]; seg=[(X[0],J,1,1),(X[1],J,1,1),(X[2],J,1,1+y)]; o=np.exp(-p/.06); dots=[(x,o) for x in X] if o>.004 else []      # 尖慢慢化进光迹里
            if mes>0: q=s.quarks(MES,seen(T),N)[0]; seg.append((q[0],q[1],mes+(1-mes)*np.exp(-(T-SNAP)/.22),-1-y)); tips[2],tips[4]=q; tw=[1]*5; dots+=[(x,.75*o) for x in q] if o>.004 else []
        A=np.zeros((NS,4),np.float32); B=A.copy(); G=A.copy()
        for i,(a,b,g,c,*j) in enumerate(seg): A[i]=[*a,g]; B[i]=[*b,c]; G[i]=j or 0
        v.A.from_numpy(A); v.B.from_numpy(B); v.C.from_numpy(G); q=np.zeros((8,4),np.float32); z=.55*max(arm(min(F,1.5)),.02)*inst
        for i,(x,a) in enumerate(zip(tips,tw)): q[i]=[*x,z*a if z*a>.004*min(F,1.) else 0.]
        v.Q.from_numpy(q)
        M0=.0060      # 三条臂在平常长度时的总质量：场的截面积分
        M=np.zeros((NM,4),np.float32); M[:,:3]=N; M[:12,3]=1.; M[12,3]=mes; v.M.from_numpy(M); vis=lambda c:abs(c[0])<F*.5+1. and abs(c[1])<F*.28+1.
        C,L=[],[]; wa=0.
        if p>0:
            new=1-E(28.6,30.1,T); ww=min(p,W)/p*new; wa=1-ww      # 最近几趟的份额早已不到十分之一，再慢慢收到零。到某一格才一刀切掉的话，雾上细碎的闪动会忽然停住
            if new>0:
                for i in range(NM):
                    if M[i,3]>0 and vis(N[i]): c,l=s.expose(i,p,N,F,M0*M[i,3]*new,W,T); C+=c; L+=l
        kap=(1.45+.50*S_(.25,.9,F))*on*20.**(1-1/(1+p/.45))*(1+S_(3.,9.,F))
        v.dep.fill(0.); v.sd.fill(0.)
        if C:
            c=np.concatenate(C).astype(np.float32); c[:,:3]/=F; c[:,3]/=F**3; v.drop(np.ascontiguousarray(c),zh,ls); v.soft()
        am=2.3*inst**.5+1.0*(1-inst**.5); ks=.85+.55*(1-inst**.5)+2.2*S_(1.8,5.5,F); v.fill(F,zh,ls,inst*(1-E(26.7,27.15,T)),wa*M0,am,T,kap,.11*T+.42*churn(T),slide(T)); v.march(zh,ls,ks,slide(T)); a=v.img.to_numpy(); c=cv2.resize(a[...,0],(s.W,s.H),interpolation=cv2.INTER_CUBIC).clip(0)
        if L:
            l=np.concatenate(L).astype(np.float32); l[:,3]*=kap/(F/s.W)**2; v.fx.fill(0.); v.trail(np.ascontiguousarray(l),zh,ls,ks); b=v.fx.to_numpy(); K=max(s.K,.33); e=sum(cv2.GaussianBlur(b[i],(0,0),q*K) for i,q in enumerate((1.2,3.4,9.6,27.))); c=c+(1-np.exp(-1.2*(1-np.exp(-p/.13))*e))*1.0
        if sh is None: b=.25/s.ctx.fps; sh=float(np.log(s.wd(T-b)/s.wd(T+b)))
        fx=s.net(T,f,X,J,sh)*(1-E(*GONE,T)) if T<GONE[1] else None
        tip=(1-S_(6.,17.,F))*tip
        if tip>0 and dots: # 尖：雾在那里收成一点，一两个像素大小，被侧光照亮
            y_,x_=np.mgrid[:s.H,:s.W]; g=int(7*max(s.K,1))+3
            for q,a in dots:
                X_=q[0]/F*s.W+s.W/2-.5; h=s.H/2-q[1]/F*s.W-.5; i=slice(max(int(h)-g,0),max(int(h)+g,0)); j=slice(max(int(X_)-g,0),max(int(X_)+g,0)); c[i,j]+=a*tip*point((x_[i,j]-X_)**2+(y_[i,j]-h)**2,T,s.K)
        c=c*np.clip(c,1e-6,None)**.38*1.45*(1+.30*S_(2.,7.,F))      # 压一压灰，暗处回到纯黑
        if k<1: # 画面宽超过 20 飞米以后，按 20 飞米拍好，再缩小放回正中，直到成为一粒软点
            g=max(k,1.6/s.W); B=lambda a:cv2.GaussianBlur(a,(0,0),max(.42/g,.3)) if g>.02 else lens.blur(a,.42/g); M2=np.float32([[1/g,0,(1-1/g)*(s.W-1)/2],[0,1/g,(1-1/g)*(s.H-1)/2]]); c=cv2.warpAffine(B(c),M2,(s.W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0.)
            a=S_(1200,4600,f); c=c*(1+3.2*S_(22,450,f))*(1-a)
            if a>0: import orbitals; c=c+a*orbitals.speck(s.W,s.H,s.K,w/1e-10,np.zeros((1,3)),np.ones(1))      # 小到两三个像素才换成光点，在那之前一直是核本来的样子；画法与下一段相同
        return silver(c.astype(np.float32)),0. if fx is None else silver((fx*np.clip(fx,1e-6,None)**.38*1.45).astype(np.float32))
make=Core
