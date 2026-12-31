"""开场：一根弦，和它走过的时间。弦理论没有实验证实；这里取它最本质的几件事，转译成同一种看得见的材料。
骨架是世界面：弦一边走一边扫出一张面。画的不是发光的线，而是这张面，一匹被侧光照亮的黑绸；此刻的弦是它锐利的前沿，绸上每一根丝是一个瞬间。
形状都是南部–后藤方程的精确解：X=½[a(σ-τ)+b(σ+τ)]，左行波加右行波。没有噪声纹理。
快门就是分辨率：弦有多大，取决于用多短的时间去看它。两次事件都是快门猛然收短、绸面被吸回裸弦，再放开。
相接与分裂：把两条弦的左行、右行函数首尾剪接，仍是精确解；折点以光速向两侧跑开，等于拨了一下弦。
拉远以后，长短不一的闭弦沿纤维铺成网，正中那条的走向与宇宙长城的脊线相同。这是构图上的呼应，不是理论结论。
网有边，边上疏疏落落。它一直缩，缩成正中的一个点：弦理论里的粒子就是远看的弦，所以这个点就是下一段的夸克；网外的雾也就是夸克四周的那团雾（nucleon.py），从弦网的边上一直连过来，每个尺度上都一样。
第一帧全黑，弦的前沿先亮起来，绸面再从它身后铺开。片尾落回来，画的是拉远时同一个画面宽、同一个时刻的弦，所以是原样倒着走，最后回到全黑。
做法：世界面上每个样点重量相同，沉积到画面上，就是按停留时间曝光；先沿光的方向沉积一遍求自阴影，再沿视线分层合成。没有随机采样，所以没有噪点。"""
import numpy as np, taichi as ti, cv2
from scipy.interpolate import CubicSpline; from scipy.spatial import Voronoi, cKDTree; from scipy.spatial.transform import Rotation as Ro
from types import SimpleNamespace
from shortkit import lens, lumen; from shortkit.stage import Shot, Ctx, Inner, detail; from shortkit.silver import silver; from shortkit.tix import v2, v3, sat, ss
LOOK={'foam_storm':{'ev':1.05,'contrast':1.2},'foam_desert':{'ev':1.05,'contrast':1.2},'landing':{'ev':1.05,'contrast':1.2}}      # 与“夸克”一段的成像参数不同，雾借过来时按 FOG 折算
FOG=2.**(.1-1.05)
FAR=900.     # 画面宽到多少 U 以后，弦网按这个宽度拍好，再缩小放回正中，直到成为一个点
NEAR0,NEAR1=70/1920,12/1920      # 弦网缩到按 FAR 拍时的几分之几，正中的夸克从里面显出来：那时网只剩十几个像素到三四个像素宽，本身就是一颗星
U=1e-35      # 本镜头的长度单位（米），约 0.6 个普朗克长度
NT=8192      # 每条弦的左行、右行函数各取多少个样
NK=40        # 最多几种弦
# 第一帧弦的走向（以画面宽为 1）：就是宇宙长城的脊线，A779、A1367、后发座、A2199、武仙座团这五个星系团依次连成的那道 S，磨去了小弯。放大 KS 倍，是弦网正中那一条：画面宽约 95U（8.5 秒）时，与画面宽 655 兆秒差距（4 分 44 秒）时宇宙网里的长城同样大小。宇宙网换了，只改这里
S=[(-.43,.022,.05),(-.33,-.056,.02),(-.2,-.12,0),(-.07,-.10,-.02),(.012,-.022,0),(.112,.062,.03),(.235,.078,.03),(.36,.048,0),(.445,.008,-.05)]
KS=30.
W1,W2=1.9e-35,2.24e-34      # 两次事件发生时的画面宽：两弦相接、一弦分成两条。时刻由变焦曲线算出，与配乐对拍
TM=.48       # 第一帧到相接，弦自己的钟走多少
sm=lambda a,b,x:float(lens.sm(a,b,x)); ss_=lens.sm
@ti.data_oriented
class Veil:
    """沉积式渲染：世界面上每个 (σ,τ) 样点重量相同，等于按停留时间曝光；先沿光方向沉积一遍求自阴影，再沿视线沉积，分深度层合成"""
    def __init__(s,W,H,D=40,LD=28):
        s.W,s.H,s.D,s.LD=W,H,D,LD; s.LW,s.LH=W//2,W//2; s.G=detail(W)      # 丝的疏密、弦的粗细按画面比例定：4K 与 1080p 是同一匹绸
        s.A=ti.Vector.field(3,ti.f32,(NK,NT)); s.B=ti.Vector.field(3,ti.f32,(NK,NT)); s.L=ti.field(ti.f32,NK)
        s.tau=ti.field(ti.f32,(D,H,W)); s.rad=ti.field(ti.f32,(D,H,W)); s.sh=ti.field(ti.f32,(LD,s.LH,s.LW))
        s.l=ti.Vector.field(3,ti.f32,3); s.pars(); s.setlight((-.80,.42,.42))
    PAR=dict(zh=.6,zs=.78,ls=1.6,ksh=1.,kd=.5,ks=2.2,ks2=.6,amb=.012,rim=.12,lm=.3,th=1.,mx=.75,my=.5)
    def pars(s):
        for n,v in s.PAR.items(): f=ti.field(ti.f32,()); f[None]=v; s.__dict__['_'+n]=f
    def set(s,**k):
        for n,v in k.items(): s.__dict__['_'+n][None]=v
    def setlight(s,l):
        l=np.array(l,float); l/=np.linalg.norm(l); u=np.cross([0,0,1.],l); u/=np.linalg.norm(u); w=np.cross(l,u)
        for i,q in enumerate((u,w,l)): s.l[i]=q.tolist()
    def load(s,tab): # 各种弦的左行、右行函数和周期
        A=np.zeros((NK,NT,3),np.float32); B=A.copy()
        for k,(a,b,L) in enumerate(tab): A[k]=a; B[k]=b; s.L[k]=L
        s.A.from_numpy(A); s.B.from_numpy(B)
    @ti.func
    def ev(s,f,k,u): # 值与导数（三次埃尔米特，导数取中心差分）
        L=s.L[k]; x=u/L; x=(x-ti.floor(x))*NT; i=ti.cast(ti.floor(x),ti.i32); w=x-i; i0=(i+NT-1)%NT; i1=i%NT; i2=(i+1)%NT; i3=(i+2)%NT
        p0,p1,p2,p3=f[k,i0],f[k,i1],f[k,i2],f[k,i3]; m1=(p2-p0)*.5; m2=(p3-p1)*.5; c=3*(p2-p1)-2*m1-m2; e=2*(p1-p2)+m1+m2
        return p1+w*(m1+w*(c+w*e)),(m1+w*(2*c+3*w*e))*(NT/L)
    @ti.func
    def pt(s,k,sg,ta):
        a,da=s.ev(s.A,k,sg-ta); b,db=s.ev(s.B,k,sg+ta); return .5*(a+b),.5*(da+db),.5*(db-da)
    def clear(s,which):
        if which==0: s.sh.fill(0.)
        else: s.tau.fill(0.); s.rad.fill(0.)
    @ti.func
    def putl(s,p,m): # 光空间
        q=v3(p.dot(s.l[0]),p.dot(s.l[1]),p.dot(s.l[2])); x=(q[0]/s._ls[None]+.5)*s.LW-.5; y=(q[1]/s._ls[None]+.5)*s.LH-.5; z=(.5-q[2]/s._ls[None])*s.LD-.5
        i=ti.cast(ti.floor(x),ti.i32); j=ti.cast(ti.floor(y),ti.i32); k=ti.cast(ti.floor(z),ti.i32); fx,fy,fz=x-i,y-j,z-k
        if 0<=i<s.LW-1 and 0<=j<s.LH-1 and 0<=k<s.LD-1:
            for a,b,c in ti.static(ti.ndrange(2,2,2)): s.sh[k+a,j+b,i+c]+=m*(fz if a else 1-fz)*(fy if b else 1-fy)*(fx if c else 1-fx)
    @ti.func
    def getl(s,p):
        q=v3(p.dot(s.l[0]),p.dot(s.l[1]),p.dot(s.l[2])); x=(q[0]/s._ls[None]+.5)*s.LW-.5; y=(q[1]/s._ls[None]+.5)*s.LH-.5; z=(.5-q[2]/s._ls[None])*s.LD-1.25
        i=ti.cast(ti.floor(x),ti.i32); j=ti.cast(ti.floor(y),ti.i32); k=ti.cast(ti.floor(z),ti.i32); fx,fy,fz=x-i,y-j,z-k; r=0.
        if 0<=i<s.LW-1 and 0<=j<s.LH-1 and k>=0:
            if k>s.LD-2: k=s.LD-2; fz=1.
            for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=s.sh[k+a,j+b,i+c]*(fz if a else 1-fz)*(fy if b else 1-fy)*(fx if c else 1-fx)
        return r
    @ti.kernel
    def accum(s): # 光空间沿深度累加
        for y,x in ti.ndrange(s.LH,s.LW):
            c=0.
            for k in range(s.LD): c+=s.sh[k,y,x]; s.sh[k,y,x]=c
    @ti.func
    def put(s,p,m,r):
        x=(p[0]+.5)*s.W-.5; y=s.H*.5-p[1]*s.W-.5; z=(.5-p[2]/(2*s._zh[None]))*(s.D-1)
        i=ti.cast(ti.floor(x),ti.i32); j=ti.cast(ti.floor(y),ti.i32); k=ti.cast(ti.floor(z),ti.i32); fx,fy,fz=x-i,y-j,z-k
        if -1<=i<s.W and -1<=j<s.H and 0<=k<s.D-1:
            for a,b,c in ti.static(ti.ndrange(2,2,2)):
                J=j+b; I=i+c
                if 0<=J<s.H and 0<=I<s.W: w=m*(fz if a else 1-fz)*(fy if b else 1-fy)*(fx if c else 1-fx); s.tau[k+a,J,I]+=w; s.rad[k+a,J,I]+=w*r
    @ti.func
    def shade(s,T,V,p): # 丝绸：沿丝方向的各向异性高光，加一点整面的漫反射和透射
        t=T/ti.max(T.norm(),1e-6); n=t.cross(V); n/=ti.max(n.norm(),1e-6); L=s.l[2]; e=v3(0.,0.,1.); h=(L+e).normalized()
        nl,nv=n.dot(L),n.dot(e); same=1. if nl*nv>0 else 0.; tl=ti.sqrt(ti.max(1-t.dot(L)**2,0.)); th=ti.sqrt(ti.max(1-t.dot(h)**2,0.)); nh=ti.abs(n.dot(h))
        dif=ti.abs(nl)*(.55*same+.45*(1-same))*tl; sp=ti.pow(th,120.)*(.10+.90*ti.pow(nh,6.))*(same*.8+.2); sp2=ti.pow(th,22.)*ti.pow(nh,2.)*(same*.7+.3)
        sh=ti.exp(-s.getl(p)*s._ksh[None]); h2=(v3(.78,-.30,.10).normalized()+e).normalized(); t2=ti.sqrt(ti.max(1-t.dot(h2)**2,0.)); r2=ti.pow(t2,40.)*(.25+.75*ti.pow(ti.abs(n.dot(h2)),3.))   # 右后方很弱的轮廓灯，只勾边
        return s._kd[None]*dif*sh+(s._ks[None]*sp+s._ks2[None]*sp2)*sh+s._rim[None]*r2*(.35+.65*sh)+s._amb[None]*(.3+.7*ti.abs(nv))
    @ti.func
    def silk(s,ta,sp): # 丝＝一个个瞬间。间距分四级，只有在画面上隔得开的那一级看得见，所以拉远时疏密不变
        g=0.
        for o in ti.static(range(5)):
            d=.0075*4.**o; e=sp*d; w=ss(2.2,6.,e)*(1-ss(16.,40.,e)); x=ta/d; q=ti.math.fract(x+.22*ti.sin(x*1.7)+.1*ti.sin(x*.43))-.5; g+=w*(ti.exp(-(q/.17)**2)/.30-1)
        return g
    @ti.func
    def drop(s,mode,k,sg,ta,now,E,on,kap,core,cw,w,px,ds,dt,C,D,R,sc,fade,lit):
        X,T,V=s.pt(k,sg,ta); X+=D*ta; V+=D; p=(R@X*sc+C)/w; age=now-ta
        if ti.abs(p[0])<s._mx[None] and ti.abs(p[1])<s._my[None] and age>0:
            z=ti.abs(p[2])/s._zh[None]; tr=s._th[None]*ti.exp(-age/E)*(1-ss(3.,4.,age/E))*kap*ti.max(1+s._lm[None]*s.silk(ta,V.norm()*sc/w*s.W/s.G),0.); W=(tr+core*ti.exp(-(age/cw)**2)/cw)*ss(0.,on,age)*(1-ss(s._zs[None],.98,z))*fade
            if W>0:
                m=ds*dt*sc*sc/(px*px)*W
                if mode==0: s.putl(p,m)
                else: s.put(p,m,s.shade(R@T,R@V,p)*lit)
    @ti.kernel
    def sheet(s,mode:ti.i32,k:ti.i32,s0:ti.f32,s1:ti.f32,t0:ti.f32,t1:ti.f32,ns:ti.i32,nt:ti.i32,now:ti.f32,E:ti.f32,on:ti.f32,kap:ti.f32,core:ti.f32,cw:ti.f32,w:ti.f32,C:v3,D:v3):
        """一张世界面：σ∈[s0,s1]，τ∈[t0,t1]；E 是曝光的拖尾，core 是此刻那根弦本身，w 是画面宽，D 是整体漂移的速度"""
        px=w/s.W if mode==1 else w*s._ls[None]/s.LW; ds=(s1-s0)/ns; dt=(t1-t0)/nt; I=ti.Matrix.identity(ti.f32,3)
        for i,j in ti.ndrange(ns,nt): s.drop(mode,k,s0+(i+.5)*ds,t0+(j+.5)*dt,now,E,on,kap,core,cw,w,px,ds,dt,C,D,I,1.,1.,1.)
    @ti.kernel
    def crowd(s,mode:ti.i32,n:ti.i32,ns:ti.i32,nt:ti.i32,q:ti.types.ndarray(dtype=ti.math.vec4,ndim=2),w:ti.f32):
        """一群闭弦。q[i]=(中心, 大小)、(四元数)、(种类, 此刻, 浓淡, 错开的量)、(拖尾, 绸的厚薄, 弦的亮度, 受光)"""
        px=w/s.W if mode==1 else w*s._ls[None]/s.LW
        for c,i in ti.ndrange(n,ns):      # 每条弦上的每一点各是一个线程。只按弦分线程的话，显卡上同时只有几百个线程在跑，绝大多数核闲着
            A,Q,K,G=q[c,0],q[c,1],q[c,2],q[c,3]; k=ti.cast(K[0],ti.i32); now=K[1]; ds=s.L[k]/ns; dt=4*G[0]/nt; x,y,z,o=Q[0],Q[1],Q[2],Q[3]; f=ti.math.fract(K[1]*7.31+K[3])
            R=ti.Matrix([[1-2*(y*y+z*z),2*(x*y-z*o),2*(x*z+y*o)],[2*(x*y+z*o),1-2*(x*x+z*z),2*(y*z-x*o)],[2*(x*z-y*o),2*(y*z+x*o),1-2*(x*x+y*y)]])
            for j in range(nt): s.drop(mode,k,(i+f)*ds,now-(j+ti.math.fract(f+i*.618))*dt,now,G[0],px*s.G/A[3],G[1],G[2],ti.max(.004,1.1*px*s.G)/A[3],w,px,ds,dt,A.xyz,v3(0.,0.,0.),R,A[3],K[2],G[3])
    @ti.kernel
    def comp(s,out:ti.types.ndarray(),tau:ti.types.ndarray(),rad:ti.types.ndarray()):
        for y,x in ti.ndrange(s.H,s.W):
            T=1.; C=0.
            for k in range(s.D):
                t=tau[k,y,x]
                if t>1e-6: a=1-ti.exp(-t); C+=T*a*rad[k,y,x]/t; T*=1-a
            out[y,x]=C
    def image(s,zf=0.,coc=0.): # 合成；离焦按深度层模糊
        t=s.tau.to_numpy(); r=s.rad.to_numpy()
        if coc>0:
            for k in range(s.D):
                z=(.5-k/(s.D-1))*2*s._zh[None]; b=abs(z-zf)*coc*s.W
                if b>.35: t[k]=cv2.GaussianBlur(t[k],(0,0),b); r[k]=cv2.GaussianBlur(r[k],(0,0),b)
        o=np.zeros((s.H,s.W),np.float32); s.comp(o,t,r); return o
# ---------- 弦的形状与运动 ----------
def dalembert(P,Vf,n=NT):
    """由某一时刻的形状和速度求精确解，返回 (a, b, 周期)：a'=X'-V，b'=X'+V。P 是闭合控制点；Vf(弧长分数, 切线) 给出横向速度，小于光速。参数按能量均匀"""
    P=np.asarray(P,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.r_[P,P[:1]],axis=0),axis=1)**.5)]; f=CubicSpline(d,np.r_[P,P[:1]],bc_type='periodic'); g=np.linspace(0,d[-1],n*4+1); X=f(g); dX=f(g,1); sp=np.linalg.norm(dX,axis=1); T=dX/sp[:,None]; l=np.r_[0,np.cumsum((sp[1:]+sp[:-1])/2)*(g[1]-g[0])]
    V=Vf(l/l[-1],T); V-=(V*T).sum(1,keepdims=True)*T; v=np.linalg.norm(V,axis=1); V*=np.minimum(1,.95/np.maximum(v,1e-9))[:,None]; ga=1/np.sqrt(1-(V**2).sum(1)); e=np.r_[0,np.cumsum((ga[1:]+ga[:-1])/2*np.diff(l))]; L=e[-1]; u=np.arange(n)/n*L
    X,V=[np.stack([np.interp(u,e,q[:,i]) for i in range(3)],1) for q in (X,V)]; V-=V.mean(0); Q=np.cumsum(V,0)*(L/n); Q-=Q[0]; return X-Q,X+Q,L
def at(f,L,u,n=NT): # 周期表在 u 处的值
    x=(np.asarray(u)/L%1)*n; i=x.astype(int)%n; w=(x%1)[...,None]; return f[i]*(1-w)+f[(i+1)%n]*w
def join(A1,B1,L1,s1,A2,B2,L2,s2,tm,soft=.10,n=NT):
    """两条闭弦在 τm 相遇、换股，合成一条；倒过来用就是一条分成两条。只把折点揉圆，别处一丝不动"""
    L=L1+L2; x=np.arange(n)/n*L; P=.5*(at(A1,L1,s1-tm)+at(B1,L1,s1+tm)); D=np.minimum(np.minimum(x,L-x),np.abs(x-L1)); D=np.clip((.55-D)/.35,0,1); D=(D*D*(3-2*D))[:,None]; k=np.fft.fftfreq(n,L/n)*2*np.pi; o=[]
    for F1,F2,g in ((A1,A2,-1),(B1,B2,1)):
        q=np.where((x<L1)[:,None],at(F1,L1,s1+g*tm+x)-at(F1,L1,s1+g*tm),at(F2,L2,s2+g*tm+x-L1)-at(F2,L2,s2+g*tm)); r=np.fft.ifft(np.fft.fft(q,axis=0)*np.exp(-.5*(k*soft)**2)[:,None],axis=0).real; o.append(q*(1-D)+r*D+P)
    return o[0],o[1],L
def normals(T,z=(0,0,1.)): n=np.cross(T,z); n/=np.linalg.norm(n,axis=1)[:,None]+1e-6; return n,np.cross(T,n)
def ring(n,seed,am=.36,ve=.5,ratio=.68):
    """短闭弦：基频撑开成环，叠第 n 次泛音的位移与速度。振动方式不同，就是不同的粒子"""
    r=np.random.default_rng(seed); u=np.arange(160)/160*2*np.pi; p=r.uniform(0,6.28,6); X=np.stack([np.cos(u),ratio*np.sin(u),am*np.sin(n*u+p[0])],1); X[:,:2]*=(1+.45*am*np.cos(n*u+p[1]))[:,None]; X+=.12*np.stack([np.cos(2*u+p[4]),np.sin(2*u+p[5]),np.cos(u+p[2])],1); z=np.array([0,0,1.])
    return dalembert(X,lambda f,T:ve*np.cos(n*2*np.pi*f+p[2])[:,None]*z+.75*ve*np.sin(n*2*np.pi*f+p[3])[:,None]*np.cross(T,z))
def strand(path,seed,h=.55,ve=.6,m=26):
    """长闭弦：沿一条路径去、再贴着它回来，两股时分时合。近看就是第一帧那样的一匹绸"""
    r=np.random.default_rng(seed); path=np.asarray(path,float); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]; f=CubicSpline(l,path); g=np.linspace(0,l[-1],m); C=f(g); T=f(g,1); T/=np.linalg.norm(T,axis=1)[:,None]; N,B=normals(T); p=r.uniform(0,6.28,6); e=np.sin(np.pi*np.linspace(.04,.96,m))**.45
    w=lambda a,b,c:(a+.6*np.sin(g*c+b)+.35*np.sin(g*c*1.7+b*2)); o1=h*e*w(.75,p[0],.55); o2=h*e*w(.75,p[1],.62); z1=.8*h*np.sin(g*.5+p[2]); z2=.8*h*np.sin(g*.58+p[3])
    X=np.r_[C+N*o1[:,None]+B*z1[:,None],(C-N*o2[:,None]+B*z2[:,None])[::-1]]; k=max(round(l[-1]/3.6),1)
    def V(f,T): n,b=normals(T); a=2*np.pi*f; g=ve*(.22+.78*np.abs(np.sin(a))**.7)[:,None]; return g*((np.cos(k*a+p[4])+.4*np.cos((k+1)*a+p[5]))[:,None]*n+.8*np.sin((k+1)*a+p[5])[:,None]*b)      # 两头掉头的地方动得慢，不甩开
    return dalembert(X,V)
def spin(r,T): # 把 x 轴转到 T，再绕它随意滚一个角度
    q=np.stack([0*T[:,0],-T[:,2],T[:,1],1+T[:,0]],1); q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-9; return (Ro.from_quat(q)*Ro.from_euler('x',r.uniform(0,2*np.pi,(len(T),1)))).as_quat()
# ---------- 镜头 ----------
class Strings(Shot):
    """只是 (t, w) 的函数，不带任何上一帧的状态。片尾倒着落回来（t 是负数）时，按画面宽找到拉远时的那一刻"""
    RINGS=((2,20),(3,21),(2,22),(3,24),(2,26),(3,30),(2,30),(3,31))      # 短闭弦的种类：(泛音次数, 种子)
    EXPO=(1.0,1.2,1.37,1.49,1.61,1.73,1.86,2.0,2.08,2.16,2.26,2.38,2.6,2.8,2.954),(0.997,0.854,0.787,0.941,1.258,1.34,1.182,0.823,0.76,0.72,0.66,0.61,0.58,0.62,0.68)      # 光圈：(画面宽的对数, 曝光)。群弦多少随拉远变化，用它把亮度调平，7 秒以后一路缓缓暗下去；整张网收进画面以后再略开一点
    P2=np.array([3.3,4.7,.8])      # 分裂的那一条放在哪里
    SPLIT=.85      # 分开以后，两条各自退开的速度
    def setup(s):
        lumen.init(); s.v=Veil(s.W,s.H); f=s.ctx.film; s.t0=s.shot['t0']; s.T1,s.T2=f.when(W1),f.when(W2); s.clock(); s.tab=[]; s.first(); s.second(); s.nr=len(s.tab); s.tab+=[ring(*q) for q in s.RINGS]; s.crowd=s.web(); s.v.load(s.tab)
    def clock(s): # 弦自己的钟 τ（长度单位 U，光速为 1）：收紧时从容，相接的一刻猛然弹开，此后渐渐放缓
        def rate(t): u,k=t-s.T1,t-s.T2; return .155+.33*sm(2.6,5.,t)+.25*sm(5.,7.,t)-.45*sm(8.,9.6,t)+2.1*(u>0)*np.exp(-u/.26)*sm(0,.05,u)+1.7*(k>0)*np.exp(-k/.28)*sm(0,.05,k)
        g=np.arange(-6*600,17*600)/600.; r=np.array([rate(t) for t in g]); r*=np.where(g<s.T1,TM/(r[(g>=0)&(g<s.T1)].sum()/600),1); c=np.r_[0,np.cumsum(r)[:-1]]/600; s.g,s.c=g,c-np.interp(0,g,c); s.TS=s.tau(s.T2)
    def tau(s,t): return float(np.interp(t,s.g,s.c))
    def first(s):
        """第一帧的那条弦、从下方升上来与它相接的一条、合成以后的一条"""
        P=[(-1.0,.35,.3)]+S+[(.85,-.12,-.25),(1.3,.1,-.6),(1.25,.65,-.9),(.6,1.05,-.8),(-.2,1.15,-.3),(-.9,.9,.2)]
        def V1(f,T): n=normals(T)[0]; b=np.cross(T,n); a=2*np.pi*f; return -.55*np.cos(2*a+.4)[:,None]*n+.45*np.sin(3*a+.3)[:,None]*b
        a1,b1,L1=dalembert(P,V1); u=np.arange(4000)/4000*L1; X=.5*(at(a1,L1,u-TM)+at(b1,L1,u+TM)); i=np.argmin(np.hypot(X[:,0],(X[:,1]+.1)*.6)+9*(np.abs(X[:,2])>.4))      # 相接的一点，在画面正中
        Q=X[i]+np.array([(0,0,0),(-.30,-.13,.10),(-.74,-.66,.35),(-.92,-1.2,.45),(-.55,-1.5,.2),(.2,-1.65,-.3),(.95,-1.35,-.55),(1.1,-.95,-.4),(.75,-.55,-.2),(.32,-.13,-.08)])
        def V2(f,T): a=2*np.pi*f; return .72*np.exp(-(np.minimum(f,1-f)/.10)**2)[:,None]*np.array([.05,1.,.25])+.8*(.5*np.sin(2*a)+.2*np.cos(3*a))[:,None]*normals(T)[0]+.4*np.sin(2*a+1.)[:,None]*np.array([0,0,1.])
        a,b,L2=dalembert(Q,V2); u=np.arange(NT)/NT*L2; a2,b2=at(a,L2,u+TM),at(b,L2,u-TM); s.tab+=[(a1,b1,L1),(a2,b2,L2),join(a1,b1,L1,u[0]+i/4000*L1,a2,b2,L2,0.,TM)]
    def second(s):
        """一条收成 8 字的闭弦，交叉处换股，分成两条"""
        u=np.arange(200)/200*2*np.pi; q=Ro.from_euler('zyx',[17,20,-16],degrees=True).as_matrix(); s.out=q[:,0]*s.SPLIT; l=[]
        for g in (1,-1):
            X=np.stack([g*1.45*(1-np.cos(u))*(1+.10*np.sin(u+.6*g)),(.98-.12*g)*np.sin(u)*(1+.34*np.cos(u+np.pi)),.42*g*np.sin(u)+.30*np.sin(2*u+.5*g)],1)@q.T
            def V(f,T,g=g): a=2*np.pi*f; n,b=normals(T); return .50*np.sin(2*a+.5*g)[:,None]*n+(.55*g*np.cos(a)+.30*np.cos(3*a))[:,None]*b
            l.append(dalembert(X,V))
        (a3,b3,L3),(a4,b4,L4)=l; s.tab+=[l[0],l[1],join(a3,b3,L3,0.,a4,b4,L4,0.,0.)]
    def web(s,seed=5):
        """弦网。空间里抖动的种子，相邻空洞之间的棱就是纤维：每条纤维由一两条长闭弦搭起来，短闭弦疏疏落落散在近旁，大小相差近十倍。正中是 S，两端各接上附近的几条纤维"""
        r=np.random.default_rng(seed); g=25.; B=np.array([290,175,75.]); n=np.ceil(B/g).astype(int)+1; I=np.stack(np.meshgrid(*[np.arange(-k,k+1) for k in n],indexing='ij'),-1).reshape(-1,3); V=Voronoi((I+.5*(I[:,2:]%2)*[1,1,0]+r.uniform(-.46,.46,I.shape))*g); E={(min(i,j),max(i,j)) for f in V.ridge_vertices if -1 not in f for i,j in zip(f,f[1:]+f[:1])}; E=np.array(sorted(E))
        warp=lambda X:X+3.4*np.stack([np.sin(X[:,1]/9.+1.)+.5*np.sin(X[:,2]/5.),np.sin(X[:,0]/10.+2.)+.5*np.sin(X[:,2]/6.+1.),.8*np.sin(X[:,0]/8.)],1)
        N=V.vertices; p,q=warp(N[E[:,0]]),warp(N[E[:,1]]); m=(np.abs((p+q)/2)<B).all(1); p,q=p[m],q[m]; c=CubicSpline(np.arange(len(S)),np.array(S)*KS+[0,0,-2.4])(np.linspace(0,len(S)-1,2000)); near=lambda X:np.min(np.stack([np.linalg.norm((X-c[j])*[1,1,.10],axis=1) for j in range(0,2000,80)]),0)
        m=np.min([near(p+(q-p)*k) for k in (.1,.3,.5,.7,.9)],0)>6.5; p,q=p[m],q[m]; v=np.r_[p,q]      # S 近旁稍稍留空
        for e in (c[0],c[-1]): d=np.linalg.norm((v-e)*[1,1,.7],axis=1); j=np.argsort(d); j=j[np.unique(np.round(v[j],3),axis=0,return_index=True)[1]]; j=j[np.argsort(d[j])][:3]; p=np.r_[p,np.repeat(e[None],3,0)]; q=np.r_[q,v[j]]
        l=np.linalg.norm(q-p,axis=1); T=(q-p)/l[:,None]; w=.12+.88*r.random(len(l))**1.6; w[-6:]=(.9,.6,.4)*2; O=[]; own=[]
        def put(X,T,sc,k,E_,kap,core,lit,al,fib=(-1,0.)): # 一批闭弦：位置、走向、大小、种类、拖尾、厚薄、弦的亮度、受光、与纤维对齐的程度、(属于哪条纤维, 在纤维上的位置)
            n=len(X); a=Ro.random(n,random_state=r).as_quat(); e=spin(r,T); e*=np.sign((e*a).sum(1,keepdims=True)); a=a*(1-al)+e*al; a/=np.linalg.norm(a,axis=1,keepdims=True); k=np.broadcast_to(k,n); d=np.zeros((n,4,4),np.float32); d[:,0,:3]=X; d[:,0,3]=sc; d[:,1]=a; d[:,2,0]=k; d[:,2,1]=r.random(n)*np.array([z[2] for z in s.tab])[k]*.5; d[:,2,3]=r.random(n); d[:,3]=np.stack([np.broadcast_to(z,n) for z in (E_,kap,core,lit)],1); O.append(d); own.append(np.stack([np.broadcast_to(z,n).astype(float) for z in fib],1))
        def rings(X,T,sc,lit,fib=(-1,0.)): big=np.clip((sc-.3)/.5,0,1); put(X,T,sc,s.nr+r.integers(0,len(s.RINGS),len(X)),.16+.26*big,.30+.12*big,.0075/sc**.5,lit,.45,fib)
        # S：长绸首尾交错，有的从主角身后穿过；短闭弦有聚有散
        P=lambda a,b,o:c[np.linspace(a*1999,b*1999,11).astype(int)]+np.asarray(o); n0=len(s.tab); s.sk=range(n0,n0+7); LS=(((0,.33,(-.3,.4,-1.2)),.50,1.),((.10,.62,(.1,.3,-2.6)),.36,.42),((.02,.34,(.3,-.8,1.4)),.62,1.),((.53,.90,(.2,-.2,-2.4)),.46,.7),((.56,.99,(.3,.1,.9)),.60,1.),((.62,1.,(-.4,.8,-1.6)),.48,.9),((.20,.80,(-.2,-.8,-5.)),.5,.34)); s.tab+=[strand(P(*a),70+i,h) for i,(a,h,_) in enumerate(LS)]
        for i,(_,_,g) in enumerate(LS): d=np.zeros((1,4,4),np.float32); d[0,0,3]=1; d[0,1,3]=1; d[0,2,0]=n0+i; d[0,2,1]=3.*i; d[0,2,3]=.3; d[0,3]=(.44,.46,.0085,1.75*g); O.append(d); own.append(np.array([[-2.-i,0.]]))
        n=70; u=r.random(n*4); u=u[r.random(n*4)<.10+.90*np.clip(np.sin(u*17.+.8)*np.sin(u*7.3+2.)+.25,0,1)**1.3][:n]; j=(u*1998).astype(int); t=c[j+1]-c[j]; t/=np.linalg.norm(t,axis=1)[:,None]; sc=.20+.80*r.random(len(u))**2.6; rings(c[j]+r.normal(size=(len(u),3))*(.6+1.6*r.random((len(u),1))**2)*[.8,.8,1.5],t,sc,.72)
        s.edge=np.stack([.5*(s.tab[k][0]+s.tab[k][1])[::32] for k in s.sk])      # 用来判断哪几匹长绸在画面里
        # 其余的纤维
        n1=len(s.tab); s.tab+=[strand(np.stack([x:=np.linspace(-8,8,9),1.1*np.sin(x*.32+i*1.3),.8*np.sin(x*.27+i*2.1)],1),90+i,.62) for i in range(7)]
        for k,off in ((w>.10,0.),(w>.45,.9),(w>.75,1.5)): m=np.nonzero(k)[0]; put((p[m]+q[m])/2+r.normal(size=(len(m),3))*off,T[m],np.clip(l[m]/15.,.35,1.7),n1+r.integers(0,7,len(m)),.40,.40,.0085,.26+.58*w[m],1.,(m,.5))
        k=r.poisson(l*w*1.5); i=np.repeat(np.arange(len(l)),k); u=r.random(len(i)); u+=.10*np.sin(2*np.pi*u); rings(p[i]+(q-p)[i]*u[:,None]+r.normal(size=(len(i),3))*(.3+1.1*w[i]*r.random(len(i)))[:,None],T[i],.14+.72*r.random(len(i))**3.5,.26+.58*w[i],(i,u))
        n=4200; rings(r.uniform(-1,1,(n,3))*B,np.tile([1.,0,0],(n,1)),.12+.4*r.random(n)**3,.3)      # 空洞里零星几条
        d=np.concatenate(O); own=np.concatenate(own); L=np.array([z[2] for z in s.tab])[d[:,2,0].astype(int)]; x=d[:,0,:3]; keep=(np.linalg.norm((x-[.25,-.45,0])*[.87,.74,.8],axis=1)>2.4)&(np.linalg.norm((x-s.P2)*[.62,1,.8],axis=1)>2.2)|(L>20)      # 给两位主角让开
        e=np.min([np.linalg.norm((x-c[j])*[1,1,.6],axis=1) for j in range(0,2000,50)],0); keep&=(L>20)|(e>3.6)|(d[:,2,1]/L<.3)&(np.linalg.norm(x-c[100],axis=1)>4.5)&(d[:,0,3]>.36); keep&=np.linalg.norm(x-[-13.46,7.12,4.58],axis=1)>.3
        a=np.arctan2(x[:,1],x[:,0]); e=np.sqrt((x[:,0]/1.18)**2+x[:,1]**2+(x[:,2]*1.3)**2); g=e*(1+.09*np.sin(3*a+1.)+.08*np.sin(5*a+2.6)+.06*np.sin(9*a+.4)+.05*np.sin(16*a+3.)); keep&=r.random(len(x))<np.exp(-(np.maximum(g-70,0)/52.)**1.7)      # 网的边：越往外越疏，参差不齐，不是一块四方的布
        def whirl(X): e=np.sqrt((X[:,0]/1.18)**2+X[:,1]**2+(X[:,2]*1.3)**2); o=-.35*np.log(np.maximum(e,110.)/110.); a,b=np.cos(o),np.sin(o); return np.stack([X[:,0]*a-X[:,1]*b,X[:,0]*b+X[:,1]*a,X[:,2]],1),o      # 边上的弦跟着网外的雾微微旋开
        d[:,0,:3],o=whirl(d[:,0,:3].astype(float)); d[:,1]=(Ro.from_euler('z',o[:,None])*Ro.from_quat(d[:,1])).as_quat(); s.plan(whirl(p)[0],whirl(q)[0],d[keep],own[keep])
        return d[keep]      # S 近旁的短弦抽疏，只留几条看得清绸面的；太小、太圆的像水珠，左上那条纤维旁的一颗也去掉
    def plan(s,p,q,d,own):
        """网怎么变：每条纤维一头系在结点上，另一头隔一阵松开、收回来，再伸向附近另一个结点接上。先把每一次接到哪里都定好，画的时候只看时刻，前后任意一格都接得上"""
        r=np.random.default_rng(77); n=len(p); g=r.random(n)<.5; A=np.where(g[:,None],p,q); B=np.where(g[:,None],q,p); V=np.unique(np.round(np.r_[p,q],3),axis=0); D,I=cKDTree(V).query(A,24); l=np.linalg.norm(B-A,axis=1)[:,None]; ok=(D>.45*l.clip(12,40))&(D<1.7*l.clip(14,34)); to=[B]
        for _ in range(11): to.append(V[I[np.arange(n),np.where(ok,r.random(D.shape),9.).argmin(1)]])
        f=own[:,0].astype(int); u=np.where(g[f],own[:,1],1-own[:,1]); s.fib=dict(A=A,to=np.stack(to,1),ph=.64*r.random(n),ve=r.uniform(.65,1.35,n),i=f,u=u,off=d[:,0,:3]-(A[f]+(B-A)[f]*u[:,None]),x=d[:,0,:3].astype(float))
        a=r.uniform(0,6.28,(4,1))+np.arange(11)*2.4; s.wave=dict(k=np.stack([np.cos(a),np.sin(a)],-1)*np.linspace(.55,1.75,11)[:,None],ph=r.uniform(0,6.28,(4,11)),ve=r.uniform(.5,1.2,(4,11))*r.choice([-1,1],(4,11))); j=np.where(r.random(7)<.5,0,s.edge.shape[1]//2); s.whip=dict(N=s.edge[np.arange(7),j],M=s.edge.mean(1),ph=r.uniform(0,.5,7),ve=r.uniform(.8,1.2,7),an=np.c_[np.zeros(7),r.uniform(.7,2.2,(7,11))*r.choice([-1,1],(7,11))].cumsum(1))
        g=np.arange(8*600,12*600)/600.; s.beat=np.stack([g,np.cumsum(.95*ss_(8.5,9.4,g).astype(float)+.45*ss_(9.5,10.3,g))/600,np.cumsum(.45*ss_(8.5,9.5,g).astype(float)+.9*ss_(9.6,10.35,g))/600])
    def stir(s,T,w):
        """此刻的群弦。涨落在每个尺度上都有：看得清一条条弦时，是纤维断开、收回、接到别处；拉远以后，是成片的弦聚成更大的缕和洞，散开再聚。所以缩到多小，它都还在变"""
        d=s.crowd.copy(); d[:,2,2]=1.; d[:,2,1]+=s.tau(T)*.9/d[:,0,3]; th,ph=[float(np.interp(T,s.beat[0],y)) for y in s.beat[1:]]; th=max(th,0.); F=s.fib; m=np.nonzero(F['i']>=0)[0]; i=F['i'][m]; c=F['ph']+th*F['ve']; n=np.minimum(c.astype(int),11); c=c-n; ex=np.where(n>0,ss_(0.,.32,c),1.)*(1-ss_(.66,1.,c))      # 伸出去多少
        A=F['A']; B=F['to'][np.arange(len(A)),n]; l0=np.linalg.norm(F['to'][:,0]-A,axis=1); l=np.linalg.norm(B-A,axis=1); a=(F['to'][:,0]-A)/l0[:,None]; b=(B-A)/l[:,None]; h=np.c_[np.cross(a,b),1+(a*b).sum(1)]; h[(n==0)|(h[:,3]<1e-3)]=(0,0,0,1); h/=np.linalg.norm(h,axis=1,keepdims=True); e=ex[i]; f=ss_(0.,.30,e)
        d[m,0,:3]=A[i]+(B-A)[i]*(F['u'][m]*e)[:,None]+F['off'][m]*np.clip(e*1.6,0,1)[:,None]; tu=n[i]>0; d[m[tu],1]=(Ro.from_quat(h[i[tu]])*Ro.from_quat(d[m[tu],1])).as_quat(); g=np.isin(d[m,2,0],s.long); d[m,0,3]*=np.where(g,np.clip(e*(l/l0)[i],.05,1.6),.4+.6*f); d[m,2,2]=f
        X=d[:,0,:3].astype(float); Y=X.copy(); W=s.wave; o=np.zeros_like(X); P=s.whip; c=P['ph']+max(th-.45,0.)*P['ve']; n=np.minimum(c.astype(int),11); c=c-n; e=np.where(n>0,ss_(0.,.32,c),1.)*(1-ss_(.66,1.,c)); R=Ro.from_euler('z',P['an'][np.arange(7),n][:,None])      # 正中那道 S 的七匹长绸也一样：松开一头，收回来，再朝别处伸出去
        for j,k in enumerate(s.sk): i=np.nonzero(d[:,2,0]==k)[0][0]; N=P['N'][j]; z=max(float(e[j]),.02); X[i]=N-z*R[j].apply(N); Y[i]=N+z*R[j].apply(P['M'][j]-N); d[i,0,3]=z; d[i,1]=R[j].as_quat(); d[i,2,2]=ss_(0.,.3,e[j])
        lit=np.ones(len(X))
        for j,(la,w0,w1) in enumerate(((64.,220.,800.),(115.,800.,2300.),(215.,2400.,6500.),(420.,7000.,18000.))): # 四档大小的缕：弦聚到一张不断变形的面的零线上。零线相遇就换股、断开、再接上，与两条弦相接是同一回事
            am=float(ss_(np.log(w0),np.log(w1),np.log(w)))
            if am>0:
                q=W['k'][j]*2*np.pi/la; ph_=W['ph'][j]+2*np.pi*ph*W['ve'][j]
                for _ in range(2): y=Y[:,:2]@q.T+ph_; v=np.cos(y).sum(1); g=-np.sin(y)@q; m=-v[:,None]*g/((g*g).sum(1)+.6*(2*np.pi/la)**2)[:,None]; m*=np.minimum(1.,.30*la/(np.linalg.norm(m,axis=1)+1e-9))[:,None]*am*.50; Y[:,:2]+=m; o[:,:2]+=m
                v=np.cos(Y[:,:2]@q.T+ph_).sum(1)/2.35; lit*=1-am*.62*(1-np.exp(-(v/.6)**2))
        X+=o; d[:,3,3]*=lit; a=d[:,3,3]*d[:,0,3]**2; X-=(X*a[:,None]).sum(0)/a.sum()*[1,1,0]*ss_(600.,2500.,w); d[:,0,:3]=X
        return d
    def cells(s,t,w): # 画面里的群弦，浓淡随深度渐隐
        h=s.v._zh[None]; al=s.wide>95; d=s.stir(t,s.wide) if al else s.crowd; R=np.where(np.isin(d[:,2,0],s.long),9.*d[:,0,3],1.3*d[:,0,3]); k=.08*sm(95.,130.,s.wide)+1e-6; ex,ey=[(np.abs(d[:,0,i])-R)/w for i in (0,1)]; e=(1-lens.sm(.52,.52+k,ex))*(1-lens.sm(.30,.30+k,ey)); m=(e>0)&(np.abs(d[:,0,2])<h*w); j=np.nonzero(np.isin(d[:,2,0],s.sk))[0]; q=s.edge[d[j,2,0].astype(int)-s.sk[0]]; m[j]=(np.maximum(np.abs(q[...,0])/(.52*w+1.),np.abs(q[...,1])/(.30*w+1.))<1).any(1)|(s.wide>150); e[j]=1; e=e[m]; d=d[m].copy(); z=d[:,0,2]/(h*w); f=1-np.clip((np.abs(z)-.25)/.7,0,1)**1.5; f=f*f*(3-2*f); g=f*e; d[:,2,1]+=0. if al else s.tau(t)*.9/d[:,0,3]; d[:,2,2]=g*d[:,2,2] if al else g; d[:,3,3]*=f*np.where(z<0,np.exp(1.1*z),1.); d[:,3,3]*=np.where(np.isin(d[:,2,0],s.sk),1+.9*sm(1.45,1.9,np.log10(w)),1.); return d[g>.004]      # 拉远以后，正中的 S 仍要认得出来。画外的弦也投影：渐渐进来，影子才不会一帧之内落下
    @staticmethod
    def shutter(u,a,b): # 快门：慢慢收短，猛然放开，带一点回弹
        return float(1-sm(-a,-.02,u)**1.5) if u<0 else float(1-np.exp(-(u/b)**2)+.18*np.exp(-((u-2.2*b)/(.9*b))**2))
    def fog(s,T,w): # 网外的雾：夸克四周的那一团，与下一段是同一个函数。钉在世界里，从网的边上往外才有；中间空出的那一块跟着世界一路缩小，缩到不足一个像素就自己没了
        import nucleon
        if s.core is None: f=s.ctx.film; f=getattr(f,'f',f); g=Inner(f,'gluon'); s.gl=g; s.core=nucleon.Core(Ctx(g,s.W,s.H,s.ctx.fps),g.key['gluon'])
        X,Y=lens.grid(s.W,s.H,w); m=FOG*lens.sm(np.log(95.),np.log(420.),np.log(np.hypot(X/1.3,Y)+1.))[...,None]
        return s.core.frame(s.gl.c(T)-s.core.shot['t0'],w*U,tip=False)*m
    core=None; wide=0.
    def frame(s,t,w):
        t+=s.t0; w/=U; back=2.6 if t<0 else 1.; t=s.ctx.film.when(w*U) if t<0 else t; f=s.ctx.film; T=t      # 片尾：回到拉远时画面同样宽的那一刻
        q=s.fog(T,w) if w>180 else None; s.wide=w
        if w<=FAR: o=s.net(t,w,back)
        else: # 整张网都在画面里了：按 FAR 拍好，缩小放回正中。缩到四十来个像素宽起，光往正中聚拢，越聚越小、越亮，网缩没的时候正好聚成那个点
            import nucleon; k=FAR/w; a=sm(np.log(NEAR0),np.log(NEAR1),np.log(k)); g=max(k,.6/s.W); o=np.zeros((s.H,s.W,3),np.float32)
            if k*s.W>.02: M=np.float32([[1/g,0,(1-1/g)*(s.W-1)/2],[0,1/g,(1-1/g)*(s.H-1)/2]]); o=cv2.warpAffine(lens.blur(s.net(t,FAR,back),.42/g),M,(s.W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)*min((1/k)**.45,14.)*(k/g)**2      # 越缩越密，也越亮
            if a>0: y,x=np.mgrid[:s.H,:s.W]; c=nucleon.point((x+.5-s.W/2)**2+(y+.5-s.H/2)**2,s.gl.c(T),s.K); o+=a*silver(c*np.clip(c,1e-6,None)**.38*1.45*FOG)
        if q is not None: o=q+o*np.exp(-.8*q)
        return o.astype(np.float32)
    def net(s,t,w,back=1.): # back：片尾落得比开头快得多，原来三分之一秒的“猛然放开”倒过来只剩两三格，绸面像是一下没了；放宽一些，才看得见它收成弦
        l=np.log10(w); K=float(np.interp(l,*s.EXPO))*sm(.02,.95,t)*sm(.02,.12,t); now=s.tau(t); v=s.v; un=sm(.15,1.7,t)      # 开头一秒：先亮起弦的前沿，绸面随后铺开
        q1,q2=s.shutter(t-s.T1,1.5,.30*back),s.shutter(t-s.T2,1.0,.24*back); zh=max(.42/(1+(w/125)**3)**(1/3),1.7/w+.10*(w<30)); e=min(zh,.6); v.set(zh=zh,ls=2*np.sqrt(.62**2+.4**2+zh**2),mx=.62+.3*e,my=.40+.3*e)
        v.set(kd=.55*K,ks=2.4*K,ks2=.75*K,amb=(.010+.05*(1-q1)**2)*K,ksh=.9*q1+.4*(1-q1),rim=(.12+.40*(1-q1)**2)*K)
        px=w/s.W; pl=w*v._ls[None]/v.LW; core=.0045*(1+.9*sm(0.,.3,l)); cw=max(.004,1.1*px*v.G); C=s.cells(t,w); O=(0.,0.,0.); P2=tuple(s.P2)
        def sheet(m,k,t0,t1,E,q,C=O,D=O,now=now): # 一张世界面，只画曝光还够得着的那一段
            t0=max(t0,now-4*E); p=(px if m else pl)*.62; L=s.tab[k][2]
            if t1-t0>1e-5: v.sheet(m,k,0.,L,t0,t1,int(np.clip(L/p,64,20000)),int(np.clip((t1-t0)/p*.8,4,9000)),now,E,px*v.G*1.3,.55/(.55+.45*q),core*(1+5*(1-q)),cw,w,v3(*C),v3(*D))
        for m in (0,1):
            v.clear(m); E=(.50-.10*sm(.25,.66,l)+.16*sm(.75,1.2,l))*(.016+.984*q1)*(.03+.97*un)
            for k in (0,1): sheet(m,k,-1e9,min(now,TM),E,q1)
            sheet(m,2,0,now-TM,E,q1,now=now-TM)
            if w>4: E=.42*(.22+.78*q2); D=s.out; n2=1.9*(now-s.TS); sheet(m,5,-1e9,min(n2,0),E,q2,P2,now=n2); sheet(m,3,0,n2,E,q2,P2,tuple(D),n2); sheet(m,4,0,n2,E,q2,P2,tuple(-D),n2)      # 小的弦走得快
            if len(C):
                p=px if m else pl; f=.62 if w<40 else 1.1 if w<150 else 1.7; L=np.array([z[2] for z in s.tab])[C[:,2,0].astype(int)]*C[:,0,3]; ns=2**np.clip(np.ceil(np.log2(L/p/f)),4,14).astype(int); nt=2**np.clip(np.ceil(np.log2(4*C[:,3,0]*C[:,0,3]/p/f)),3,11).astype(int)
                for a,b in {*zip(ns.tolist(),nt.tolist())}: q=np.ascontiguousarray(C[(ns==a)&(nt==b)]); v.crowd(m,len(q),a,b,q,w)
            if m==0: v.accum()
        return np.repeat(v.image(0.,.003-.001*sm(1.3,1.9,l))[...,None],3,2)
    @property
    def long(s): return [k for k,z in enumerate(s.tab) if z[2]>20]
make=Strings
if __name__=='__main__':
    """单看一张（先把仓库根目录加进 PYTHONPATH）：python films/duishi/shots/1_micro/strings.py 输出.png 秒 [宽x高]。秒可以是负数，表示离片尾还有几秒"""
    import sys; from pathlib import Path; from shortkit import grade; from shortkit.stage import Film
    W,H=map(int,(sys.argv[3] if len(sys.argv)>3 else '960x540').split('x')); F=Film(Path(__file__).resolve().parents[2]); t=float(sys.argv[2]); full=F.width; F.width=lambda x:full(x if x>=0 else F.seconds+x); im=Strings(SimpleNamespace(film=F,W=W,H=H,fps=30,q=1.,K=W/1920),{'t0':0.}).shoot(t); cv2.imwrite(sys.argv[1],(grade.grade(im,**LOOK['foam_storm'])[...,::-1]*255+.5).astype(np.uint8))
