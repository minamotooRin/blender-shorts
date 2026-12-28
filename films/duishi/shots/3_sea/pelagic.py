"""鲸季的海：母子周围的其他生命，画面宽 30 米到 1 万多米，大迁徙和父岛两段共用。
几群座头鲸（伴游、深潜、上浮换气、追逐）、两队海豚、两个饵球、几股鱼群，都按真实大小，各走各的路，路线钉在海水里；画面只会越张越宽，所以它们只能从画面边缘进来，再随变焦缩小。
荧光只有一个来路：谁搅动了水，水就在谁身后亮，边走边散开、被涡流揉弯、慢慢熄灭。每个光点由出生时刻编号，位置只由编号和年龄决定，不随帧跳动。
小到看不清时，反差按“身长占画面宽的几分之几”平滑降到零（seen），降到零以后才不再画；与分辨率无关，倒着放也一样。"""
import numpy as np, cv2
from numba import njit
from shortkit import lens; from shortkit.noise import Tex; from shortkit.raster import Raster, quads
import humpback as hb, whale_motion as wm
C=lens.C; az,el=np.radians(166),np.radians(50); LD=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)],np.float32); sm=lens.sm
def seen(L,fw): return float(sm(np.log(.0008),np.log(.0042),np.log(min(L,16.)/fw)))      # 再大的群也按 16 米算，拉到 20 公里宽时海面上一律归于平静； 身长 L 米的动物还看得见几成：占画面宽千分之四（1080p 下 8 像素）起变淡，到万分之八（1.5 像素）恰好为零
# ---------- 贴着海水走的路线 ----------
_g=np.linspace(-60,60,12001); _v=np.array([wm.speed(x) for x in _g]); _s=np.concatenate([[0],np.cumsum((_v[1:]+_v[:-1])/2)*(_g[1]-_g[0])]); _s-=np.interp(-16.,_g,_s)
def off(T): return np.interp(T,_g,_s)[...,None]*wm.HEAD if np.ndim(T) else float(np.interp(T,_g,_s))*wm.HEAD      # 画面中心（母鲸的眼睛）在海水坐标里的位置
class Path: # at：第 Ta 秒离母鲸眼睛多远（米）；h：航向（度）；v：米/秒；k：每秒转多少度；wob：左右轻摆的幅度（度）
    def __init__(s,at,Ta,h,v,k=0.,wob=3.,seed=0): r=np.random.default_rng(seed); s.p=np.asarray(at,float)+off(Ta); s.Ta=Ta; s.h=np.radians(h); s.v=v; s.k=np.radians(k); s.w=np.radians(wob); s.f=r.uniform(.22,.34); s.q=r.uniform(0,6.28); g=np.arange(-45,45,.05); a=s.head(g+Ta); s.g=g; s.x=np.cumsum(np.cos(a))*.05*v; s.y=np.cumsum(np.sin(a))*.05*v; s.x-=np.interp(0,g,s.x); s.y-=np.interp(0,g,s.y)
    def head(s,T): return s.h+s.k*(T-s.Ta)+s.w*np.sin(s.f*T+s.q)
    def __call__(s,T): d=np.asarray(T,float)-s.Ta; return s.p[0]+np.interp(d,s.g,s.x),s.p[1]+np.interp(d,s.g,s.y),s.head(np.asarray(T,float))
# ---------- 贴片：皮色、法线、高度、覆盖率，逐级缩小 ----------
def mips(a,n): return [a]+(mips(cv2.resize(a,(a.shape[1]//2,a.shape[0]//2),interpolation=cv2.INTER_AREA),n-1) if n>1 else [])
SW,SH,SM=512,320,.034      # 鲸的贴片 17.4 米 × 10.9 米，每像素 3.4 厘米；原点在体长五成半处，头朝 +x
def whale_sprite(T,pose,ph):
    """用鲸的解剖模型画一张俯视贴片。pose：0 巡游 1 俯冲 2 转身侧滑；ph：摆尾相位"""
    P0=[(-3.,-6.,-8.,-7.,-4.),(-34.,-30.,-22.,-14.,-6.),(-3.,2.,6.,4.,0.)][pose]; sw=20*np.sin(ph); gr=lambda x:np.clip((x-.22)/.88,0,1)**1.35; X=(0.,.25,.5,.8,1.1); bend=[(0,3,0,-4,-7),(0,-4,-2,6,12),(0,9,20,30,34)][pose]; roll=[6.,-10.,24.][pose]
    m=hb.Spine([(x,b) for x,b in zip(X,bend)],[(x,p+20*gr(x)*np.sin(ph-3.4*x)) for x,p in zip(X,P0)],[(0,roll),(.5,roll*.7),(1.1,0)],13.6); m.pin([.55,0,0],[0,0,0]); f=.10*np.sin(ph*.5+1.)
    l,r=[(dict(d0=(.34,.95,-.22+f),d1=(.80,.62,-.30+f),twist=(8,-8),sweep=.24),)*2,(dict(d0=(.10,.98,-.10),d1=(.45,.88,.05+f),twist=(4,-10),sweep=.22),)*2,(dict(d0=(.05,.98,-.30+f),d1=(.40,.90,-.25),twist=(10,-4),sweep=.22),dict(d0=(.50,.84,-.25),d1=(.90,.42,-.30+f),twist=(8,-10),sweep=.26))][pose]
    R=Raster(SW*2,SH*2,SW*SM,7); 
    for P,F,V,N in hb.build(m,T,l,r,curl=(.02-.02*np.sin(ph-3.6),)*2,ns=420,nt=260): R.draw(P,F,np.concatenate([V,N],-1))
    A=R.A; an=(R.Z>-1e8).astype(np.float32); s,l_,q,part=A[...,0],np.abs(A[...,1]),A[...,2],A[...,3]; N=A[...,4:7]; N=N/(np.linalg.norm(N,axis=-1,keepdims=True)+1e-9); n1=T(s*5.5,A[...,1]*2.4,1.,1); n2=T(s*13,A[...,1]*5.7,1.,3); n3=T(s*31,A[...,1]*13,1.,5); S3=lambda a,b,x:sm(a,b,x)[...,None]
    dk=C(.026,.040,.058)*(1+.22*n1+.18*n2)[...,None]+C(.030,.036,.040)*(np.clip(n2+.6*n3-.55,0,1.4)*.30)[...,None]; pale=C(.50,.545,.555)*(.80+.13*n1)[...,None]; e=np.interp(s,[0,.2,.45,.7,1.],[.70,.64,.62,.84,1.2]); w=S3(0.,.09,l_-e+.05*n2); c=dk*(1-w)+pale*w
    fl=(part>1.5)&(part<3.5); n4=T(s*3.4+part*3.1,A[...,1]*.42+part,1.15,6)+.5*T(s*8+part*3.1,A[...,1]*1.1,1.15,7); m_=S3(-.15,.75,.38+.42*n4+.55*sm(.55,.9,s)-1.1*(1-sm(.05,.30,s))+.4*np.exp(-(l_/.16)**2)); c=np.where(fl[...,None],dk*(1-m_)+C(.42,.475,.50)*(.88+.10*n3)[...,None]*m_,c); c=np.where((part>3.5)[...,None],dk*1.05+C(.10,.115,.12)*(np.clip(n1+.4*n2,0,1)*.35+.25*np.exp(-((1-l_)/.06)**2))[...,None],c); c=np.where((np.abs(part-1)<.5)[...,None],dk*1.1,c)
    o=np.concatenate([c,N,np.where(an>0,R.Z,0.)[...,None],np.ones_like(c[...,:1])],-1)*an[...,None]; return cv2.resize(cv2.GaussianBlur(o.astype(np.float32),(0,0),.7),(SW,SH),interpolation=cv2.INTER_AREA)
DW,DH,DM=256,128,.0115      # 海豚的贴片 2.94 米 × 1.47 米
def dolphin_sprite(ph):
    """宽吻海豚从正上方看：细吻、圆额、收得很紧的尾柄、后掠的胸鳍和尾鳍。摆尾是上下的，俯视只见尾鳍一伸一缩"""
    k=2; X,Y=np.meshgrid((np.arange(DW*k)+.5)*DM/k-DW*DM/2,DH*DM/2-(np.arange(DH*k)+.5)*DM/k); L=2.3; s=(.40*L-X)/L; y=Y/L; a=np.abs(y); hw=np.interp(s,[0,.02,.055,.085,.12,.20,.32,.45,.60,.75,.88,.96,1.],[.004,.013,.017,.030,.062,.090,.103,.098,.072,.040,.017,.012,.004]); hw=cv2.GaussianBlur(hw.astype(np.float32),(0,0),2.2*k); b=sm(0,1,(hw-a)*L/DM*k+.5)*(s>0)*(s<1); u=np.clip(a/np.maximum(hw,1e-4),0,1)
    fs=1-.30*(.5+.5*np.sin(ph)); t=(a-.012)/(.128*fs); le=.930+.050*np.clip(t,0,1)+.028*np.clip(t,0,1)**2; te=1.002-.010*np.cos(np.pi*np.clip(t,0,1)*1.0)+.028*np.clip(t,0,1)**2+.004; fk=((t>-.1)&(t<1)&(s>le)&(s<te)).astype(np.float32); t2=(a-.075)/.105; l2=.245+.115*np.clip(t2,0,1)**1.15; e2=.330+.070*np.clip(t2,0,1); pf=((t2>-.2)&(t2<1)&(s>l2)&(s<np.maximum(e2,l2+.006))).astype(np.float32); al=np.maximum(np.maximum(b,cv2.GaussianBlur(fk,(0,0),k*.6)),cv2.GaussianBlur(pf,(0,0),k*.6)); body=b[...,None]
    cape=sm(.92,.45,u+.10*np.cos((s-.42)*7))[...,None]; c=C(.120,.137,.150)*(1-cape)+C(.034,.043,.054)*cape; c=c*body+C(.045,.055,.066)*(1-body); d=np.exp(-(a/.006)**2)*sm(.46,.50,s)*(1-sm(.56,.62,s)); c=c*(1-.55*d[...,None]); ny=np.clip(y/np.maximum(hw,1e-4),-1,1)*.92*b; nz=np.sqrt(np.clip(1-ny**2,.05,1)); z=(np.sqrt(np.clip(1-u*u,0,1))*hw*L*.9)*b-.10*(1-b)+.10*np.sin(ph)*np.clip((s-.5)/.5,0,1)**2
    o=np.concatenate([c,(0*ny)[...,None],ny[...,None],nz[...,None],z[...,None],np.ones_like(z)[...,None]],-1)*al[...,None]; return cv2.resize(o.astype(np.float32),(DW,DH),interpolation=cv2.INTER_AREA)
@njit(fastmath=True,cache=True)
def blit(D,S,m,cx,cy,ang,px,sc,dep,gain,lx,ly,lz,foam):
    """把一张贴片按朝向、大小、深度叠进水下层 D（RGB 与遮挡）。每个像素取 9 个点平均，亮度只随覆盖面积变。水下的颜色与母子段同一套吸收和光照"""
    H,W=D.shape[:2]; h,w=S.shape[:2]; r=np.hypot(w,h)*.5*m*sc/px+2; ca,sa=np.cos(ang),np.sin(ang); f=1/(m*sc); q=np.zeros(8,np.float32)
    for i in range(max(int(cy-r),0),min(int(cy+r)+2,H)):
        for j in range(max(int(cx-r),0),min(int(cx+r)+2,W)):
            q[:]=0.
            for a in range(3):
                for b in range(3):
                    X=(j+(b+.5)/3-cx)*px; Y=(cy-i-(a+.5)/3)*px; u=(X*ca+Y*sa)*f+w*.5-.5; v=h*.5-(Y*ca-X*sa)*f-.5
                    if u<0 or v<0 or u>=w-1 or v>=h-1: continue
                    e=int(u); g=int(v); x=u-e; y=v-g
                    for k in range(8): q[k]+=(S[g,e,k]*(1-x)+S[g,e+1,k]*x)*(1-y)+(S[g+1,e,k]*(1-x)+S[g+1,e+1,k]*x)*y
            A=q[7]/9
            if A<1e-3: continue
            A=min(A,1.); n=1/q[7]; nx,ny,nz=q[3]*n,q[4]*n,q[5]*n; l=1/(np.sqrt(nx*nx+ny*ny+nz*nz)+1e-6); nx,ny,nz=(nx*ca-ny*sa)*l,(nx*sa+ny*ca)*l,nz*l; nl=min(max((nx*lx+ny*ly+nz*lz+.1)/1.1,0.),1.); d=dep-q[6]*n*sc; wet=max(-d,0.); d=max(d,0.); V=np.exp(-.10*d)*A*gain; sk=.5+.5*nz
            fo=foam*np.exp(-((dep-q[6]*n*sc)/.16)**2)*(1-nz*nz)
            for k,(ex,s1,s2,fm) in enumerate(((.782,2.25,.16,.45),(.161,2.06,.30,.66),(.0966,1.77,.475,.80))): D[i,j,k]=D[i,j,k]*(1-V)+((q[k]*n*(nl*s1+sk*s2)*np.exp(-ex*d))+fo*fm)*A*gain
            D[i,j,3]=D[i,j,3]*(1-V)+V
# ---------- 尾迹：谁游过，水就在谁身后亮 ----------
_r=np.random.default_rng(41); M=1<<16; U=_r.random((M,4)).astype(np.float32); Z_=np.clip(_r.standard_normal((M,3)),-2.6,2.6).astype(np.float32); B_=np.minimum(_r.pareto(1.9,M)*.75+.25,7).astype(np.float32); pick=lambda k,a:(k*40503+a*7919+(k>>5)*911)%M
class Wakes:
    """把所有动物身后的光点攒在一起，一次画完"""
    def __init__(s): s.T=Tex(512,8,4); s.o=[]
    def eddy(s,x,y,age,A): # 尾迹被涡流揉开：先是一两米的小卷，再是十几米的大弯；位移随年龄慢慢长大
        g=A*np.clip(age,0,None)**.75; a,b=s.T(x,y,.42,0),s.T(x,y,.42,1); c,d=s.T(x,y,.075,2),s.T(x,y,.075,3); return x+g*(.13*a+.20*c),y+g*(.13*b+.20*d)
    def add(s,x,y,a,z): s.o.append(np.stack([x,y,a,z],-1).reshape(-1,4).astype(np.float32))
    def trail(s,pos,n,T,rate,life,tau,w0,w1,b,dep,beat=0.,swirl=1.):
        """b 可以是数，也可以是随出生时刻变化的函数。pos(te,i)：第 i 只在 te 时刻的位置、航向；每只每秒撒 rate 个光点。光点的编号就是出生时刻，随后每一帧都认得出是同一粒"""
        k=np.arange(int(np.floor((T-life)*rate)),int(np.floor(T*rate))+1)[None]; i=np.arange(n)[:,None]; q=pick(k+200000,i); te=(k+U[q,0])/rate; age=T-te; x,y,h=pos(te,i); e=w0+w1*np.sqrt(np.clip(age,0,None)); l=Z_[q,0]*e; x,y=x-np.sin(h)*l,y+np.cos(h)*l; x,y=s.eddy(x,y,age,swirl); t=tau*(.35+1.5*U[q,1]**1.5)
        a=B_[q]*np.exp(-np.clip(age,0,None)/t)*sm(0,.18,age)*sm(0,.15,(life-age)/life)*(b(te) if callable(b) else b); a=a*(.30+1.4*np.sin(np.pi*beat*te+i*1.7)**2) if beat else a; k=age>0; dz=np.broadcast_to(dep,x.shape) if np.ndim(dep) else np.full(x.shape,dep); s.add(x[k],y[k],a[k],dz[k])
@njit(fastmath=True,cache=True)
def dots(img,x,y,a,s): # 单通道的光点；总光通量与落在像素的哪个角落无关
    H,W=img.shape
    for i in range(len(x)):
        r=int(3.2*s[i])+1; j0=int(np.floor(x[i])); i0=int(np.floor(y[i]))
        if j0+r<0 or j0-r>=W or i0+r<0 or i0-r>=H or a[i]<=0: continue
        k=1/(2*s[i]*s[i]); g0=k/np.pi*a[i]
        for q in range(max(i0-r,0),min(i0+r+1,H)):
            gy=np.exp(-k*(q+.5-y[i])**2)*g0
            for p in range(max(j0-r,0),min(j0+r+1,W)): img[q,p]+=gy*np.exp(-k*(p+.5-x[i])**2)
# ---------- 谁在哪里 ----------
class Whale: # du、dv：在队里的位置（向前、向左，米）；sc：体长与 13.6 米之比；dep：深度（米）随时间的两点；pose：贴片姿态；blow：第几秒换气
    def __init__(s,path,du,dv,sc,dep,pose=0,ph=0.,glow=1.,blow=None,seed=0): s.path,s.du,s.dv,s.sc,s.dep,s.pose,s.ph,s.glow,s.blow,s.seed=path,du,dv,sc,dep,pose,ph,glow,blow,seed; s.hz=.155/np.sqrt(sc)*(1.5 if path.v>2.5 else 1.)
    def pos(s,te,i=0): x,y,h=s.path(te); u=s.du+.9*np.sin(.21*te+s.ph); v=s.dv+.7*np.sin(.17*te+2*s.ph); return x+np.cos(h)*u-np.sin(h)*v,y+np.sin(h)*u+np.cos(h)*v,h+.05*np.sin(.19*te+s.ph)
    def depth(s,T): (a,da),(b,db)=s.dep; return da+(db-da)*float(sm(a,b,T))
def cast(T0):
    """T0：大迁徙开始的时刻（母子段的钟）。位置都是相对母鲸眼睛的米数，在画面张到那里前后取的；疏密不匀，近处压暗压深，不抢母子"""
    t=lambda x:T0+x; w=[]; P=Path
    a=P((64,31),t(5),26,1.35,.5,seed=1); w+=[Whale(a,2,-4.5,1.0,((t(2),7.),(t(12),5.)),0,.4),Whale(a,-7,5.5,.93,((t(2),9.),(t(12),7.)),0,2.6,.8)]      # 右上：一前一后的伴游
    a=P((-46,24),t(4),205,1.05,-2.2,seed=2); w+=[Whale(a,0,0,1.03,((t(2),11.),(t(10),30.)),1,1.2,.9)]                                                   # 左上：独自下潜，只剩胸鳍的白影和一串渐暗的尾印
    a=P((-196,84),t(8.4),-18,1.5,.6,seed=3); w+=[Whale(a,6,-6,1.0,((t(4),3.),(t(7.6),.25)),0,.2,1.,t(8.2),1),Whale(a,-6,6,.95,((t(5),4.),(t(9.4),.35)),0,1.9,1.,t(9.7),2),Whale(a,-12,-9,.90,((t(5),7.),(t(12),5.)),0,3.9)]   # 左上远处：三头轮流换气
    a=P((318,150),t(9),160,1.2,-.5,seed=4); w+=[Whale(a,0,0,1.0,((t(5),4.),(t(14),3.)),0,.9),Whale(a,2.5,5.2,.40,((t(5),2.),(t(14),1.5)),0,2.2,.8),Whale(a,-11,-5,.97,((t(5),8.),(t(14),7.)),0,4.4)]   # 另一对母子和护航的公鲸
    a=P((-455,-214),t(10),48,1.4,.4,seed=5); w+=[Whale(a,4,-5,.98,((t(5),5.),(t(14),4.)),0,1.4),Whale(a,-4,6,1.02,((t(5),6.),(t(14),7.)),0,5.)]
    a=P((720,-318),t(11),198,3.6,1.4,seed=6); w+=[Whale(a,u,v,c,((t(5),z),(t(14),z*.7)),2 if i%2 else 0,i*1.3,1.15,None,i) for i,(u,v,c,z) in enumerate(((14,0,1.0,3.),(3,8,1.03,2.),(0,-9,.98,3.),(-9,2,.95,4.),(-16,11,.97,3.),(-21,-7,.93,5.)))]      # 右下远处：几头公鲸追着一头母鲸跑，水搅得最亮
    a=P((1330,590),t(12),215,1.5,.2,seed=7); w+=[Whale(a,5,-6,1.,((t(5),4.),(t(14),4.)),0,.3),Whale(a,-6,5,.96,((t(5),5.),(t(14),4.)),0,3.3)]; a=P((-1180,300),t(12),12,1.6,.3,seed=8); w+=[Whale(a,0,0,1.,((t(5),4.),(t(14),4.)),0,.3),Whale(a,-14,7,.95,((t(5),4.),(t(14),4.)),0,4.)]; a=P((260,-760),t(12),75,1.5,-.3,seed=9); w+=[Whale(a,0,0,1.02,((t(5),4.),(t(14),4.)),0,2.),Whale(a,3,6,.42,((t(5),2.),(t(14),2.)),0,1.)]
    pods=[Pod(P((-92,-37),t(5.4),9,3.3,.35,2.,seed=11),58,1),Pod(P((560,330),t(10.4),196,3.4,-.3,2.,seed=12),74,2)]
    balls=[Ball((148,-57),T0,12.,7600,1,t(0)),Ball((-760,-392),T0,21.,9000,2,t(0))]
    bands=[Band((15.5,-6.6),T0+1.2,152,13,.9,320,1,1.),Band((-28,12.5),T0+3.2,38,27,1.5,620,2,1.),Band((37,-15.5),T0+3.4,196,34,1.8,760,3,.9),Band((-84,6),T0+5.2,72,46,2.4,1000,4,.9),Band((22,45),T0+5.3,8,42,2.2,900,5,.8),Band((182,46),T0+7.1,118,64,3.4,1300,6,1.),Band((-64,-101),T0+7.2,20,72,3.6,1400,7,.9),Band((352,-40),T0+9.4,78,90,4.6,1500,8,1.),Band((-330,40),T0+9.6,140,84,4.2,1500,9,.9),Band((90,214),T0+9.5,20,96,4.6,1500,10,.9),Band((-150,-246),T0+9.8,160,90,4.6,1400,11,.9)]
    return w,pods,balls,bands
class Pod: # 海豚：松散的箭头队形，三五头一伙，轮流跃出水面换气
    def __init__(s,path,n,seed):
        r=np.random.default_rng(seed+60); s.path,s.n=path,n; g=int(n/3.4); gv=r.normal(0,11,g); gu=-np.abs(gv)*.95+r.normal(0,5.5,g); k=r.integers(0,g,n); s.u=gu[k]+r.normal(0,2.4,n); s.v=gv[k]+r.normal(0,1.8,n); s.q=r.uniform(0,6.28,(n,4)); s.sc=r.uniform(.84,1.12,n); s.z=r.uniform(.7,2.6,n); s.f=r.uniform(.17,.27,n); s.i=np.arange(n)
    def pos(s,te,i): x,y,h=s.path(te); u=s.u[i]+1.1*np.sin(.55*te+s.q[i,0]); v=s.v[i]+.8*np.sin(.42*te+s.q[i,1])+.25*np.sin(1.3*te+s.q[i,3]); return x+np.cos(h)*u-np.sin(h)*v,y+np.sin(h)*u+np.cos(h)*v,h+.11*np.cos(.42*te+s.q[i,1])
    def leap(s,te,i): return np.sin(6.283*s.f[i]*te+s.q[i,2])      # 接近 1 时出水
    def depth(s,te,i): return s.z[i]*(1-.0*te)-(s.z[i]+.35)*sm(.45,1.,s.leap(te,i))
class Band: # 一股小鱼：顺着水流拉成的长带，时粗时细，慢慢蜿蜒。到了节拍上从队首到队尾挨个一侧身，整条带子亮起一道波；两道波之间也一直看得见，不会整条暗掉
    def __init__(s,at,Ta,h,L,w,n,seed,g):
        r=np.random.default_rng(seed+90); s.p=np.asarray(at,float)+off(Ta); s.Ta,s.h,s.L,s.w,s.g=Ta,np.radians(h),L,w,g; q=r.random((n*3,2)); c=.5+.5*np.sin(q[:,0]*r.uniform(17,23)+r.uniform(0,6))*np.sin(q[:,0]*r.uniform(7,9)+r.uniform(0,6)); q=q[c+.35*r.random(n*3)>.42][:n]; s.s=q[:,0]; n=len(q); s.lat=np.clip(r.normal(0,1,n),-2.4,2.4); s.a=r.uniform(0,6.28,(n,3)); s.b=np.minimum(r.pareto(2.,n)*.7+.3,5); s.z=np.clip(r.gamma(2.5,1.8,n),.8,16); s.f=r.uniform(.6,1.4,6); s.am=r.uniform(.5,1.,8)*np.where(np.arange(8)%2,1,-1)
    def line(s,q,T): # 带子的中线与宽度，q：从队首往后多少（0-1）
        d=T-s.Ta; u=(.5-q)*s.L+.75*d; v=s.L*(.055*np.sin(5.1*q*s.f[0]-.16*d+s.f[1]*5)+.016*np.sin(12.5*q*s.f[2]-.33*d+s.f[3]*7)); w=s.w*1.5*(.18+np.sin(np.pi*np.clip(q,0,1))**.7*(.75+.45*np.sin(9*q*s.f[4]+s.f[5]*9-.2*d))); return u,v,w
    def draw(s,T,cue):
        o=[]; cq=T-cue[:,None]-s.s*.62-.05*np.sin(s.a[:,2])
        for k in range(5): # 每条鱼身后留一小段正在熄灭的光，连成细丝
            e=(k+(s.a[:,1]*3.7)%1)*.30/s.L; u,v,w=s.line(s.s+e,T-.05*k); v=v+w*(s.lat+.12*np.sin(2.1*T+s.a[:,0]))+(s.am[:len(cue),None]*.5*(1+np.tanh((cq-.25)/.28))).sum(0)*.55; c=np.maximum(cq-.06*k+.03,0); f=((1-np.exp(-c/.16))*np.exp(-c/.80)).max(0); o.append((s.p[0]+np.cos(s.h)*u-np.sin(s.h)*v,s.p[1]+np.sin(s.h)*u+np.cos(s.h)*v,s.b*s.g*(.26+.78*f)*np.exp(-k*.38),s.z))
        return [np.concatenate(x) for x in zip(*o)],f
class Ball: # 饵球：几千条鱼绕着一个中心转，中间密得发黑，侧身的一面映着月光；猎手一次次穿过，鱼群让开一道口子又合上
    def __init__(s,at,Ta,R,n,seed,T0):
        r=np.random.default_rng(seed+30); s.p=np.asarray(at,float)+off(Ta+7); s.Ta,s.R,s.T0=Ta,R,T0; q=r.random(n); s.r=(.16+.84*np.sqrt(q))*(1+.10*r.standard_normal(n)); s.a=r.uniform(0,6.283,n); s.sg=1 if seed%2 else -1; s.z=5.+R*.42*(1-np.clip(s.r,0,1)**2)*r.uniform(-1,1,n)+.10*R; s.q=r.uniform(0,6.283,(n,2)); s.b=np.minimum(r.pareto(2.2,n)*.6+.4,4); s.c=r.uniform(0,6.283,6); s.pu=r.uniform(.25,1.7,n); m=n//5; s.r[:m]=.95+1.35*r.random(m)**1.7; s.a[:m]=s.c[0]-1.05*(s.r[:m]-.95)+r.normal(0,.13,m)      # 五分之一的鱼拖成一条弧形的尾巴
        s.m=m; s.np=7 if R<15 else 9; s.pq=r.uniform(0,6.283,(s.np,2)); s.pw=r.uniform(.85,1.2,s.np)*4.6/(1.75*R)*np.where(np.arange(s.np)%3==2,-1,1); s.drift=np.array([.35,.12])
    def pred(s,te,i): # 猎手的路线：玫瑰形的圈子，一会儿在外面兜，一会儿穿过中心
        f=lambda t:(s.p[0]+s.drift[0]*(t-s.Ta)+s.R*(1.02*np.cos(s.pw[i]*t+s.pq[i,0])+.52*np.cos(-1.62*s.pw[i]*t+s.pq[i,1])),s.p[1]+s.drift[1]*(t-s.Ta)+s.R*(.92*np.sin(s.pw[i]*t+s.pq[i,0])+.50*np.sin(-1.62*s.pw[i]*t+s.pq[i,1]))); x,y=f(te); u,v=f(te+.05); return x,y,np.arctan2(v-y,u-x)
    def fish(s,T):
        d=T-s.Ta; w=s.sg*1.25/(s.R*(.38+s.r)); a=s.a+w*d; a[:s.m]=s.a[:s.m]+s.sg*.050*d+.03*np.sin(.7*d+s.q[:s.m,0]); br=1+.045*np.sin(.85*d+s.c[1]); r=s.R*s.r*br*(1+.17*np.cos(2*(a-.05*d)+s.c[2])+.10*np.cos(3*a+.08*d+s.c[3])+.05*np.cos(5*a-.13*d+s.c[4]))+.35*np.sin(1.7*d+s.q[:,1]); x=r*np.cos(a); y=r*np.sin(a)*.93; X=s.p[0]+s.drift[0]*d; Y=s.p[1]+s.drift[1]*d; g=0.
        for e,k in ((0.,1.),(.45,.8),(.95,.55),(1.6,.3)): # 猎手刚经过的地方还空着，过一会儿才合拢
            px,py,_=s.pred(T-e,np.arange(s.np)); ux=x[:,None]-(px-X); uy=y[:,None]-(py-Y); q=np.sqrt(ux*ux+uy*uy)+.05; f=k*1.75*s.pu[:,None]*np.exp(-(q/2.9)**2); x=x+(ux/q*f).sum(1); y=y+(uy/q*f).sum(1); g=g+(k*np.exp(-(q/3.6)**2)).sum(1)
        return x,y,X,Y,a,r,np.minimum(g,1.6)
class Life:
    """nightsea.py 每一格调用一次 draw，得到两层：水下（RGB 加遮挡，由海面着色器折射后叠进水里）和水上（飞沫、换气的雾）"""
    def __init__(s,W,H,K,T0,cue): s.W,s.H,s.K=W,H,K; T=Tex(1024,8,8); s.ph=8; s.ws=[[mips(whale_sprite(T,p,6.2832*k/s.ph),7) for k in range(s.ph)] for p in range(3)]; s.ds=[mips(dolphin_sprite(6.2832*k/6),7) for k in range(6)]; s.w,s.pods,s.balls,s.bands=cast(T0); s.T0=T0; s.cue=np.asarray(cue,float)+T0; s.wk=Wakes()
    def pasteup(s,D,sheet,m,ph,*a): # 相邻两张摆尾的贴片按比例掺着画，动作连续；贴片选比屏幕像素细两三倍的一级，换级时清晰度不跳
        n=len(sheet); f=(ph/6.2832%1)*n; i=int(f); f-=i; k=int(np.clip(np.floor(np.log2(max(a[3]/(m*a[4]),1e-3))-.9),0,len(sheet[0])-1)); blit(D,sheet[i][k]*np.float32(1-f)+sheet[(i+1)%n][k]*np.float32(f),m*2**k,*[float(v) for v in a[:7]],*[float(v) for v in LD],float(a[7]))
    def draw(s,T,fw):
        """T：母子段的钟；fw：画面宽（米）。返回 D (H,W,4) 与 A (H,W,4)"""
        W,H=s.W,s.H; px=fw/W; o=off(T); D=np.zeros((H,W,4),np.float32); A=np.zeros((H,W,4),np.float32); X=lambda x:(x-o[0])/px+W/2; Y=lambda y:H/2-(y-o[1])/px; hw,hh=fw/2,fw*H/W/2; near=lambda x,y,m:abs(x-o[0])<hw+m and abs(y-o[1])<hh+m; wk=s.wk; wk.o=[]; G=np.zeros((H,W),np.float32); mat=np.zeros((H,W),np.float32); gl=np.zeros((H,W),np.float32); sh=[]
        # 饵球和鱼群先画：鱼身挡住底下的光，侧身的才映出月色
        for b in s.balls:
            k=seen(b.R*1.6,fw)
            if k<=0 or not near(b.p[0],b.p[1],b.R*3+16): continue
            x,y,cx,cy,a,r,g=b.fish(T); cl=T-s.cue[3:]; ds=(1-np.sin(a-b.c[5]))*.5; f=np.maximum(cl[:,None]-ds*.75,0); fl=((1-np.exp(-f/.10))*np.exp(-f/.42)).max(0); th=a+np.pi/2*b.sg; mo=np.abs(np.cos(th-.25))**14; wv=np.clip(np.sin(3.1*a+r*.55-2.3*(T-b.Ta)+b.c[1]),0,1)**4; ex=np.clip(b.r,0,1.15)
            dots(mat,X(cx+x),Y(cy+y),np.full(len(x),.070*k/px**2*(b.R/12)**2*7600/len(x),np.float32),np.full(len(x),max(.20/px,.6),np.float32)); dots(gl,X(cx+x),Y(cy+y),(b.b*k*(.018+.16*mo*(.35+.65*wv)+.42*fl+.20*g)*np.exp(-b.z/16)*.022/px**2).astype(np.float32),np.full(len(x),max(.09/px,.55),np.float32))
            wk.add(cx+x+.5*np.sin(b.q[:,0]),cy+y+.5*np.cos(b.q[:,0]),b.b*k*.30*(ex**3*.55+1.0*g+.75*fl),b.z)      # 外圈和刚被冲散的地方，水搅得最厉害
            wk.trail(b.pred,b.np,T,70,3.6,1.2,.10,.18,1.05*k,1.5,2.); sh+=[(1.4,'d',*[float(v) for v in b.pred(T,i)],.86,k*seen(2.6*4,fw)**.5,i*1.3+T*13.,0.) for i in range(b.np)]
        for b in s.bands:
            k=seen(b.L*.22,fw)
            if k>0 and near(b.p[0],b.p[1],b.L*.6+18): (x,y,e,z),_=b.draw(T,s.cue); wk.add(x,y,e*k*1.25,z); n=len(b.s); dots(mat,X(x[:n]),Y(y[:n]),np.full(n,.022*k/px**2,np.float32),np.full(n,max(.14/px,.6),np.float32))
        for p in s.pods:
            k=seen(2.3*2.2,fw); cx,cy,_=p.path(T)
            if k<=0 or not near(cx,cy,75): continue
            wk.trail(p.pos,p.n,T,46,5.5,1.9,.07,.17,.85*k,1.1,2.2); x,y,h=p.pos(T,p.i); z=p.depth(T,p.i); sh+=[(z[i],'d',x[i],y[i],h[i],p.sc[i],k,T*11.+p.q[i,0],1.) for i in p.i]; s.splash(A,p,T,X,Y,px,k)
        for w in s.w:
            k=seen(13.6*w.sc,fw); x,y,h=[float(v) for v in w.pos(T)]
            if k<=0 or not near(x,y,20+30*w.path.v): continue      # 尾迹有三十秒长，整条都在画外才不画
            z=w.depth(T); sh.append((z,'w%d'%w.pose,x,y,h,w.sc,k,6.283*w.hz*T+w.ph,1.)); L=13.6*w.sc; g=w.glow*k*(.55+.45*min(w.path.v/1.5,2.)); dp=z+.8
            def flank(te,i): # 光从身体两侧剪切出来：出生在体侧，随后留在原地，被身子甩在后面
                q=pick((te*997).astype(np.int64)+200000,w.seed+int(w.ph*10)); a=U[q,2]; hwid=np.interp(a,[0,.1,.3,.5,.75,.95],[.03,.055,.10,.095,.045,.02])*L; x_,y_,h_=w.pos(te); u=(.55-a)*L; v=hwid*np.where(U[q,3]<.5,-1,1); return x_+np.cos(h_)*u-np.sin(h_)*v,y_+np.sin(h_)*u+np.cos(h_)*v,h_
            wk.trail(flank,1,T,150,9.,2.4,.10,.16,.62*g,dp); fl=lambda te,i:(lambda a:(a[0]-np.cos(a[2])*.5*L,a[1]-np.sin(a[2])*.5*L,a[2]))(w.pos(te)); wk.trail(fl,1,T,120,30.,7.5,.45*w.sc,.42,.70*g,dp+.5,w.hz*2,1.6)      # 尾鳍每拍一下留一个尾印，隔几米一团，慢慢淡去
            if w.blow is not None: s.blow(A,w,T,X,Y,px,k)
        k=seen(16.,fw)*float(sm(np.log(34.),np.log(80.),np.log(fw)))
        if k>0: # 母子自己的尾迹：近处由母子段画，画面张开后接着往后延伸；她们从静止慢慢游起来，所以越往后越淡。鲸身化进海里时它最后才熄
            v=lambda te:np.interp(te,_g,_v)/1.55
            for dx,dy,b,w0,hz in ((-11.4,-3.9,.50,.50,.156),(-2.6,2.2,.24,.25,.24)): wk.trail(lambda te,i:(off(te)[...,0]+dx,off(te)[...,1]+dy,np.full(np.shape(te),np.radians(14.))),1,T,150,34.,8.5,w0,.42,lambda te:b*k*v(te),1.2,hz*2,1.5)
        for z,kd,x,y,h,sc,k,ph,fo in sorted(sh,key=lambda v:-v[0]):
            if near(x,y,12): s.pasteup(D,s.ds if kd=='d' else s.ws[int(kd[1])],DM if kd=='d' else SM,ph,X(x),Y(y),h,px,sc,z,k,fo)
        a=1-np.exp(-mat); D[...,:3]=D[...,:3]*(1-a[...,None])+C(.0045,.0145,.0245)*a[...,None]; D[...,3]=1-(1-D[...,3])*(1-a*.90); gl=gl/(1+gl*.45); D[...,:3]+=gl[...,None]*C(.55,.92,1.05)
        return D,A,s.glow(np.concatenate(wk.o) if wk.o else np.zeros((0,4),np.float32),px,o,fw)
    def glow(s,P,px,o,fw):
        """所有尾迹的光点合成一张发光图：近的青绿，深的偏蓝，周围水里有一圈散射"""
        W,H=s.W,s.H; g=np.zeros((H,W,3),np.float32); x,y,a,z=P.T; x=(x-o[0])/px+W/2; y=H/2-(y-o[1])/px; k=(x>-9)&(x<W+9)&(y>-9)&(y<H+9)&(a>1e-4); x,y,a,z=x[k],y[k],a[k],z[k]; e=np.exp(-z/20.)[:,None]; c=(e*C(.105,.72,.96)+(1-e)*C(.012,.35,.86))*(a*np.exp(-z/15.)*(.13/px)**2*.62)[:,None]; lens.stars(g,x,y,c,np.clip(.13/px,.55,5.)); return g
    def splash(s,A,p,T,X,Y,px,k): # 海豚出水的一瞬：一小簇白沫，半秒多就散
        i=np.repeat(p.i,26); r=np.tile(np.arange(26),p.n); q=pick(r,i); f=p.f[i]; n=np.floor(f*T+p.q[i,2]/6.283-.25); t0=(n+.25-p.q[i,2]/6.283)/f; a=T-t0; m=(a>0)&(a<.9); i,q,t0,a=i[m],q[m],t0[m],a[m]
        if len(i)==0: return
        x,y,h=p.pos(t0,i); u=1.0*Z_[q,1]*.45*(.4+a*1.6)+.8+1.3*a; v=Z_[q,0]*.30*(.5+a*1.8); g=np.zeros(A.shape[:2],np.float32); dots(g,X(x+np.cos(h)*u-np.sin(h)*v).astype(np.float32),Y(y+np.sin(h)*u+np.cos(h)*v).astype(np.float32),(k*.013*np.exp(-a/.30)*sm(0,.08,a)*sm(.9,.6,a)/px**2).astype(np.float32),np.full(len(i),max(.07/px,.55),np.float32)); g=1-np.exp(-g); A[...,:3]=A[...,:3]*(1-g[...,None])+C(.42,.62,.74)*g[...,None]; A[...,3]=1-(1-A[...,3])*(1-g)
    def blow(s,A,w,T,X,Y,px,k): # 换气：一团雾从气孔喷出，长大、顺风飘走、散掉
        a=T-w.blow
        if a<=0 or a>5.5: return
        n=150; i=np.arange(n); q=pick(i,w.seed+5); x,y,h=[float(v) for v in w.pos(w.blow)]; L=13.6*w.sc; x+=np.cos(h)*(.55-.19)*L; y+=np.sin(h)*(.55-.19)*L; b=U[q,0]*.8; e=np.clip(a-b,0,None); r=.25+1.15*np.sqrt(e)*(.7+.6*U[q,1]); X_=x+np.cos(h)*1.1*b+Z_[q,0]*.42*np.sqrt(e)+(.75*e+.10*e*e)*.77; Y_=y+np.sin(h)*1.1*b+Z_[q,1]*.42*np.sqrt(e)+(.75*e+.10*e*e)*.64; g=np.zeros(A.shape[:2],np.float32)
        dots(g,X(X_).astype(np.float32),Y(Y_).astype(np.float32),(k*.115*(e>0)*sm(0,.25,e)*np.exp(-(e/1.9)**2)*sm(5.5,4.,a)/px**2*(.5+U[q,2])).astype(np.float32),np.maximum(r/px,.6).astype(np.float32)); g=.85*(1-np.exp(-g)); A[...,:3]=A[...,:3]*(1-g[...,None])+C(.36,.47,.58)*g[...,None]; A[...,3]=1-(1-A[...,3])*(1-g)
