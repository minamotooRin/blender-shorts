"""银河系内的主曝光：从太阳周围一百光年一直拉远到整个银盘，画面中心始终是太阳，银心在真实方向上。
大尺度的旋臂、尘埃、星光与电离氢区就是“银河”一段的那个盘面（gal_disc.py，同一份动力学模拟、同一时刻、同一套花纹），所以拉远途中没有任何换图；
模拟分辨不出的细节由带细节限制的湍流往下补：细丝比像素还细时自己收敛到平均值。近处的分子云（金牛、英仙、蛇夫……）与星云（猎户、北美洲、玫瑰……）放在真实坐标上。
整片天空绕着画面正中极慢地转，越拉越远，转动的中心滑向银心，到“银河”一段正好接上（spin.py）。下面的坐标都是银河自己的坐标，画到画面上时才转过去。
恒星场是分层的：每一层恒星的间距是上一层的两倍，拉远时暗星融进弥散光，亮星留下。"""
import numpy as np, cv2, taichi as ti
from numba import njit, prange
from shortkit import lens; from shortkit.lens import C, bbody
from shortkit.tix import *; from rnoise import *
from gal_disc import Disc as GalDisc; from spin import Spin, rot
LY=9.4607e15; KPC=3261.56   # 光年/千秒差距
GCK=(6.885,-4.452); GC=(GCK[0]*KPC,GCK[1]*KPC)          # 银心在画面里的位置（千秒差距；光年。右、上）
def gal(l,d): a=np.radians(l-32.89); return d*np.cos(a),d*np.sin(a)   # 银经、距离 → 画面坐标
POS={'orion':(-1265.,86.),'taurus':(-335.,287.),'vela':(-593.,-723.),'crab':(-5430.,2928.),'carina':(-1978.,-7234.),'magnetar':(26780.,12125.),'sgrA':GC}
CLOUD=np.array([ # 近处分子云：x, y, 长半轴, 短半轴（光年）, 方位角（度）, 浓度
(-335,287,95,34,150,1.),(-545,745,90,38,118,.9),(332,-275,80,40,30,.9),(284,-387,110,30,125,.7),(-62,-594,90,45,20,.6),(391,-254,60,22,60,.7),(-938,1173,190,60,140,.9),(1413,-104,330,120,20,1.),(278,1141,260,110,165,.8),
(-1265,60,210,75,72,1.25),(-1235,235,150,80,95,1.1),(-1784,-2285,330,130,40,1.),(-2635,-39,240,95,110,.9),(980,760,260,60,35,.6),(-820,-420,240,50,60,.55),(620,-980,300,70,10,.6),(1900,900,420,130,65,.8),(-1700,900,320,90,15,.6)],np.float32)
# 近处的电离氢区：银经、距离（光年）、半径（光年）、亮度；位置与大小取自观测
HII=[(209.0,1270,17,2.6),(205.5,1300,55,.35),(195.1,1300,60,.30),(160.6,1400,42,.55),(85.0,2590,66,.75),(78.2,3700,60,.60),(99.3,2850,46,.60),(110.2,2740,22,.6),(203.0,2350,22,.9),(206.3,5000,60,1.0),(6.0,4100,50,1.4),(7.0,4300,20,1.2),(17.0,5700,34,1.4),(15.1,5500,22,2.0),(287.6,7500,120,1.8),(134.7,7500,90,.9),(137.5,7500,72,.8),(80.5,4600,120,.55),(353.0,5500,46,1.5),(351.2,5500,38,1.3),(267.,2300,26,.7),(291.6,8900,40,1.),(173.5,5600,30,.8),(192.5,6500,34,.8)]
# 太阳附近由热星吹出并照亮的空腔：银经、投影到盘面的距离、半径（光年）、亮度、壁的浓度。前七处的方向和远近约略对应上天蝎星协、蛇夫座 ζ、角宿一、大犬座 ε 与 β、天蝎座 π、英仙座 ξ 和船帆座一带；
# 后五处没有对应的具体天体，是为了让画面各处都有层次而补的。真实的它们比这暗得多，亮度和壁的形状都是艺术处理
NEARBY=[(352.,425,165,.95,1.25),(9.,410,50,.55,.8),(316.,165,30,.12,.15),(233.,470,95,.30,.6),(346.,590,60,.65,.9),(158.,985,120,.5,.9),(258.,1250,300,.34,.7),(207.,1330,150,.40,.8),(100.,1180,130,.35,.7),(20.,860,95,.45,.9),(128.,640,70,.38,.8),(68.,1050,110,.5,1.)]
REF=[(166.6,444,11,1.5),(353.0,430,17,1.0),(300.,520,14,.55),(158.3,1000,16,.8),(206.5,1310,18,.7),(104.,1400,20,.6),(28.,900,18,.5),(230.,1000,24,.45),(65.,700,15,.5),(330.,780,20,.5)]   # 反射星云：昴星团、蛇夫座 ρ、变色龙、英仙……
TM=600.   # 用动力学模拟里的哪一刻（百万年）；“银河”一段从同一刻接着走
WB=3.2   # 底图的最小范围（千秒差距）：比它窄的画面共用同一张底图
def smx(a,b,x): return float(lens.sm(a,b,x))
@ti.data_oriented
class Disc:
    def __init__(s,ctx,ss=1):
        s.sp=Spin(ctx.film); s.R=ti.field(ti.f32,5); s.th,s.G=0.,np.array(GC); s.ctx=ctx; s.W,s.H,s.K=ctx.W,ctx.H,ctx.K; s.g=GalDisc(ctx.cache/'gal_movie.npz'); s.big=s.near=None; s.q=None; s.qw=0.; s.im=ti.Vector.field(3,ti.f32,(s.H,s.W)); s.wh=None; s.wd=ti.field(ti.f32,()); s.tr=None; s.cl=field(CLOUD.reshape(-1,6))
        s.bh,s.bw=int(s.H*1.25)+4,int(s.W*1.25)+4; s.b=ti.Vector.field(4,ti.f32,(s.bh,s.bw)); s.mg=int(round(s.W*.06)); s.BW,s.BH=s.W+2*s.mg,s.H+2*s.mg; s.tr=ti.Vector.field(4,ti.f32,(s.BH,s.BW)); s.lh,s.lw=s.BH//3+1,s.BW//3+1; s.l=ti.Vector.field(2,ti.f32,(s.lh,s.lw)); r=np.random.default_rng(8)
        s.f1,s.f2,s.f3,s.f4=[ti.Vector.field(4,ti.f32,(s.BH,s.BW)) for _ in range(4)]; s.f5=ti.field(ti.f32,(s.BH,s.BW)); s.PN=7; z=[(max(s.BH>>k,1),max(s.BW>>k,1)) for k in range(s.PN)]; o=np.cumsum([0]+[h*w for h,w in z]); s.py=ti.Vector.field(2,ti.f32,int(o[-1])); s.po=ti.field(ti.i32,(s.PN,3)); s.pz=z
        s.po.from_numpy(np.array([(o[k],*z[k]) for k in range(s.PN)],np.int32)); s.NR=256; s.rg=ti.Vector.field(4,ti.f32,s.NR); s.rh=ti.Vector.field(4,ti.f32,s.NR); s.Lw,s.Lh=160,90; s.lg=ti.Vector.field(4,ti.f32,(s.Lh,s.Lw)); s.lr=ti.Vector.field(2,ti.f32,(s.Lh,s.Lw))
        s.neb=np.array([(*gal(l,d),R*.55,A) for l,d,R,A in HII],np.float32); s.rf=np.array([(*gal(l,d),R*.6,A) for l,d,R,A in REF],np.float32); rr=np.minimum(r.pareto(1.5,(64,90))*.45+.08,3.2); ph=r.uniform(0,6.2832,(64,90)); s.nb=np.array([(*gal(l,d),R,A) for l,d,R,A,_ in NEARBY if A>.35],np.float32); s.cz=np.stack([rr*np.cos(ph),rr*np.sin(ph)*.8,np.minimum(r.pareto(.85,(64,90))+.03,60),r.random((64,90))],-1)   # 中央密、外围疏，亮度相差上千倍
    def place(s,T): # T：全片秒数。这一刻整张盘转到了哪里
        s.th,G=s.sp.at(T); s.G=G*KPC; s.O=[float(a+b) for a,b in zip(rot(-GC[0],-GC[1],s.th),s.G)]; [s.R.__setitem__(i,float(v)) for i,v in enumerate((np.cos(s.th),np.sin(s.th),*s.O))]      # O：太阳所在的地方此刻在画面哪里
    def scr(s,x,y): a,b=rot(x,y,s.th); return a+s.O[0],b+s.O[1]      # 银河坐标 → 以画面中心为原点的坐标（光年）
    @ti.func
    def wld(s,p): # 反过来
        q=p-v2(s.R[2],s.R[3]); return v2(s.R[0]*q[0]+s.R[1]*q[1],-s.R[1]*q[0]+s.R[0]*q[1])
    @ti.func
    def buf(s,P): # 银河坐标 → 底图坐标：底图不动时就是银河坐标本身，跟着画面走时先转到画面上
        return mix(P,v2(s.R[0]*P[0]-s.R[1]*P[1]+s.R[2],s.R[1]*P[0]+s.R[0]*P[1]+s.R[3]),s.R[4])
    def base(s,fw):
        """底图：gal_disc 的连续场，范围比画面大四分之一；画面窄于 WB 时固定不动，只算一次"""
        fk=fw/KPC; B=max(WB,1.25*fk); nw=int(s.W*np.clip(.55+.70*smx(np.log(3.),np.log(9.),np.log(fk)),0,1.25)); nh=int(nw*9/16)
        go=fk>1.9; s.R[4]=float(go)      # 画面宽过这个数以后，底图每一帧跟着画面重算
        if s.q is None or go or abs(B-s.qw)>1e-6 or s.qr:
            s.qr=go; s.g.rot=s.th if go else 0.; X,Y=lens.grid(nw,nh,B,*(-s.G/KPC if go else (-GCK[0],-GCK[1]))); px=nw/B; q=s.g.base(TM,X,Y,px,nw/1920); q['ha']=(.035*q['sf']*q['clump']*q['fine']*np.exp(-q['r']/12)).astype(np.float32); s.L=s.g.lit(TM); s.reg=s.regions(); s.q=q; s.qw=B; s.qg=(X,Y,px,nw,nh); a=np.zeros((s.bh,s.bw,4),np.float32); a[:nh,:nw]=np.stack([np.log(np.maximum(q['tau'],1e-3)),q['warm'],q['blue']+q['lagd']*.68,q['ha']],-1); s.b.from_numpy(a)
        return s.q
    def regions(s):
        """全部发光区：星表里的电离氢区、反射星云，加上盘面模拟里被点亮的那些。列：x, y, 半径（光年）, 亮度, 类别（0 电离氢 1 反射）, 花纹编号, 壁的浓度"""
        L2=s.L[1]; a=[(*gal(l,d),R*.80,A*.62,0,i*7+3,1.) for i,(l,d,R,A) in enumerate(HII)]+[(*gal(l,d),R,A*.62,0,i*11+401,D) for i,(l,d,R,A,D) in enumerate(NEARBY)]+[(*gal(l,d),R*.85,A*.42,1,i*5+205,.25) for i,(l,d,R,A) in enumerate(REF)]
        x,y=(L2[0]+GCK[0])*KPC,(L2[1]+GCK[1])*KPC; b=np.stack([x,y,1.35*.021*L2[2]**.40*KPC,.16*L2[2]**.42*L2[3],0*x,600+np.floor(L2[4]*9973),.8+0*x],-1); return np.vstack([np.array(a),b]).astype(np.float32)
    @ti.func
    def smp(s,u,v,nw,nh): # 三次卷积取样
        x=u*nw-.5; y=v*nh-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); o=v4(0.,0.,0.,0.)
        wx=v4(((-.5*a+1.)*a-.5)*a,((1.5*a-2.5)*a)*a+1.,((-1.5*a+2.)*a+.5)*a,((.5*a-.5)*a)*a); wy=v4(((-.5*b+1.)*b-.5)*b,((1.5*b-2.5)*b)*b+1.,((-1.5*b+2.)*b+.5)*b,((.5*b-.5)*b)*b)
        for n in range(4):
            for m in range(4): o+=s.b[ti.max(ti.min(J+n-1,nh-1),0),ti.max(ti.min(I+m-1,nw-1),0)]*wx[m]*wy[n]
        return o
    @ti.func
    def pyr(s,x,y,l): # 尘埃密度的多级缩小图，(x,y) 为缓冲里的像素坐标，l 为级数：投影时一步跨得远，就取粗一级，不会漏掉细丝也不会闪
        l=ti.max(ti.min(l,ti.cast(s.PN,ti.f32)-1.001),0.); i=ti.cast(l,ti.i32); f=l-i; r=v2(0.,0.)
        for k in range(2):
            n=ti.min(i+k,s.PN-1); o,h,w=s.po[n,0],s.po[n,1],s.po[n,2]; z=ti.pow(.5,ti.cast(n,ti.f32)); u=x*z-.5; v=y*z-.5; a=ti.floor(u); b=ti.floor(v); p=u-a; q=v-b; I=ti.cast(a,ti.i32); J=ti.cast(b,ti.i32); i0=ti.max(ti.min(I,w-1),0); i1=ti.max(ti.min(I+1,w-1),0); j0=ti.max(ti.min(J,h-1),0); j1=ti.max(ti.min(J+1,h-1),0)
            r+=((s.py[o+j0*w+i0]*(1-p)+s.py[o+j0*w+i1]*p)*(1-q)+(s.py[o+j1*w+i0]*(1-p)+s.py[o+j1*w+i1]*p)*q)*(1-f if k==0 else f)
        return r
    @ti.kernel
    def _rho(s,fw:ti.f32,B:ti.f32,nw:ti.i32,nh:ti.i32,am:ti.f32,gx:ti.f32,gy:ti.f32,nr:ti.i32):
        """第一遍：只定“哪里有什么”。中层的尘墙和尘柱、前景的暗帘、空腔里的电离气体，都是世界里固定的函数"""
        px=fw/s.W
        for y,x in s.f1:
            P=s.wld(v2((x-s.mg+.5)/s.W-.5,(s.H/2-(y-s.mg)-.5)/s.W)*fw); l=tex2c(s.l,(x+.5)/s.BW,(y+.5)/s.BH)
            w0=v2(fbm2l(P/420.+v2(3.1,.2),41,px/420.,9,.55),fbm2l(P/420.+v2(.7,5.3),43,px/420.,9,.55)); w1=v2(fbm2l(P/96.+w0*.6+v2(1.7,2.9),45,px/96.,8,.55),fbm2l(P/96.+w0*.6+v2(6.2,.4),47,px/96.,8,.55))
            q=P+(w0*42.+w1*8.)*am; ta=v2(q[0]*.543+q[1]*.840,q[1]*.543-q[0]*.840); qa=v2(ta[0]*.52,ta[1]); qb=s.buf(q); b=s.smp(qb[0]/B+.5,.5-qb[1]/B*(ti.cast(nw,ti.f32)/nh),nw,nh); r=ti.sqrt((P[0]-gx)**2+(P[1]-gy)**2)/3261.56; tb=ti.exp(b[0]); warm=ti.max(b[1],0.); blue=ti.max(b[2],0.); ha=ti.max(b[3],0.); rf=l[1]
            # 往下补的细节：三级脊线加对数正态的起伏，密处抽成细丝，疏处透亮
            r1=ridge2l(qa/250.+w0*.45,51,px/250.,10,.60); r2=ridge2l(qa/82.+w0*.4+w1*.22,53,px/82.,9,.60); r3=ridge2l(q/25.+w1*.45,55,px/25.,8,.68); c1=fbm2l(qa/310.+w0*.4,57,px/310.,10,.58); c2=fbm2l(q/52.+w1*.35,59,px/52.,8,.63)
            c4=fbm2l(q/15.+w1*.25,67,px/15.,8,.66)       # 最细的一档：气体的絮、尘墙边上的毛刺
            c0=fbm2l(P/2300.+w0*.10+v2(5.2,1.4),61,px/2300.,5,.55)*ss(700.,2600.,P.norm()); D=ti.exp(1.9*c1*(1-.45*s.wd[None])+.5*c2+.45*c4+2.1*c0)*(.03+1.9*ti.pow(r1,2.)+1.9*ti.pow(r2,2.)*(.12+r1)+.8*ti.pow(r3,1.8)*(.05+r2))*1.45
            c=0.
            for i in range(s.cl.shape[0]): # 近处的分子云
                o=v2(s.cl[i,0],s.cl[i,1]); e=rot2(P+w1*26.+w0*46.-o,-s.cl[i,4]*.0174533); c=ti.max(c,s.cl[i,5]*ti.exp(-((e[0]/s.cl[i,2])**2+(e[1]/s.cl[i,3])**2)*.8))
            loc=c*(.10+1.9*ti.pow(r2,1.5)+1.5*ti.pow(r3,1.5)*(.3+r2))*1.7; R0=P.norm(); bub=ss(120.,620.,R0+90.*w0[0]*2.)   # 太阳在本地泡里，四周一两百光年几乎没有尘埃
            tau=tb*mix(1.,D,am)*mix(.10,1.,bub)+loc
            # 星团吹出的空腔：腔壁是一圈尘墙，壁上沿径向伸进来的指状突起就是尘柱（角向的花纹密、径向的花纹疏），柱尖永远朝着星团
            cav=0.; wall=0.; gas=0.; teal=0.; ref=0.
            for i in range(nr):
                G=s.rg[i]; H=s.rh[i]; o=P-v2(G[0],G[1]); u=o.norm()/G[2]
                if u<3.4: # 气体先被大尺度的湍流揉过，再谈半径：空腔不是圆的，一侧往往已经吹穿
                    sd=ti.cast(H[1],ti.i32); m=P/G[2]; pm=px/G[2]; o+=v2(fbm2l(m*.52+v2(H[1]*.13,.7),sd+740,pm*.52,7,.40),fbm2l(m*.52+v2(.3,H[1]*.17),sd+760,pm*.52,7,.40))*G[2]*.80; d=o.norm()+1e-4; u=d/G[2]; e=o/d; th=H[1]*2.4; open=e[0]*ti.cos(th)+e[1]*ti.sin(th)
                    k=2.3+.75*u; qq=e*k+v2(H[1]*.37,H[1]*.91); pq=px*k/ti.max(d,.25*G[2]); n0=fbm2l(qq*.62,sd+700,pq*.62,8,.56); n1=ss(-.02,.62,fbm2l(qq*1.75+w1*.45+w0*.3,sd+720,pq*1.75,8,.58)); pl=ss(-.15,.35,fbm2l(e*.8+v2(H[1]*.7,3.),sd+780,.0,2,.5)+.1)      # 尘柱只长在一部分壁上
                    z=u-1.02-.42*open+.62*n0+.62*(n1-.22)*(.15+.85*pl)+.30*(r3-.35)+.22*c2+.20*c1+.13*c4; wt=H[2]; f=ss(2.6,1.7,u); sz=ss(25.,170.,G[2]/px*1920./s.W); cv=(1-ss(-.02,mix(1.0,.24,sz),z))*wt*f; cav=ti.max(cav,cv); wall=ti.max(wall,ss(-.02,mix(.9,.20,sz),z)*mix(.30,1.,sz)*(1-ss(.8,1.8,u+.4*n0+.3*open))*wt*H[3]*(.10+.90*pl)*ti.max(.15+1.0*n1+.8*c2+2.6*r3*r3+.5*r2,0.)); g=G[3]*ti.exp(-(u/1.15)**2)*wt*f*(.30+.70*ss(mix(1.3,.75,sz),-.55,z))
                    if H[0]<1.5: gas+=g; teal+=g*H[0]*ss(1.25,.05,u-.25*open+.10*n0)
                    else: ref+=g
            rm=tau*(1-.93*cav*am)+ti.max(wall,0.)*2.6*am
            # 前景的暗帘与暗球：离镜头近，花纹更大、更软（不在焦点上），后面的光只从薄处和边缘透过来
            pf=P*.93+v2(311.,-127.); s1=ridge2l(pf/205.+w0*.7+v2(2.7,8.1),71,px/205.*2.2,7,.52); s2=fbm2l(pf/150.+w0*.5,73,px/150.*2.2,7,.55); s3=ridge2l(pf/61.+w1*.35,75,px/61.*2.4,6,.55); rf_=ti.max(s1*1.25+.62*s2-.36,0.)*(.5+1.7*s3)*2.4*mix(.0,1.,ss(150.,430.,R0+150.*w0[1]))*(1-ss(2600.,9000.,fw))
            wis=mix(1.,ti.exp(.9*c2+.5*c1)*(.22+1.35*ti.pow(r2,1.4)+.7*ti.pow(r3,1.4)),am)
            s.f1[y,x]=v4(rm,rf_*am,gas+ha,teal); s.f2[y,x]=v4(warm,blue*wis,ref+rf*wis,tb); s.f3[y,x]=v4(c1,c2,r2,r3); s.f5[y,x]=c4; s.f4[y,x]=v4(fbm2l(P/520.+w0*.7+v2(8.3,2.1),63,px/520.,9,.56)+.35*fbm2l(P/60.+w1*.4,65,px/60.,7,.56),w1[0],w1[1],c0)
    @ti.kernel
    def _lit(s,fw:ti.f32,am:ti.f32,un:ti.f32,gx:ti.f32,gy:ti.f32,Tv:ti.f32,ac:ti.f32):
        """第二遍：光照。星光在尘埃里一路减弱（沿着朝向光源的方向走一遍），所以墙的一面是亮的、背后拖着影子；
        紫外光在最外一层就被吃掉，那层皮就是发红的电离前沿；从后往前叠：远处的星光和气体、中层尘墙、前景暗帘"""
        px=fw/s.W; wd=s.wd[None]
        for y,x in s.im:
            Y,X=y+s.mg,x+s.mg; P=s.wld(v2((x+.5)/s.W-.5,(s.H/2-y-.5)/s.W)*fw); F1=s.f1[Y,X]; F2=s.f2[Y,X]; F3=s.f3[Y,X]; F4=s.f4[Y,X]; c1,c2,r2,r3=F3[0],F3[1],F3[2],F3[3]; r=ti.sqrt((P[0]-gx)**2+(P[1]-gy)**2)/3261.56
            G=v4(0.,0.,0.,0.); Q=v2(0.,0.); u=(x+.5)/s.W*s.Lw-.5; v=(y+.5)/s.H*s.Lh-.5; a=ti.floor(u); b=ti.floor(v)
            for j,i in ti.static(ti.ndrange(2,2)): I=ti.max(ti.min(ti.cast(a,ti.i32)+i,s.Lw-1),0); J=ti.max(ti.min(ti.cast(b,ti.i32)+j,s.Lh-1),0); g=((u-a) if i else 1-(u-a))*((v-b) if j else 1-(v-b)); G+=s.lg[J,I]*g; Q+=s.lr[J,I]*g
            Ii=G[2]; dn=ti.sqrt(G[0]**2+G[1]**2)+1e-6; coh=dn/(Ii+1e-6); dx,dy=G[0]/dn,-G[1]/dn; Re=ti.max(Q[1],1.); tm_=ti.min(ti.max(Q[0]/px*.94,2.),.20*s.W); I0=ti.pow(Ii,1.35)/(1+.45*Ii)
            xc,yc=X+.5,Y+.5; ta=0.; t=1.
            for k in range(20): # 每一步取样的宽度与步长相当，首尾相接：画面缩小时尘墙从这一步滑到下一步，影子不会一深一浅
                st=.31*t+1.1; t+=st*.5; g=sat((tm_-t)/st+.5)
                if g<=0.: break
                ta+=g*st*ti.max(s.pyr(xc+dx*t,yc+dy*t,ti.log(ti.max(st*1.15,1.))*1.4427)[0]-.75,0.); t+=st*.5      # 稀薄的底子不算遮挡，只有成形的尘墙投影
            ta*=px/Re; A=.72*ti.exp(-13.*ta)+.28*ti.exp(-2.6*ta); Au=ti.exp(-17.*ta)
            hx=(s.pyr(xc+1.6,yc,.6)[0]-s.pyr(xc-1.6,yc,.6)[0])/3.2+.8*(s.pyr(xc+6.,yc,2.2)[0]-s.pyr(xc-6.,yc,2.2)[0])/12.; hy=(s.pyr(xc,yc+1.6,.6)[0]-s.pyr(xc,yc-1.6,.6)[0])/3.2+.8*(s.pyr(xc,yc+6.,2.2)[0]-s.pyr(xc,yc-6.,2.2)[0])/12.
            hs=ti.min(.15*Re/px,24.); sl=v2(-hx*hs,-hy*hs); N=v3(sl[0],sl[1],1.).normalized(); lam=ti.max(N[0]*dx*.86+N[1]*dy*.86+N[2]*.40,0.)
            rho=F1[0]; tau=rho; warm=F2[0]; blue=F2[1]; gas=F1[2]; tl=F1[3]; Tm=v3(ti.exp(-.70*tau),ti.exp(-1.12*tau),ti.exp(-1.75*tau)); K=mix(.13,.02,am); body=1-ti.exp(-1.25*rho)
            tg=ti.exp(-r/5.5); wc=v3(1.16,.80,.44)*tg+v3(.92,.86,.86)*(1-tg); wc=mix(wc,v3(1.06,.83,.60)*ti.exp((1.1*F4[0]+.35*c1)*(1-.85*wd)-.25-.5*F4[3]),am)     # 近处的弥散星光以红巨星为主，偏暖；成片成团，不是一层匀雾
            # 最远一层：分辨不出单颗的星光、弥漫气体、空腔里的电离气体（里面青，外面玫红）
            hz=ss(.0,1.1,F4[0]); tf=sat(tl/(gas+1e-3)); c4=s.f5[Y,X]; gt=ti.exp(.80*c2+.35*c1+.95*c4)*(.24+.62*r2+1.75*r3*r3)
            col=warm*un*wc*1.02+blue*mix(1.,.40,1-un)*v3(.46,.70,1.16)*mix(1.,.8,am)
            cg=mix(mix(v3(.96,.245,.235),v3(1.06,.42,.24),ss(.25,.75,r2+.3*c1)),v3(.36,.62,.66),ss(.25,1.,tf)*.80)
            gl=gas/(1.+.30*gas*am); col+=gl*mix(1.,gt,am)*mix(v3(1.25,.24,.46),cg,am)+F2[2]*(.35+.8*r2)*v3(.34,.60,1.12)+hz*v3(.034,.0105,.0125)*am*(.35+1.1*r2)*(1-.6*wd)+ss(.1,1.,c2+.6*c1)*(.2+1.2*r3*r2)*v3(.006,.013,.021)*am
            # 中层：尘埃挡光、受光、边上一层发亮的皮
            sc=body*A*I0*(.10+1.45*lam)*mix(.45,1.,coh); sk=body*Au*I0*(.35+.9*lam)*(1-ti.exp(-2.5*gas))*mix(.4,1.,coh)
            fg=gl*ti.max(.07+.30*r3*r3+.10*c2,0.)*am      # 一部分气体在尘墙前面，所以墙的边有的锐利、有的化开
            col=col*(v3(K,K,K)+(1-K)*Tm)+fg*cg+(sc*v3(.270,.160,.090)+sk*mix(v3(1.42,.70,.36),v3(1.30,1.05,.74),ss(.4,1.,tf)))*am+body*am*(v3(.0062,.0052,.0060)*(1.+5.*ti.min(blue,.4))*(.5+.9*lam)+v3(.0035,.0042,.0065)*ss(-.3,.6,c1))
            # 前景：几乎只有剪影，薄处透光；背后的亮处把它的边照成琥珀色
            rf=F1[1]; T2=v3(ti.exp(-.75*rf),ti.exp(-1.10*rf),ti.exp(-1.55*rf)); eg=T2[1]*(1-T2[1])*4.; col=col*T2+eg*(I0*.030+gas*.10)*v3(1.05,.58,.30)*am+(1-T2[1])*v3(.0022,.0020,.0026)*am
            R0=P.norm()+14.*F4[1]; cen=(1.-ss(60.,170.,R0))*(1.-ss(1200.,2400.,fw))
            if fw<2500.: # 离太阳一百多光年以内，就是“邻近恒星”那一段的气体，同一个函数接着画
                p=P/10.57; a_=px/10.57; g=v2(fbm2l(p*.16+v2(Tv*.004,0.),301,a_*.16,5,.55),fbm2l(p*.16+v2(4.1,1.7),302,a_*.16,5,.55)); n=.5+.5*fbm2l(p*.21+g*.9,303,a_*.21,8,.55); f=ridge2l(p*.33+g*.8,305,a_*.33,7,.56); d=ss(.40,.95,n)*(.35+1.1*f); e=ss(.55,1.05,.5+.5*fbm2l(p*.13+g*.5+v2(9.,3.),307,a_*.13,6,.5))*(.4+.9*f)
                col=col*(1-.93*cen)+(v3(.052,.030,.021)*d+v3(.014,.020,.034)*e)/1.35*cen
            s.im[y,x]=col*1.35+v3(.0012,.0015,.0028)
    @ti.kernel
    def _thru(s,fw:ti.f32,am:ti.f32,ac:ti.f32):
        """恒星要用的：尘埃的透过率和恒星的疏密。连画面四周的余量一起算，画外的亮星照样取得到自己那一处的值，星芒先进画面时才不会忽明忽暗"""
        px=fw/s.W; wd=s.wd[None]
        for y,x in s.tr:
            P=s.wld(v2((x-s.mg+.5)/s.W-.5,(s.H/2-(y-s.mg)-.5)/s.W)*fw); F1=s.f1[y,x]; F2=s.f2[y,x]; F4=s.f4[y,x]; c1=s.f3[y,x][0]; tau=F1[0]; rf=F1[1]; warm=F2[0]; blue=F2[1]; dens=1.
            if fw<2500.: q2=v2(P[0],P[1]*1.45).norm()+7.*F4[2]; dens=mix(ss(42.,72.,q2),1.,1-ac)
            s.tr[y,x]=v4(ti.exp(-.70*tau-.75*rf),ti.exp(-1.12*tau-1.10*rf),ti.exp(-1.75*tau-1.55*rf),(mix(.55,.10+.45*wd,am)+ti.min(warm*2.2+blue*2.2,1.8)*mix(1.,mix(.25+1.5*ss(-.55,.75,F4[0]+.5*c1),1.,wd),am)+.30*am*(1-wd)*ss(-.3,.9,F4[0]))*dens)
    def draw(s,w,T,stars=1.,gain=1.,TN=181.):
        """w：画面宽（米）；T：全片秒数，管转动；TN：脚本自己的钟，只管近处气体的翻动。返回线性光"""
        s.place(T); W,H,K=s.W,s.H,s.K; fw=w/LY; fk=fw/KPC; g=smx(np.log(3.0e20),np.log(5.0e20),np.log(w))
        if g>0 and s.big is None: import galaxy; s.big=galaxy.make(s.ctx,s.ctx.film.key['galaxy'])
        if g>=1: return s.big.paint(T,w)*gain
        am=1-smx(np.log(1.6e20),np.log(4.6e20),np.log(w)); un=.03+.97*smx(np.log(300),np.log(72000),np.log(fw))**2.1; q=s.base(fw); X,Y,pb,nw,nh=s.qg
        # 发光区：比几个像素大的，由着色器画成被星团吹空、四壁受光的空腔；更小的只是一团柔光。两种画法按像素大小渐渐交接，总亮度一样
        G=s.reg; sc=W/fw; gx,gy=s.scr(G[:,0],G[:,1]); X_=gx*sc; Y_=gy*sc; Rp=G[:,2]*sc; wt=lens.sm(5.*K,15.*K,Rp)*am; near=(np.abs(X_)<s.BW/2+3.4*Rp)&(np.abs(Y_)<s.BH/2+3.4*Rp); I=np.where(near&(wt>0))[0]
        if len(I)>s.NR: I=I[np.argsort(-wt[I]*Rp[I],kind='stable')[:s.NR]]
        ga=np.zeros((s.NR,4),np.float32); gb=ga.copy(); n=len(I); ga[:n]=G[I,:4]; gb[:n]=np.stack([np.where(G[I,4]>.5,2.,lens.sm(30.*K,170.*K,Rp[I])),G[I,5],wt[I],G[I,6]],-1); s.rg.from_numpy(ga); s.rh.from_numpy(gb)
        l=np.zeros((s.lh,s.lw,3),np.float32); k3=s.lw/s.BW; J=np.where(near&(wt<1))[0]; sg=np.maximum(Rp[J]/1.35*k3,.55*K); a=G[J,3]*(1-wt[J])*2*np.pi*sg**2; lens._stars(l,((X_[J]+s.BW/2)*k3).astype(np.float32),((s.BH/2-Y_[J])*k3).astype(np.float32),(a[:,None]*np.eye(3,dtype=np.float32)[G[J,4].astype(int)]).astype(np.float32),sg.astype(np.float32)); s.l.from_numpy(l[...,:2])
        lg,lr=_lights(np.c_[gx,gy,G[:,2:]].astype(np.float32),fw,H/W,s.Lw,s.Lh); s.lg.from_numpy(lg); s.lr.from_numpy(lr)
        ac=1-smx(np.log(1.2e18),np.log(6e18),np.log(w)); s.wd[None]=smx(np.log(1700.),np.log(7000.),np.log(fw)); s._rho(fw,s.qw*KPC,nw,nh,am,*GC,n); D=s.f1.to_numpy()[...,:2]; z=[D]
        for h_,w_ in s.pz[1:]: z.append(cv2.resize(z[-1],(w_,h_),interpolation=cv2.INTER_AREA))
        s.py.from_numpy(np.concatenate([q_.reshape(-1,2) for q_ in z])); s._lit(fw,am,un,*GC,TN-176.,ac); s._thru(fw,am,ac); o=s.im.to_numpy(); tb=s.tr.to_numpy(); tr=tb[s.mg:s.mg+H,s.mg:s.mg+W]; tb=lens.blur(tb,1.6*max(K,.6)); ts=lambda X,Y:_pick(tb,X+s.mg,Y+s.mg)      # 给恒星取值：先抹平一两个像素再插值，尘带边上的星才不会一格亮一格暗
        pw=smx(np.log(6e19),np.log(2.6e20),np.log(w))
        if stars>0:
            st=1-smx(np.log(1.4e20),np.log(3.6e20),np.log(w)); nr=1-smx(np.log(1500),np.log(9000),np.log(fw))
            if st>0: o=starfield(o,fw,ts,seed=7,gain=stars*st*smx(np.log(1.0e18),np.log(1.7e18),np.log(w))*(1.6+.9*nr+1.3*(1-smx(np.log(250.),np.log(1100.),np.log(fw)))),K=K,dens=14,smax=.75+.55*nr,blue=.7,front=.12,view=s)
            s.clusters(o,fw,K,ts,stars)
            if ac>0: s.near=s.near or Near(s.ctx.cache); s.near.draw(o,w,K,ac*stars,s.scr)
        if pw>0: # 分辨不出单颗恒星以后，换成随盘转动的恒星颗粒
            Gx,Gy=lens.grid(W,H,fk,*(-s.G/KPC)); m=lambda a:cv2.warpAffine(a,np.float32([[pb*fk/W,0,(nw-1)/2-pb*fk/W*(W-1)/2],[0,pb*fk/W,(nh-1)/2-pb*fk/W*(H-1)/2]]),(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); Q={k:m(q[k].astype(np.float32)) for k in ('warm','lagd','r')}; O,yd=s.g.grains(TM,Gx,Gy,W/fk,K,Q); tg=np.exp(-Q['r']/5.5)[...,None]; wc=C(1.16,.80,.44)*tg+C(.92,.86,.86)*(1-tg); e=.13+.87*tr[...,:3]
            o+=pw*1.35*(((np.minimum(O,Q['warm']*9+.02)-Q['warm'])*.30)[...,None]*wc+((np.minimum(yd,12)-Q['lagd'])*.68)[...,None]*C(.42,.70,1.32))*e; o=np.maximum(o,0)
        e=am*smx(np.log(1.2e19),np.log(5e19),np.log(w))
        if e>0: # 边缘的景深：越靠画面四角，焦点越浅
            u=np.hypot(*np.meshgrid((np.arange(W)+.5)/W*2-1,((np.arange(H)+.5)/H*2-1)*.72)); m=(lens.sm(.80,1.24,u)*e)[...,None]; o=o*(1-m)+lens.blur(o,2.*K)*m
        b=np.minimum(o,6); o=o+lens.blur(b,9*K)*.07+lens.blur(b,45*K)*.06
        if g>0: o=o*(1-g)+s.big.paint(T,w)*g
        return o*gain
    def clusters(s,o,fw,K,ts,gain):
        """星团：远看是一粒光，近看散成几十颗星，总光量不变"""
        W,H=s.W,s.H; p=W/fw; L=s.L[0]; x=np.concatenate([(L[0]+GCK[0]*0-(-GCK[0]))*KPC,s.neb[:,0],s.rf[:,0],s.nb[:,0]]); y=np.concatenate([(L[1]+GCK[1])*KPC,s.neb[:,1],s.rf[:,1],s.nb[:,1]]); f=np.concatenate([L[2]*L[3],s.neb[:,3]*4.,s.rf[:,3]*.8,s.nb[:,3]*1.6]); x,y=s.scr(x,y); sd=np.concatenate([L[4]*9973,np.arange(len(s.neb)+len(s.rf)+len(s.nb))*7.3])
        X=x*p+W/2; Y=H/2-y*p; m=(X>-W*.1)&(X<W*1.1)&(Y>-H*.15)&(Y<H*1.15); X,Y,f,sd=X[m],Y[m],f[m],sd[m]
        if not len(X): return
        fx=f*K*K*(p*KPC/42.67/K)**1.2*gain; rc=(5.5+4.*np.modf(sd)[0])*np.minimum(f,20)**.22*p; k=np.clip((rc/K-1.2)/2.5,0,1); c=C(.72,.90,1.25)*1.35; e=.13+.87*ts(X,Y)[:,:3]**.6; v=(fx*(1-k))[:,None]*c*e
        for a,b in ((.26,.55),(.22,1.5),(.35,5.)): lens.stars(o,X,Y,v*a,b*K)
        i=np.where(k>0)[0]
        if len(i):
            z=s.cz[(sd[i]*17).astype(int)%64]; w=z[...,2]/z[...,2].sum(1,keepdims=True); sx=(X[i,None]+z[...,0]*rc[i,None]).ravel(); sy=(Y[i,None]+z[...,1]*rc[i,None]).ravel(); fl=np.minimum((fx[i]*k[i])[:,None]*w*.7,90*K*K).ravel(); hot=bbody(np.interp(z[...,3].ravel(),[0,.06,.10,1],[3500,4200,9000,26000])); cc=hot*np.repeat(e[i],z.shape[1],0); lens.stars(o,sx,sy,cc*(fl*.6)[:,None],.62*max(K,.6)); lens.stars(o,sx,sy,cc*(fl*.35)[:,None],2.2*K); lens.stars(o,sx,sy,cc*(fl*.30)[:,None],8*K)
    def main(s,w,T,TN=181.): return s.draw(w,T,TN=TN)
class Near:
    """太阳周围一百光年的恒星：与 nearstars.py 是同一份星表、同样的亮度，所以那一段的星空直接留在画面中央继续缩小"""
    def __init__(s,cache):
        import neighbours; s.when=neighbours.when; X,V,M,T,n=neighbours.load(cache); s.X=np.vstack([X,[0,0]]); s.V=np.vstack([V,[0,0]]); s.c=bbody(np.append(T,5772.)); s.f=np.append(np.minimum(10**(-.4*(M-4.83)*.92),190.)*np.where(np.arange(len(M))<n,1.,.55),1.)
        q=np.hypot(s.X[:,0],s.X[:,1]*1.45); s.f*=1-lens.sm(44.,74.,q)
    def draw(s,o,w,K,a,scr):
        H,W=o.shape[:2]; u=W*LY/w; gain=K*K*9*(1.6e17/w)**.22*(1e18/max(w,1e18))**1.7; hi=4.*(max(w,2e17)/2e17)**1.2; yr=s.when(w); X,Y=scr(s.X[:,0]+s.V[:,0]*yr,s.X[:,1]+s.V[:,1]*yr); X=X*u+W/2; Y=H/2-Y*u; f=s.f*a; v=(f>2e-3)&(X>-40)&(X<W+40)&(Y>-40)&(Y<H+40); X,Y,c,F=X[v],Y[v],s.c[v],f[v]; f=F*gain
        for e,sg in ((1.05,.72*max(K,.6)),(.26,np.clip(2.2*K*F**.16,1.,9*K)),(.20,np.clip(7*K*F**.20,1.,34*K))): lens.stars(o,X,Y,c*(f*e)[:,None],sg)
        b=np.where(F>hi)[0]
        if len(b): lens.spikes(o,X[b],Y[b],c[b]*(f[b]*.034/K)[:,None],np.clip(W*.0075*(F[b]/6.)**.42*1.2,2,W*.030)*lens.sm(hi,2.3*hi,F[b]),.85*max(K,.6))
@njit(parallel=True,fastmath=True,cache=True)
def _lights(G,fw,ar,Lw,Lh):
    """粗网格上的光场：每处的光朝哪边来、有多强、离光源多远、光源的空腔多大。各个星团按 1/距离² 加权，连续变化"""
    a=np.zeros((Lh,Lw,4),np.float32); b=np.zeros((Lh,Lw,2),np.float32); m=np.empty(len(G),np.bool_)
    for i in range(len(G)): m[i]=abs(G[i,0])<fw*.5+7*G[i,2] and abs(G[i,1])<fw*ar*.5+7*G[i,2]
    I=np.nonzero(m)[0]
    for y in prange(Lh):
        for x in range(Lw):
            X=((x+.5)/Lw-.5)*fw; Y=(.5-(y+.5)/Lh)*fw*ar; sx=sy=t=sd=sr=0.
            for i in I:
                R=G[i,2]; u=G[i,0]-X; v=G[i,1]-Y; d2=u*u+v*v
                if d2>49*R*R: continue
                q=1-d2/(49*R*R); w=G[i,3]*q*q/(.16+d2/(R*R)); d=np.sqrt(d2); e=w/np.sqrt(d2+.02*R*R); sx+=u*e; sy+=v*e; t+=w; sd+=w*d; sr+=w*R
            a[y,x,0]=sx; a[y,x,1]=sy; a[y,x,2]=t; b[y,x,0]=sd/(t+1e-9); b[y,x,1]=sr/(t+1e-9)
    return a,b
@njit(fastmath=True,cache=True)
def _cells(fw,ar,k,seed,n,out,cx,cy):
    """第 k 层：格子边长 2^k，每格 n 颗星；位置、光度、色温都由格子编号散列决定"""
    c=2.**k; i0=int(np.floor((cx-fw/2)/c)); i1=int(np.floor((cx+fw/2)/c)); j0=int(np.floor((cy-fw*ar/2)/c)); j1=int(np.floor((cy+fw*ar/2)/c)); q=0
    for j in range(j0,j1+1):
        for i in range(i0,i1+1):
            h=np.uint32(((i*73856093)^(j*19349663)^((k+64)*83492791)^(seed*2654435761))&0xffffffff)
            for m in range(n):
                v=[0.]*5
                for a in range(5):
                    h=np.uint32((h^(h>>np.uint32(16)))*np.uint32(0x45d9f3b)); h=np.uint32((h^(h>>np.uint32(16)))*np.uint32(0x45d9f3b)); h=np.uint32(h^(h>>np.uint32(16))); h=np.uint32(h+np.uint32(0x9e3779b9)); v[a]=(h&np.uint32(0xffffff))/16777216.
                if q<out.shape[0]:
                    out[q,0]=(i+v[0])*c; out[q,1]=(j+v[1])*c; out[q,2]=v[2]; out[q,3]=v[3]; out[q,4]=v[4]; q+=1
    return q
_buf=np.zeros((400000,5),np.float64)
TC=np.array([3000.,3400.,3900.,4500.,5300.,6200.,7600.,9500.,13000.,20000.]); CC=bbody(TC)
def _hash01(b): return np.modf(b[:,2]*7919.13+b[:,3]*331.7)[0]
def _pick(a,X,Y): # 双线性取值，画外夹住
    return cv2.remap(a,np.asarray(X,np.float32)[:,None]-.5,np.asarray(Y,np.float32)[:,None]-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] if len(X)<32000 else np.concatenate([_pick(a,X[i:i+30000],Y[i:i+30000]) for i in range(0,len(X),30000)])
def starfield(o,fw,ts=None,seed=1,gain=1.,K=1.,near=0.,cx=0.,cy=0.,dens=4,spk=True,blue=.5,lo=-7.6,front=.45,smax=1.,view=None):
    """分层星场。fw 与 cx、cy 同单位；ts(X,Y) 给出该处的尘埃透过率和恒星面密度。front：在尘埃前面的恒星比例。
    间距比画面宽三十倍的层也照样取：那里的星本来就在画面外，拉远时才会从边缘进来，不会整层忽然出现"""
    H,W=o.shape[:2]; bw,ba=fw,H/W; scr=lambda x,y:(x-cx,y-cy)
    if view: # 天空转过了一个角度：取能盖住整个画面的一块
        scr=view.scr; cx,cy=rot(-view.O[0],-view.O[1],-view.th); c_,s_=abs(np.cos(view.th)),abs(np.sin(view.th)); bw=fw*(c_+s_*H/W); ba=fw*(s_+c_*H/W)/bw
    L=np.log2(fw); BX=[];BY=[];BC=[];BF=[]
    for k in range(int(np.floor(L+lo)),int(np.ceil(L))+6):
        e=k-L; n=_cells(bw,ba,k,seed,dens,_buf,cx,cy); b=_buf[:n]
        if n==0: continue
        fade=float(np.clip((e-lo)/1.4,0,1)); f=2.**(1.62*min(e,-.6))*fade*np.minimum(.16*b[:,2]**-1.22,30.)*48   # 间距越大的一层越亮；层内再按幂律拉开，最亮的比最暗的亮几百倍，免得满天都是一样大的点
        X,Y=scr(b[:,0],b[:,1]); X=X/fw*W+W/2; Y=H/2-Y/fw*W; ci=np.clip(1.+(b[:,3]**(1.05-.5*blue))*9,0,9.99).astype(int); c=CC[ci]*.86+.14
        if ts is not None:
            t=np.clip(ts(X,Y),0,None); bb=lens.sm(1.2,7.,.16*b[:,2]**-1.22)[:,None]; t[:,:3]+=(1-t[:,:3])*bb*.55; fr=(b[:,4]<front)[:,None]; c=np.where(fr,c*(.55+.45*t[:,:3]),c*t[:,:3]); u=_hash01(b); q_=np.clip(t[:,3],0,2.2); a_=lens.sm(-.06,.24,q_*1.05-u); f=f*(.35+.65*q_)*(a_+(1-a_)*.6*bb[:,0])     # 疏密跟着盘面走：星云状的星集里挤满，暗处真的空。最亮的那些星不挑地方，尘埃也只压暗它们一半：它们多半离得近
        f=f*gain; v=f>1e-3; X,Y,c,f=X[v],Y[v],c[v],f[v]; s=.62*max(K,.6); lens.stars(o,X,Y,c*(f*K*K)[:,None],s)
        q=f>1.5; g=lens.sm(1.5,2.9,f[q])     # 亮星的光晕随亮度渐显渐隐
        if q.any(): lens.stars(o,X[q],Y[q],c[q]*(f[q]*g*.40*K*K)[:,None],np.clip(1.9*K*(f[q]/5)**.18,.7,5*K)); lens.stars(o,X[q],Y[q],c[q]*(f[q]*g*.16*K*K)[:,None],np.clip(6*K*(f[q]/5)**.2,1.5,22*K))
        BX.append(X);BY.append(Y);BC.append(c);BF.append(f)
    if spk:
        X,Y,c,f=np.concatenate(BX),np.concatenate(BY),np.concatenate(BC),np.concatenate(BF); i=np.where(f>17*gain)[0]; g=lens.sm(17.,38.,f[i]/gain)     # 星芒的长短和明暗都随星的亮度连续变化，没有名额，也就不会一帧里忽然消失
        if len(i): lens.spikes(o,X[i],Y[i],c[i]*(f[i]*g*.030)[:,None],np.clip(W*.0055*(f[i]/20/gain)**.5*smax,1.5,W*.03)*(.35+.65*g),.75*max(K,.6))
    return o
