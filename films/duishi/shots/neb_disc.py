"""银河系内的主曝光：从太阳周围一百光年一直拉远到整个银盘，画面中心始终是太阳，银心在真实方向上。
大尺度的旋臂、尘埃、星光与电离氢区就是“银河”一段的那个盘面（gal_disc.py，同一份动力学模拟、同一时刻、同一套花纹），所以拉远途中没有任何换图；
模拟分辨不出的细节由带细节限制的湍流往下补：细丝比像素还细时自己收敛到平均值。近处的分子云（金牛、英仙、蛇夫……）与星云（猎户、北美洲、玫瑰……）放在真实坐标上。
恒星场是分层的：每一层恒星的间距是上一层的两倍，拉远时暗星融进弥散光，亮星留下。"""
import numpy as np, cv2, taichi as ti
from numba import njit, prange
from shortkit import lens; from shortkit.lens import C, bbody
from shortkit.tix import *; from rnoise import *
from gal_disc import Disc as GalDisc
LY=9.4607e15; KPC=3261.56   # 光年/千秒差距
GCK=(6.885,-4.452); GC=(GCK[0]*KPC,GCK[1]*KPC)          # 银心在画面里的位置（千秒差距；光年。右、上）
def gal(l,d): a=np.radians(l-32.89); return d*np.cos(a),d*np.sin(a)   # 银经、距离 → 画面坐标
POS={'orion':(-1265.,86.),'taurus':(-335.,287.),'vela':(-593.,-723.),'crab':(-5430.,2928.),'carina':(-1978.,-7234.),'magnetar':(26780.,12125.),'sgrA':GC}
CLOUD=np.array([ # 近处分子云：x, y, 长半轴, 短半轴（光年）, 方位角（度）, 浓度
(-335,287,95,34,150,1.),(-545,745,90,38,118,.9),(332,-275,80,40,30,.9),(284,-387,110,30,125,.7),(-62,-594,90,45,20,.6),(391,-254,60,22,60,.7),(-938,1173,190,60,140,.9),(1413,-104,330,120,20,1.),(278,1141,260,110,165,.8),
(-1265,60,210,75,72,1.25),(-1235,235,150,80,95,1.1),(-1784,-2285,330,130,40,1.),(-2635,-39,240,95,110,.9),(980,760,260,60,35,.6),(-820,-420,240,50,60,.55),(620,-980,300,70,10,.6),(1900,900,420,130,65,.8),(-1700,900,320,90,15,.6)],np.float32)
# 近处的电离氢区：银经、距离（光年）、半径（光年）、亮度；位置与大小取自观测
HII=[(209.0,1270,17,2.6),(205.5,1300,55,.35),(195.1,1300,60,.30),(160.6,1400,42,.55),(85.0,2590,66,.75),(78.2,3700,60,.60),(99.3,2850,46,.60),(110.2,2740,22,.6),(203.0,2350,22,.9),(206.3,5000,60,1.0),(6.0,4100,50,1.4),(7.0,4300,20,1.2),(17.0,5700,34,1.4),(15.1,5500,22,2.0),(287.6,7500,120,1.8),(134.7,7500,90,.9),(137.5,7500,72,.8),(80.5,4600,120,.55),(353.0,5500,46,1.5),(351.2,5500,38,1.3),(267.,2300,26,.7),(291.6,8900,40,1.),(173.5,5600,30,.8),(192.5,6500,34,.8)]
REF=[(166.6,444,11,1.5),(353.0,430,17,1.0),(300.,520,14,.55),(158.3,1000,16,.8),(206.5,1310,18,.7),(104.,1400,20,.6),(28.,900,18,.5),(230.,1000,24,.45),(65.,700,15,.5),(330.,780,20,.5)]   # 反射星云：昴星团、蛇夫座 ρ、变色龙、英仙……
TM=600.   # 用动力学模拟里的哪一刻（百万年）；“银河”一段从同一刻开始转
WB=3.2   # 底图的最小范围（千秒差距）：比它窄的画面共用同一张底图
def smx(a,b,x): return float(lens.sm(a,b,x))
@ti.data_oriented
class Disc:
    def __init__(s,ctx,ss=1):
        s.ctx=ctx; s.W,s.H,s.K=ctx.W,ctx.H,ctx.K; s.g=GalDisc(ctx.cache/'gal_movie.npz'); s.big=s.near=None; s.q=None; s.qw=0.; s.im=ti.Vector.field(3,ti.f32,(s.H,s.W)); s.tr=ti.Vector.field(4,ti.f32,(s.H,s.W)); s.cl=field(CLOUD.reshape(-1,6))
        s.bh,s.bw=int(s.H*1.25)+4,int(s.W*1.25)+4; s.b=ti.Vector.field(4,ti.f32,(s.bh,s.bw)); s.lh,s.lw=s.H//3+1,s.W//3+1; s.l=ti.Vector.field(2,ti.f32,(s.lh,s.lw)); r=np.random.default_rng(8)
        s.neb=np.array([(*gal(l,d),R*.55,A) for l,d,R,A in HII],np.float32); s.rf=np.array([(*gal(l,d),R*.6,A) for l,d,R,A in REF],np.float32); s.cz=np.stack([r.normal(0,1,(64,90)),r.normal(0,1,(64,90)),np.minimum(r.pareto(1.35,(64,90))+.15,40),r.random((64,90))],-1)
    def base(s,fw):
        """底图：gal_disc 的连续场，范围比画面大四分之一；画面窄于 WB 时固定不动，只算一次"""
        fk=fw/KPC; B=max(WB,1.25*fk); nw=int(s.W*np.clip(.55+.70*smx(np.log(3.),np.log(9.),np.log(fk)),0,1.25)); nh=int(nw*9/16)
        if s.q is None or abs(B-s.qw)>1e-6:
            X,Y=lens.grid(nw,nh,B,-GCK[0],-GCK[1]); px=nw/B; q=s.g.base(TM,X,Y,px,nw/1920); q['ha']=(.035*q['sf']*q['clump']*q['fine']*np.exp(-q['r']/12)).astype(np.float32); s.L=s.g.lit(TM,X,Y,px,q); s.q=q; s.qw=B; s.qg=(X,Y,px,nw,nh); a=np.zeros((s.bh,s.bw,4),np.float32); a[:nh,:nw]=np.stack([np.log(np.maximum(q['tau'],1e-3)),q['warm'],q['blue']+q['lagd']*.68,q['ha']],-1); s.b.from_numpy(a)
        return s.q
    @ti.func
    def smp(s,u,v,nw,nh): # 三次卷积取样
        x=u*nw-.5; y=v*nh-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); o=v4(0.,0.,0.,0.)
        wx=v4(((-.5*a+1.)*a-.5)*a,((1.5*a-2.5)*a)*a+1.,((-1.5*a+2.)*a+.5)*a,((.5*a-.5)*a)*a); wy=v4(((-.5*b+1.)*b-.5)*b,((1.5*b-2.5)*b)*b+1.,((-1.5*b+2.)*b+.5)*b,((.5*b-.5)*b)*b)
        for n in range(4):
            for m in range(4): o+=s.b[ti.max(ti.min(J+n-1,nh-1),0),ti.max(ti.min(I+m-1,nw-1),0)]*wx[m]*wy[n]
        return o
    @ti.kernel
    def _d(s,fw:ti.f32,B:ti.f32,nw:ti.i32,nh:ti.i32,am:ti.f32,un:ti.f32,gx:ti.f32,gy:ti.f32,Tv:ti.f32,ac:ti.f32):
        px=fw/s.W
        for y,x in s.im:
            P=v2((x+.5)/s.W-.5,(s.H/2-y-.5)/s.W)*fw; l=tex2c(s.l,(x+.5)/s.W,(y+.5)/s.H)
            w0=v2(fbm2l(P/420.+v2(3.1,.2),41,px/420.,9,.55),fbm2l(P/420.+v2(.7,5.3),43,px/420.,9,.55)); w1=v2(fbm2l(P/96.+w0*.6+v2(1.7,2.9),45,px/96.,8,.55),fbm2l(P/96.+w0*.6+v2(6.2,.4),47,px/96.,8,.55))
            q=P+(w0*42.+w1*8.)*am; ta=v2(q[0]*.543+q[1]*.840,q[1]*.543-q[0]*.840); qa=v2(ta[0]*.52,ta[1]); b=s.smp(q[0]/B+.5,.5-q[1]/B*(ti.cast(nw,ti.f32)/nh),nw,nh); r=ti.sqrt((P[0]-gx)**2+(P[1]-gy)**2)/3261.56; tb=ti.exp(b[0]); warm=ti.max(b[1],0.); blue=ti.max(b[2],0.); ha=ti.max(b[3],0.)+l[0]; rf=l[1]
            # 往下补的细节：三级脊线加对数正态的起伏，密处抽成细丝，疏处透亮
            r1=ridge2l(qa/250.+w0*.45,51,px/250.,10,.60); r2=ridge2l(qa/82.+w0*.4+w1*.22,53,px/82.,9,.60); r3=ridge2l(q/25.+w1*.45,55,px/25.,8,.58); c1=fbm2l(qa/310.+w0*.4,57,px/310.,10,.58); c2=fbm2l(q/52.+w1*.35,59,px/52.,8,.58)
            D=ti.exp(1.9*c1+.5*c2)*(.03+1.9*ti.pow(r1,2.)+1.9*ti.pow(r2,2.)*(.12+r1)+.8*ti.pow(r3,1.8)*(.05+r2))*1.45
            c=0.
            for i in range(s.cl.shape[0]): # 近处的分子云
                o=v2(s.cl[i,0],s.cl[i,1]); e=rot2(P+w1*26.+w0*46.-o,-s.cl[i,4]*.0174533); c=ti.max(c,s.cl[i,5]*ti.exp(-((e[0]/s.cl[i,2])**2+(e[1]/s.cl[i,3])**2)*.8))
            loc=c*(.10+1.9*ti.pow(r2,1.5)+1.5*ti.pow(r3,1.5)*(.3+r2))*1.7; bub=ss(120.,620.,P.norm()+90.*w0[0]*2.)   # 太阳在本地泡里，四周一两百光年几乎没有尘埃
            tau=tb*mix(1.,D,am)*mix(.10,1.,bub)+loc
            Tr=v3(ti.exp(-.70*tau),ti.exp(-1.12*tau),ti.exp(-1.75*tau)); Tb=v3(ti.exp(-.62*tau),ti.exp(-1.05*tau),ti.exp(-1.6*tau)); Th=v3(ti.exp(-.35*tau),ti.exp(-.5*tau),ti.exp(-.6*tau)); F=.13; tg=ti.exp(-r/5.5); wc=v3(1.16,.80,.44)*tg+v3(.92,.86,.86)*(1-tg)
            wis=mix(1.,ti.exp(.9*c2+.5*c1)*(.22+1.35*ti.pow(r2,1.4)+.7*ti.pow(r3,1.4)),am)
            # 电离氢区：里面偏青白，外缘是红色的电离前沿，前景的尘埃在上面留下剪影
            lv=ti.log(ha+1e-5)/2.303+.42*c2+.30*c1; rim=ti.exp(-((lv+.95)/.13)**2)*.55+ti.exp(-((lv+.42)/.10)**2)*.8; hd=ti.exp(1.0*c2)*(.25+1.6*ti.pow(r3,1.5)+.9*ti.pow(r2,1.5)); he=ha*mix(1.,hd,am)+rim*am*(.06+.20*ha)*(.3+1.2*r3); cr=ss(-.55,.15,lv)*am
            hc=mix(v3(1.25,.24,.46),mix(v3(1.22,.24,.38),v3(.66,.66,.80),cr),am); si=ss(.25,.9,ti.exp(-((lv+.95)/.30)**2))*am*.4; hc=hc*(1-si)+v3(1.25,.40,.18)*si
            lit=ti.pow(tau/(1.+tau),1.2)*ti.exp(-tau*.22)*(.35+1.3*r2*r2+1.0*r3*r3)*am      # 尘埃自己被星光照亮
            col=warm*un*wc*(v3(F,F,F)+(1-F)*Tr)*1.02+blue*mix(1.,.55,1-un)*wis*v3(.42,.70,1.32)*(F+(1-F)*Tb)+he*hc*(F+(1-F)*Th)+rf*wis*(.25+tau/(1+tau))*v3(.36,.62,1.25)*(.4+.6*Tb)
            col+=lit*(v3(.036,.027,.021)*(1.+6.*ti.min(blue,.4))+v3(.012,.017,.027)*ss(-.3,.6,c1)+v3(.10,.035,.030)*ti.min(ha*2.,1.2))
            hz=ss(.05,1.05,fbm2l(P/520.+w0*.7+v2(8.3,2.1),63,px/520.,9,.56)+.35*fbm2l(P/60.+w1*.4,65,px/60.,7,.56)); col+=hz*(.35+1.1*r2)*(.6+.4*Tb[0])*v3(.050,.017,.017)*am+ss(.0,.9,c2+.6*c1)*(.2+1.2*r3*r2)*v3(.010,.018,.034)*am      # 弥漫的电离气体与星际反照光
            R0=P.norm()+14.*w1[0]; cen=(1.-ss(60.,170.,R0))*(1.-ss(1200.,2400.,fw)); dens=1.
            if fw<2500.: # 离太阳一百多光年以内，就是“邻近恒星”那一段的气体，同一个函数接着画
                p=P/10.57; a=px/10.57; g=v2(fbm2l(p*.16+v2(Tv*.004,0.),301,a*.16,5,.55),fbm2l(p*.16+v2(4.1,1.7),302,a*.16,5,.55)); n=.5+.5*fbm2l(p*.21+g*.9,303,a*.21,8,.55); f=ridge2l(p*.33+g*.8,305,a*.33,7,.56); d=ss(.40,.95,n)*(.35+1.1*f); e=ss(.55,1.05,.5+.5*fbm2l(p*.13+g*.5+v2(9.,3.),307,a*.13,6,.5))*(.4+.9*f)
                col=col*(1-.93*cen)+(v3(.052,.030,.021)*d+v3(.014,.020,.034)*e)/1.35*cen; q2=v2(P[0],P[1]*1.45).norm()+7.*w1[1]; dens=mix(ss(42.,72.,q2),1.,1-ac)
            s.im[y,x]=col*1.35+v3(.0030,.0036,.0062); s.tr[y,x]=v4(Tr[0],Tr[1],Tr[2],(.55+ti.min(warm*2.2+blue*3.,1.6))*dens)
    def draw(s,w,T=0.,stars=1.,gain=1.,TN=181.):
        """w：画面宽（米）；TN：全片时刻，只管近邻恒星的自行。返回线性光"""
        W,H,K=s.W,s.H,s.K; fw=w/LY; fk=fw/KPC; g=smx(np.log(3.0e20),np.log(5.0e20),np.log(w))
        if g>0 and s.big is None: import galaxy; s.big=galaxy.make(s.ctx,s.ctx.film.key['galaxy'])
        if g>=1: return s.big.paint(-9.,w)*gain
        am=1-smx(np.log(1.6e20),np.log(4.6e20),np.log(w)); un=.05+.95*smx(np.log(300),np.log(72000),np.log(fw))**1.45; q=s.base(fw); X,Y,pb,nw,nh=s.qg
        # 电离氢区与反射星云的柔光底（三分之一分辨率），细节由着色器刻出来
        lp=s.lw/fw; L2=s.L[1]; hx,hy=(L2[0]-GCK[0]*-1)*KPC,(L2[1]-GCK[1]*-1)*KPC; sg=np.maximum(.021*L2[2]**.40*KPC,.55*K/3/lp); amp=.16*L2[2]**.42*L2[3]; ext=[]
        l=np.zeros((s.lh,s.lw,3),np.float32); put=lambda x,y,sg,a,ch:lens._stars(l,((x/fw+.5)*s.lw).astype(np.float32),(s.lh/2-y*lp).astype(np.float32),(a*2*np.pi*(sg*lp)**2)[:,None].astype(np.float32)*np.eye(3,dtype=np.float32)[ch],(sg*lp).astype(np.float32))
        put(hx,hy,sg,amp,0); n=s.neb; put(n[:,0],n[:,1],n[:,2],n[:,3]*.62,0); n=s.rf; put(n[:,0],n[:,1],n[:,2],n[:,3]*.30,1); s.l.from_numpy(l[...,:2])
        ac=1-smx(np.log(1.2e18),np.log(6e18),np.log(w)); s._d(fw,s.qw*KPC,nw,nh,am,un,*GC,TN-176.,ac); o=s.im.to_numpy(); tr=s.tr.to_numpy(); pw=smx(np.log(6e19),np.log(2.6e20),np.log(w))
        if stars>0:
            st=1-smx(np.log(1.4e20),np.log(3.6e20),np.log(w)); nr=1-smx(np.log(1500),np.log(9000),np.log(fw))
            if st>0: o=starfield(o,fw,tr,seed=7,gain=stars*st*(1.5+1.1*nr),K=K,dens=14,smax=.55+.35*nr,blue=.7)
            s.clusters(o,fw,K,tr,stars)
            if ac>0: s.near=s.near or Near(s.ctx.cache); s.near.draw(o,w,TN,K,ac*stars)
        if pw>0: # 分辨不出单颗恒星以后，换成随盘转动的恒星颗粒
            Gx,Gy=lens.grid(W,H,fk,-GCK[0],-GCK[1]); m=lambda a:cv2.warpAffine(a,np.float32([[pb*fk/W,0,(nw-1)/2-pb*fk/W*(W-1)/2],[0,pb*fk/W,(nh-1)/2-pb*fk/W*(H-1)/2]]),(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); Q={k:m(q[k].astype(np.float32)) for k in ('warm','lagd','r')}; O,yd=s.g.grains(TM,Gx,Gy,W/fk,K,Q); tg=np.exp(-Q['r']/5.5)[...,None]; wc=C(1.16,.80,.44)*tg+C(.92,.86,.86)*(1-tg); e=.13+.87*tr[...,:3]
            o+=pw*1.35*(((np.minimum(O,Q['warm']*9+.02)-Q['warm'])*.30)[...,None]*wc+((np.minimum(yd,12)-Q['lagd'])*.68)[...,None]*C(.42,.70,1.32))*e; o=np.maximum(o,0)
        e=am*smx(np.log(1.2e19),np.log(5e19),np.log(w))
        if e>0: # 边缘的景深：越靠画面四角，焦点越浅
            u=np.hypot(*np.meshgrid((np.arange(W)+.5)/W*2-1,((np.arange(H)+.5)/H*2-1)*.72)); m=(lens.sm(.80,1.24,u)*e)[...,None]; o=o*(1-m)+lens.blur(o,2.*K)*m
        b=np.minimum(o,6); o=o+lens.blur(b,9*K)*.07+lens.blur(b,45*K)*.06
        if g>0: o=o*(1-g)+s.big.paint(-9.,w)*g
        return o*gain
    def clusters(s,o,fw,K,tr,gain):
        """星团：远看是一粒光，近看散成几十颗星，总光量不变"""
        W,H=s.W,s.H; p=W/fw; L=s.L[0]; x=np.concatenate([(L[0]+GCK[0]*0-(-GCK[0]))*KPC,s.neb[:,0],s.rf[:,0]]); y=np.concatenate([(L[1]+GCK[1])*KPC,s.neb[:,1],s.rf[:,1]]); f=np.concatenate([L[2]*L[3],s.neb[:,3]*4.,s.rf[:,3]*.8]); sd=np.concatenate([L[4]*9973,np.arange(len(s.neb)+len(s.rf))*7.3])
        X=x*p+W/2; Y=H/2-y*p; m=(X>-W*.1)&(X<W*1.1)&(Y>-H*.15)&(Y<H*1.15); X,Y,f,sd=X[m],Y[m],f[m],sd[m]
        if not len(X): return
        fx=f*K*K*(p*KPC/42.67/K)**1.2*gain; rc=(5.5+4.*np.modf(sd)[0])*np.minimum(f,20)**.22*p; k=np.clip((rc/K-1.2)/2.5,0,1); c=C(.72,.90,1.25)*1.35; ij=(np.clip(Y.astype(int),0,H-1),np.clip(X.astype(int),0,W-1)); e=.13+.87*tr[ij][:,:3]**.6; v=(fx*(1-k))[:,None]*c*e
        for a,b in ((.26,.55),(.22,1.5),(.35,5.)): lens.stars(o,X,Y,v*a,b*K)
        i=np.where(k>0)[0]
        if len(i):
            z=s.cz[(sd[i]*17).astype(int)%64]; w=z[...,2]/z[...,2].sum(1,keepdims=True); sx=(X[i,None]+z[...,0]*rc[i,None]).ravel(); sy=(Y[i,None]+z[...,1]*rc[i,None]).ravel(); fl=np.minimum((fx[i]*k[i])[:,None]*w,60*K*K).ravel(); hot=bbody(np.interp(z[...,3].ravel(),[0,.06,.10,1],[3500,4200,9000,26000])); cc=hot*np.repeat(e[i],z.shape[1],0); lens.stars(o,sx,sy,cc*(fl*.6)[:,None],.62*max(K,.6)); lens.stars(o,sx,sy,cc*(fl*.35)[:,None],2.2*K); lens.stars(o,sx,sy,cc*(fl*.30)[:,None],8*K)
    def main(s,w,TN=181.): return s.draw(w,TN=TN)
class Near:
    """太阳周围一百光年的恒星：与 nearstars.py 是同一份星表、同样的亮度，所以那一段的星空直接留在画面中央继续缩小"""
    def __init__(s,cache):
        z=np.load(cache/'star_frame.npz'); r=np.random.default_rng(31); n=26000; L=150.; X=np.stack([r.uniform(-L/2,L/2,n),r.uniform(-L*.32,L*.32,n)],-1); u=r.random(n); M=np.interp(u,[0,.0015,.006,.02,.06,.13,.25,.55,.85,1.],[-1.5,.3,1.8,3.2,4.8,6.4,8.6,11.2,13.6,16.]); T=np.interp(M,[-1.5,.5,2.,3.5,4.8,6.4,8.5,11,16],[9500,9000,7800,6600,5800,4900,3900,3300,2800]); gi=r.random(n)<.004; T=np.where(gi,r.uniform(3800,4900,n),T); M=np.where(gi,r.uniform(-.8,1.6,n),M); k=np.hypot(X[:,0],X[:,1])>1.; V=r.normal(0,1,(n,2))[k]*22e3*3.156e7*1e4/LY
        s.X=np.vstack([z['X'][:,:2],X[k]]); s.V=np.vstack([z['V'][:,:2],V]); s.c=bbody(np.append(z['T'],T[k])); s.f=np.minimum(10**(-.4*(np.append(z['M'],M[k])-4.83)*.74),75.)*np.append(np.ones(len(z['M'])),np.full(k.sum(),.55)); s.X=np.vstack([s.X,[0,0]]); s.V=np.vstack([s.V,[0,0]]); s.f=np.append(s.f,1.); s.c=np.vstack([s.c,bbody(np.array([5772.]))])
        q=np.hypot(s.X[:,0],s.X[:,1]*1.45); s.f*=1-lens.sm(44.,74.,q)
    def draw(s,o,w,T,K,a):
        H,W=o.shape[:2]; u=W*LY/w; gain=K*K*9*(1.6e17/w)**.22*(1e18/max(w,1e18))**1.45; X=(s.X[:,0]+s.V[:,0]*(T-176.))*u+W/2; Y=H/2-(s.X[:,1]+s.V[:,1]*(T-176.))*u; f=s.f*a; v=(f>2e-3)&(X>-40)&(X<W+40)&(Y>-40)&(Y<H+40); X,Y,c,F=X[v],Y[v],s.c[v],f[v]; f=F*gain
        for e,sg in ((.80,.78*max(K,.6)),(.55,np.clip(2.2*K*F**.16,1.,9*K)),(.30,np.clip(7*K*F**.20,1.,34*K))): lens.stars(o,X,Y,c*(f*e)[:,None],sg)
        b=np.where(F>4.)[0]
        if len(b): lens.spikes(o,X[b],Y[b],c[b]*(f[b]*.034/K)[:,None],np.clip(W*.0075*(F[b]/6.)**.42*1.5,2,W*.036)*lens.sm(4.,9.,F[b]),.85*max(K,.6))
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
def starfield(o,fw,tr=None,seed=1,gain=1.,K=1.,near=0.,cx=0.,cy=0.,dens=4,spk=True,blue=.5,lo=-7.6,front=.45,smax=1.):
    """分层星场。fw 与 cx、cy 同单位；tr (H,W,4) 为尘埃透过率和恒星面密度。front：在尘埃前面的恒星比例。
    间距比画面宽三十倍的层也照样取：那里的星本来就在画面外，拉远时才会从边缘进来，不会整层忽然出现"""
    H,W=o.shape[:2]; L=np.log2(fw); BX=[];BY=[];BC=[];BF=[]
    for k in range(int(np.floor(L+lo)),int(np.ceil(L))+6):
        e=k-L; n=_cells(fw,H/W,k,seed,dens,_buf,cx,cy); b=_buf[:n]
        if n==0: continue
        fade=float(np.clip((e-lo)/1.4,0,1)); f=2.**(1.55*min(e,-.6))*fade*np.minimum(.22*b[:,2]**-1.1,6.)*70   # 间距越大的一层越亮
        X=(b[:,0]-cx)/fw*W+W/2; Y=H/2-(b[:,1]-cy)/fw*W; ii=np.clip(Y.astype(int),0,H-1); jj=np.clip(X.astype(int),0,W-1); ci=np.clip(1.+(b[:,3]**(1.05-.5*blue))*9,0,9.99).astype(int); c=CC[ci]*.72+.28
        if tr is not None:
            t=tr[ii,jj]; fr=(b[:,4]<front)[:,None]; c=np.where(fr,c*(.55+.45*t[:,:3]),c*t[:,:3]); f=f*np.clip(t[:,3],0,2.2)**.6
        f=f*gain; v=f>1e-3; X,Y,c,f=X[v],Y[v],c[v],f[v]; s=.62*max(K,.6); lens.stars(o,X,Y,c*(f*K*K)[:,None],s)
        q=f>1.5; g=lens.sm(1.5,2.9,f[q])     # 亮星的光晕随亮度渐显渐隐
        if q.any(): lens.stars(o,X[q],Y[q],c[q]*(f[q]*g*.40*K*K)[:,None],np.clip(1.9*K*(f[q]/5)**.18,.7,5*K)); lens.stars(o,X[q],Y[q],c[q]*(f[q]*g*.16*K*K)[:,None],np.clip(6*K*(f[q]/5)**.2,1.5,22*K))
        BX.append(X);BY.append(Y);BC.append(c);BF.append(f)
    if spk:
        X,Y,c,f=np.concatenate(BX),np.concatenate(BY),np.concatenate(BC),np.concatenate(BF); i=np.where(f>17*gain)[0]; g=lens.sm(17.,38.,f[i]/gain)     # 星芒的长短和明暗都随星的亮度连续变化，没有名额，也就不会一帧里忽然消失
        if len(i): lens.spikes(o,X[i],Y[i],c[i]*(f[i]*g*.030)[:,None],np.clip(W*.0055*(f[i]/20/gain)**.5*smax,1.5,W*.03)*(.35+.65*g),.75*max(K,.6))
    return o
