"""奥尔特云与邻近恒星。
奥尔特云：冰核稀疏到几乎看不见（理论推断，从未被直接看到），太阳退成一颗普通的星。
邻近恒星：约 90 颗按星表的坐标、距离、绝对星等和光谱型放置，按自行移动；其余按太阳附近的恒星密度和光度函数随机补足。
镜头极远，所有恒星到镜头一样远，所以亮度只取决于恒星本身的光度，与地球上看到的亮暗不同。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.lens import C, bbody; from shortkit.stage import Shot
from shortkit.tix import *; from rnoise import *; from solar_main import SolarMain, AU, sm, lsm; from worlds import Bubble; from solar import bubble
LOOK={'oort':{'ev':.3,'contrast':1.20,'sat':1.10},'nearstars':[[0,{'ev':.3,'contrast':1.20,'sat':1.10}],[4,{'ev':.33,'contrast':1.18,'sat':1.10}]]}
SIMS={'solar_table':{'script':'sims/solar_table.py','args':['{cache}/solar_table.npz'],'makes':'solar_table.npz'},'star_frame':{'script':'sims/star_frame.py','args':['{cache}/star_frame.npz'],'makes':'star_frame.npz'}}
LY=9.4607e15; YR=3.156e7; sm_=lens.sm
@ti.data_oriented
class Veil: # 远处分子云最稀薄的边缘：极淡的红褐与蓝灰
    def __init__(s,W,H): s.k=2; s.W,s.H=W//2,H//2; s.im=ti.Vector.field(3,ti.f32,(s.H,s.W))
    @ti.kernel
    def _d(s,w:ti.f32,T:ti.f32):
        for y,x in s.im:
            p=v2((x+.5)/s.W-.5,(s.H/2-y-.5)/s.W)*w; q=v2(fbm2(p*.16+v2(T*.004,0.),301,5,.55),fbm2(p*.16+v2(4.1,1.7),302,5,.55)); n=.5+.5*fbm2(p*.21+q*.9,303,8,.55); f=ridge2(p*.33+q*.8,305,7,.56); d=ss(.40,.95,n)*(.35+1.1*f); e=ss(.55,1.05,.5+.5*fbm2(p*.13+q*.5+v2(9.,3.),307,6,.5))*(.4+.9*f); s.im[y,x]=v3(.052,.030,.021)*d+v3(.014,.020,.034)*e
    def draw(s,W,H,w,T): import cv2; s._d(w,T); return cv2.resize(s.im.to_numpy(),(W,H),interpolation=cv2.INTER_CUBIC)
class Stars(Shot):
    def setup(s):
        lumen.init(); s.m=SolarMain(s.ctx); s.b=Bubble(s.W//2,s.H//2,s.m.tab); z=np.load(s.ctx.cache/'star_frame.npz'); s.X,s.V,s.M,s.Tk=z['X'],z['V'],z['M'],z['T']; s.v=Veil(s.W,s.H)
        r=np.random.default_rng(31); n=26000; L=150.; X=np.stack([r.uniform(-L/2,L/2,n),r.uniform(-L*.32,L*.32,n)],-1); u=r.random(n); s.fM=np.interp(u,[0,.0015,.006,.02,.06,.13,.25,.55,.85,1.],[-1.5,.3,1.8,3.2,4.8,6.4,8.6,11.2,13.6,16.]); T=np.interp(s.fM,[-1.5,.5,2.,3.5,4.8,6.4,8.5,11,16],[9500,9000,7800,6600,5800,4900,3900,3300,2800]); gi=r.random(n)<.004; T=np.where(gi,r.uniform(3800,4900,n),T); s.fM=np.where(gi,r.uniform(-.8,1.6,n),s.fM); keep=np.hypot(X[:,0],X[:,1])>1.; s.fX,s.fM,s.fC=X[keep],s.fM[keep],bbody(T[keep]); s.fV=r.normal(0,1,(n,2))[keep]*22e3*YR*1e4/LY; s.C=bbody(s.Tk); s.sunc=bbody(np.array([5800.]))
        n=16000; a=np.exp(r.uniform(np.log(700.),np.log(9e4),n)); c=r.uniform(-1,1,n)*np.where(a<8000,.25,1.); ph=r.uniform(0,2*np.pi,n); q=np.sqrt(1-c*c); p=np.stack([q*np.cos(ph),q*np.sin(ph),c],-1)*a[:,None]@s.m.B; s.o=p[:,:2]*AU; s.of=np.minimum(r.pareto(1.8,n)*.4+.15,5.); s.ow=r.normal(0,1,(n,2))*.0
        m=15; a=r.uniform(0,2*np.pi,m); q=np.exp(r.uniform(np.log(6e14),np.log(7.5e15),m)); s.ix,s.iy=q*np.cos(a),q*np.sin(a)*.6; s.ip,s.iph,s.isz=r.uniform(1.7,3.6,m),r.random(m),r.uniform(.6,1.4,m)   # 离镜头较近、翻滚着的冰核：平时几乎看不见，某个冰面转到合适角度才闪一下
    def flux(s,M): return np.minimum(10**(-.4*(M-4.83)*.92),190.)     # 光度几乎照实：红矮星只剩针尖，几颗蓝白的亮星压得住全场（与 neb_disc.py 的 Near 一致）
    def frame(s,t,w):
        """与太阳系段（solar.py）是同一次曝光的延续：同一片星空、同一个中心，只往后拉。亮度和显隐全部由画面宽决定，所以两段之间没有接缝"""
        W,H,K=s.W,s.H,s.K; T=s.shot['t0']+t; near=1-lsm(1.5e15,9e15,w); far=lsm(1.1e17,8e17,w); px=w/W; q=s.m.centre(T)[:2]/px; sx,sy=W/2-q[0],H/2+q[1]
        o=s.m.draw(T,w,sun=near*(1-.45*lsm(1e14,3e15,w)))*near if near>0 else np.zeros((H,W,3),np.float32)
        o+=bubble(s.b,s.m,T,w,W,H)
        # 冰核：几乎看不见
        g=lsm(2e14,2e15,w)*(1-lsm(1.2e16,7e16,w))
        if g>0: X=s.o[:,0]/px+sx; Y=sy-s.o[:,1]/px; lens.stars(o,X,Y,C(.72,.86,1.1)*(s.of*K*K*.48*g*(4e15/max(w,4e15))**.8*sm_(.03,.24,np.hypot(X-sx,Y-sy)/W))[:,None],.62*max(K,.6))   # 靠近太阳的那些让出来，免得缩成一团
        e=lsm(2.2e14,2e15,w)*(1-lsm(1.5e16,8e16,w))
        if e>0:
            tt=T-173.; X,Y=s.ix/px+sx,sy-s.iy/px; d=(tt/s.ip+s.iph)%1.-.5; d2=(tt/s.ip+s.iph+.37)%1.-.5; gl=.05+np.exp(-(d*s.ip/.16)**2)+.35*np.exp(-(d2*s.ip/.10)**2)
            f=(gl*s.isz*e*K*K)[:,None]; lens.stars(o,X,Y,C(.80,.92,1.12)*f*24.,.95*max(K,.6)*s.isz**.5); lens.stars(o,X,Y,C(.62,.80,1.12)*f*18.,3.6*max(K,.5))
        # 恒星：亮度只取决于光度。最先看清的一颗就是太阳自己，其余的从画面边缘陆续进来
        yr=(T-176.)*1.; gain=K*K*9*(1.6e17/w)**.22*(1e18/max(w,1e18))**1.7; hi=4.*(max(w,2e17)/2e17)**1.2; u=1/(px/LY); far_in=lsm(1.2e16,8e16,w)
        X=(s.X[:,0]+s.V[:,0]*yr)*u+sx; Y=sy-(s.X[:,1]+s.V[:,1]*yr)*u; f=s.flux(s.M)*gain; X=np.append(X,sx); Y=np.append(Y,sy); sf=1-near; f=np.append(f,s.flux(4.83)*gain*(1+4.0*(1-lsm(4e16,4e17,w)))*sf); c=np.vstack([s.C,s.sunc])
        def put(X,Y,f,c): lens.stars(o,X,Y,c*(f*1.05)[:,None],.72*max(K,.6)); lens.stars(o,X,Y,c*(f*.26)[:,None],np.clip(2.2*K*(f/gain)**.16,1.,9*K)); lens.stars(o,X,Y,c*(f*.20)[:,None],np.clip(7*K*(f/gain)**.20,1.,34*K))
        put(X,Y,f,c); a=lsm(3e16,2e17,w)
        def rays(X,Y,f,c,k=1.): # 星芒只给够亮的；画面越宽，门槛越高，所以同时带芒的总是那么几颗
            F=f/gain; b=np.where((F>hi)&(X>-W*.1)&(X<W*1.1)&(Y>-H*.1)&(Y<H*1.1))[0]
            if len(b): lens.spikes(o,X[b],Y[b],c[b]*(k*f[b]*.034/K)[:,None],np.clip(W*.0075*(F[b]/6.)**.42*1.2,2,W*.030)*sm_(hi,2.3*hi,F[b]),.85*max(K,.6))
        rays(X,Y,f,c)
        if a>0: q=((s.fX[:,0]+s.fV[:,0]*yr)*u+sx,sy-(s.fX[:,1]+s.fV[:,1]*yr)*u,s.flux(s.fM)*gain*a*.55,s.fC); put(*q); rays(*q,lsm(1.5e17,8e17,w))
        if sf>0: lens.spikes(o,X[-1:],Y[-1:],c[-1:]*.55*sf,W*.010*(1-.6*far),.8*max(K,.6))
        v=lsm(6e16,9e17,w)
        if v>0: o+=s.v.draw(W,H,w/1e17,T-176.)*v
        return o,s.m.sky.draw(T,1-.80*far)
    def shoot(s,t): # 星空跟着变焦走得很慢，按它自己的速度做变焦模糊
        f=s.ctx.film; T=s.shot['t0']+t; w=f.width(T); d=.5/s.ctx.fps*getattr(s,'rate',1.); r=f.width(T+d/2)/f.width(T-d/2); o,b=s.frame(t,w); return (lens.zoomblur(o.astype(np.float32),r)+lens.zoomblur(b.astype(np.float32),r**s.m.sky.rate(T))).astype(np.float32)
make=Stars
