"""奥尔特云与邻近恒星。
奥尔特云：冰核稀疏到几乎看不见（理论推断，从未被直接看到），太阳退成一颗普通的星；这是全片第二段留白。
邻近恒星：约 90 颗按星表的坐标、距离、绝对星等和光谱型放置，按自行移动；其余按太阳附近的恒星密度和光度函数随机补足。
镜头极远，所有恒星到镜头一样远，所以亮度只取决于恒星本身的光度，与地球上看到的亮暗不同。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.lens import C, bbody; from shortkit.stage import Shot
from shortkit.tix import *; from rnoise import *; from solar_main import SolarMain, AU, sm; from worlds import Bubble
LOOK={'oort':{'ev':.3,'contrast':1.10,'sat':1.05},'nearstars':{'ev':.3,'contrast':1.10,'sat':1.08}}
SIMS={'solar_table':{'script':'sims/solar_table.py','args':['{cache}/solar_table.npz'],'makes':'solar_table.npz'},'earth_sprite':{'script':'sims/earth_sprite.py','args':['{cache}/earth_sprite.npz'],'makes':'earth_sprite.npz','deps':['shots/s22_earth.py']},'star_frame':{'script':'sims/star_frame.py','args':['{cache}/star_frame.npz'],'makes':'star_frame.npz'}}
LY=9.4607e15; YR=3.156e7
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
        lumen.init(); s.m=SolarMain(s.ctx); s.b=Bubble(s.W,s.H,s.m.tab); z=np.load(s.ctx.cache/'star_frame.npz'); s.X,s.V,s.M,s.Tk=z['X'],z['V'],z['M'],z['T']; s.v=Veil(s.W,s.H)
        r=np.random.default_rng(31); n=26000; L=150.; X=np.stack([r.uniform(-L/2,L/2,n),r.uniform(-L*.32,L*.32,n)],-1); u=r.random(n); s.fM=np.interp(u,[0,.0015,.006,.02,.06,.13,.25,.55,.85,1.],[-1.5,.3,1.8,3.2,4.8,6.4,8.6,11.2,13.6,16.]); T=np.interp(s.fM,[-1.5,.5,2.,3.5,4.8,6.4,8.5,11,16],[9500,9000,7800,6600,5800,4900,3900,3300,2800]); gi=r.random(n)<.004; T=np.where(gi,r.uniform(3800,4900,n),T); s.fM=np.where(gi,r.uniform(-.8,1.6,n),s.fM); keep=np.hypot(X[:,0],X[:,1])>1.; s.fX,s.fM,s.fC=X[keep],s.fM[keep],bbody(T[keep]); s.fV=r.normal(0,1,(n,2))[keep]*22e3*YR*1e4/LY; s.C=bbody(s.Tk); s.sunc=bbody(np.array([5800.]))
        n=16000; a=np.exp(r.uniform(np.log(700.),np.log(9e4),n)); c=r.uniform(-1,1,n)*np.where(a<8000,.25,1.); ph=r.uniform(0,2*np.pi,n); q=np.sqrt(1-c*c); p=np.stack([q*np.cos(ph),q*np.sin(ph),c],-1)*a[:,None]@s.m.B; s.o=p[:,:2]*AU; s.of=np.minimum(r.pareto(1.8,n)*.4+.15,5.); s.ow=r.normal(0,1,(n,2))*.0
        n=30000; s.bx,s.by=r.uniform(-.62,.62,n),r.uniform(-.36,.36,n); g=np.sin(s.bx*4.1+s.by*7.3+.6)*.5+np.sin(s.bx*9.7-s.by*5.1+2.)*.3; k=r.random(n)<.45+.45*np.clip(g+.5,0,1); s.bx,s.by=s.bx[k],s.by[k]; n=len(s.bx); f=np.minimum(r.pareto(1.45,n)*.16+.05,3.2); s.bc=bbody(np.clip(r.lognormal(np.log(5200),.32,n),2900,14000))*f[:,None]   # 更细更密的远星，略有疏密
        m=15; a=r.uniform(0,2*np.pi,m); q=np.exp(r.uniform(np.log(6e14),np.log(7.5e15),m)); s.ix,s.iy=q*np.cos(a),q*np.sin(a)*.6; s.ip,s.iph,s.isz=r.uniform(1.7,3.6,m),r.random(m),r.uniform(.6,1.4,m)   # 离镜头较近、翻滚着的冰核：平时几乎看不见，某个冰面转到合适角度才闪一下
    def flux(s,M): return np.minimum(10**(-.4*(M-4.83)*.74),75.)
    def frame(s,t,w):
        W,H,K=s.W,s.H,s.K; T=s.shot['t0']+t; near=1-sm(np.log(1.5e15),np.log(9e15),np.log(w)); far=sm(np.log(8e16),np.log(5e17),np.log(w)); px=w/W
        o=s.m.draw(T,w,sun=near*(1-.45*sm(np.log(1e14),np.log(3e15),np.log(w)))) if near>0 else np.zeros((H,W,3),np.float32)
        if near<1:
            o=o*near
        if w<1.2e15: o+=s.b.draw(s.m,T,w)
        # 冰核：几乎看不见
        g=sm(np.log(2e14),np.log(2e15),np.log(w))*(1-sm(np.log(6e15),np.log(3e16),np.log(w)))
        if g>0: a=t*.02; X=s.o[:,0]/px+W/2; Y=H/2-s.o[:,1]/px; lens.stars(o,X,Y,C(.72,.86,1.1)*(s.of*K*K*.20*g*(6e15/w)**.25)[:,None],.62*max(K,.6))
        if s.shot['key']=='oort' or t<1.5:
            tt=t if s.shot['key']=='oort' else t+5; e=sm(.6,1.8,tt)*(1-sm(4.6,5.8,tt)); X,Y=s.ix/px+W/2,H/2-s.iy/px; d=(tt/s.ip+s.iph)%1.-.5; d2=(tt/s.ip*1.+s.iph+.37)%1.-.5; gl=.05+np.exp(-(d*s.ip/.085)**2)+.35*np.exp(-(d2*s.ip/.05)**2)
            if e>0: f=(gl*s.isz*e*K*K)[:,None]; lens.stars(o,X,Y,C(.80,.92,1.12)*f*17.,.95*max(K,.6)*s.isz**.5); lens.stars(o,X,Y,C(.62,.80,1.12)*f*15.,3.6*max(K,.5))
        # 恒星：亮度只取决于光度
        yr=(T-262.)*1.; gain=K*K*9*(1.6e17/w)**.22; u=1/(px/LY)
        X=(s.X[:,0]+s.V[:,0]*yr)*u+W/2; Y=H/2-(s.X[:,1]+s.V[:,1]*yr)*u; f=s.flux(s.M)*gain; X=np.append(X,W/2); Y=np.append(Y,H/2); sf=max(1-near,0.); f=np.append(f,s.flux(4.83)*gain*(1+2.2*(1-sm(np.log(2e16),np.log(3e17),np.log(w))))*sf); c=np.vstack([s.C,s.sunc]); g0=(1+7.*np.exp(-max(t-.1,0)/.75) if t>=.099 else .55+.45*min(1.,max(0.,-t/.4))) if s.shot['key']=='nearstars' else 1.; f[-1]*=g0      # 邻近恒星一段第 0.1 秒：第一颗按真实颜色亮起的恒星就是太阳自己（与配乐对拍），其余的随后陆续入画
        self_=lambda X,Y,f,c:(lens.stars(o,X,Y,c*(f*.80)[:,None],.78*max(K,.6)),lens.stars(o,X,Y,c*(f*.55)[:,None],np.clip(2.2*K*(f/gain)**.16,1.,9*K)),lens.stars(o,X,Y,c*(f*.30)[:,None],np.clip(7*K*(f/gain)**.20,1.,34*K)))
        self_(X,Y,f,c); a=sm(np.log(3e16),np.log(2e17),np.log(w))
        if a>0: self_((s.fX[:,0]+s.fV[:,0]*yr)*u+W/2,H/2-(s.fX[:,1]+s.fV[:,1]*yr)*u,s.flux(s.fM)*gain*a*.55,s.fC)
        F=f/gain; b=np.where((F>4.)&(X>-W*.1)&(X<W*1.1)&(Y>-H*.1)&(Y<H*1.1))[0]; b=b[np.argsort(-F[b])][:14]
        if len(b): lens.spikes(o,X[b],Y[b],c[b]*(f[b]*.034/K)[:,None],np.clip(W*.0075*(F[b]/6.)**.42*1.5,2,W*.036),.85*max(K,.6))
        if len(F) and sf>0: lens.spikes(o,X[-1:],Y[-1:],c[-1:]*.55*sf*g0**.8,W*.010*(1-.6*far)*g0**.25,.8*max(K,.6))
        v=sm(np.log(6e16),np.log(9e17),np.log(w))
        if v>0: o+=s.v.draw(W,H,w/1e17,T)*v
        b=s.m.backdrop(w,1-.8*far); a=sm(.0,2.2,t) if s.shot['key']=='oort' else 1.-.82*sm(.2,2.,t)
        if a>0: k=(w/1e15)**-.045; lens.stars(b,s.bx*k*W+W/2,s.by*k*W+H/2,s.bc*(K*K*a),.60*max(K,.6)); y,x=np.mgrid[0:H,0:W].astype(np.float32); u,v=(x-W/2)/W,(H/2-y)/W; g=np.clip(.5+np.sin(u*4.1+v*7.3+.6)*.5+np.sin(u*9.7-v*5.1+2.)*.3,0,1.3); b+=C(.0030,.0032,.0046)*(g*a)[...,None]
        return o,b
make=Stars
