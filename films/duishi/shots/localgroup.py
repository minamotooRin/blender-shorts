"""本星系群：银河缩小，大小麦哲伦云拖出气体长流；仙女座星系从画面上方进来，归位到它在银盘平面上的真实投影处；随后景深打开，背后成千上万个星系一起涌出来。"""
import numpy as np, cv2
from scipy.interpolate import CubicSpline
from shortkit import lens; from shortkit.stage import Shot
from closeup import Closeup, over, defocus
from gal_disc import Disc; from galaxy import SIMS as _S, clock; from gal_field import *; from gal_near import *
LOOK={'localgroup':[[0,{'ev':.3,'contrast':1.13,'sat':1.2}],[3.,{'ev':.35,'contrast':1.12,'sat':1.15}]]}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
S=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
M31=(21.1-6.9,711.4+4.5); M33=(-135.3-6.9,713.9+4.5); LMC=(-15.9-6.9,-38.5+4.5); SMC=(-.1-6.9,-44.6+4.5)   # 相对银心的投影位置，kpc
def _gal(l,b,d): a=np.radians(l-32.89); r=d*np.cos(np.radians(b)); return r*np.cos(a)-6.885,r*np.sin(a)+4.452
STR=np.array([_gal(*q) for q in [(265,-26,48),(280,-33,50),(292,-39,55),(302,-44,60),(315,-60,60),(340,-74,64),(40,-81,70),(78,-72,80),(88,-60,95),(93,-46,112),(97,-34,130),(101,-22,150)]]); SW=np.array([1.5,2.2,2.8,3.,3.6,4.4,5.2,6.2,8.,10.,12.,14.]); SA=np.array([.10,.55,1.,1.,.85,.78,.70,.62,.50,.36,.22,.05])
class Local:
    """银河与近邻的主曝光。供后面的段落继续使用"""
    def __init__(s,ctx):
        s.d=Disc(ctx.cache/'gal_movie.npz'); s.g=cat(4600,303,86.,size=.0125,far=.6); s.g[:,6]*=.42; u=np.linspace(0,11,90); s.P=CubicSpline(np.arange(12),STR)(u); s.sw=np.interp(u,np.arange(12),SW); s.sa=np.interp(u,np.arange(12),SA)
        r=np.random.default_rng(12); n=46; G=cat(n,77,1700.,size=.34,far=0.,fe=.45); a=r.uniform(0,2*np.pi,n); q=np.abs(r.normal(0,420,n))+40; G[:,0]=np.where(np.arange(n)%2==0,q*np.cos(a),q*np.cos(a)*.6+M31[0]); G[:,1]=np.where(np.arange(n)%2==0,q*np.sin(a),q*np.sin(a)*.6+M31[1]); G[:,7]=np.where(np.arange(n)%3==0,2,1); G[:,6]*=.34; s.dw=G
    def crop(s,W,H,fw,x,y,R,mn):
        """以 (x,y) 为中心、半径 R 的小画布；太小时先放大渲染再缩小，避免闪烁。返回 画布坐标与贴回函数"""
        px=W/fw; k=max(mn/px,1.); x0=int(np.floor(W/2+(x-R)*px)); x1=int(np.ceil(W/2+(x+R)*px)); y0=int(np.floor(H/2-(y+R)*px)); y1=int(np.ceil(H/2-(y-R)*px)); a,b,c,d=max(x0,0),min(x1,W),max(y0,0),min(y1,H)
        if b-a<2 or d-c<2: return None
        w,h=b-a,d-c; m=max(int(np.ceil(k)),1); X,Y=np.meshgrid(((np.arange(w*m)+.5)/m+a-W/2)/px-x,(H/2-c-(np.arange(h*m)+.5)/m)/px-y); return X.astype(np.float32),Y.astype(np.float32),px*m,(slice(c,d),slice(a,b)),(w,h)
    def milky(s,o,t,W,H,K,fw,gain=1.):
        if fw>6400: return   # 已不到几个像素，由 paint 里的光点接替
        gain=gain*(1-S((fw-5000)/1400)); px=W/fw; q=s.crop(W,H,fw,0.,0.,23. if fw>95 else 200.,9.)
        if q is None: return
        X,Y,p,sl,(w,h)=q; tm=clock(11.)+18.9*min(t,3.2)-min(max(t-1.8,0),1.4)**2*3.; rgb,tau,warm=s.d.render(min(tm,743.),X,Y,p,p/42.67); e=np.clip((23.-np.hypot(X,Y))/6.,0,1)[...,None] if fw>95 else 1.; rgb=rgb*e; veil=(.6*np.clip(1-warm.clip(0,1)*1.5,0,1)+.4*np.exp(-tau))[...,None]; veil=1-(1-veil)*e; r=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA); v=cv2.resize(veil.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA); o[sl]=o[sl]*v[...,None]+r*gain
    def paint(s,o,t,W,H,K,w,m31=True,g=1.):
        fw=w/KPC; X,Y=lens.grid(W//2,H//2,fw); far=1-S((np.log(fw)-np.log(500))/1.2)
        if far>0:
            z=stream(X,Y,s.P,s.sw,s.sa,41,.10*t); o+=cv2.resize(z,(W,H),interpolation=cv2.INTER_CUBIC).clip(0)[...,None]*C(.080,.108,.140)*g*(.35+.65*far)*S((t-.15)/1.6)
        for (x,y),R,bar,ci,az,sd,sf in ((LMC,2.15,.9,.55,.7,61,1.),(SMC,1.35,2.2,.5,1.9,83,.55)):
            q=s.crop(W,H,fw,x,y,R*4.2,8.)
            if q: A,B,p,sl,(a,b)=q; o[sl]+=cv2.resize(cloud(A,B,R,bar,ci,az,sd,sf)[...,:3],(a,b),interpolation=cv2.INTER_AREA)*.85*g
        draw(o,s.dw,fw/W); s.triang(o,W,H,fw,g); s.milky(o,t,W,H,K,fw,g)
        if m31: s.andro(o,W,H,fw,t,g)
        b=S((np.log(fw)-np.log(1500))/1.1)   # 缩成光点后保持总光量，仍是附近最亮的几粒
        if b>0:
            for (x,y),c,f in (((0.,0.),C(.92,.90,1.02),46.),(M31,C(1.05,.88,.68),80.),(M33,C(.70,.86,1.1),13.)): lens.stars(o,[x*W/fw+W/2],[H/2-y*W/fw],[c*f*b*g*K*K],2.6*max(K,.4)); lens.stars(o,[x*W/fw+W/2],[H/2-y*W/fw],[c*f*1.6*b*g*K*K],8.5*max(K,.4))
    def triang(s,o,W,H,fw,g=1.):
        q=s.crop(W,H,fw,*M33,13.,7.)
        if q: X,Y,p,sl,(a,b)=q; z=andromeda(X*2.5,Y*2.5,p/2.5,.0,ci=.34,az=-2.32,R0=5.,seed=205,ring=.35); z[...,:3]*=np.array([.62,.80,1.05],np.float32); o[sl]+=cv2.resize(z[...,:3],(a,b),interpolation=cv2.INTER_AREA)*.8*g
    def andro(s,o,W,H,fw,t,g=1.):
        q=s.crop(W,H,fw,*M31,34.,7.)
        if q is None: return
        X,Y,p,sl,(a,b)=q; z=cv2.resize(andromeda(X,Y,p,-.16*t),(a,b),interpolation=cv2.INTER_AREA); o[sl]=o[sl]*(1-z[...,3:])+z[...,:3]*g
class LocalGroup(Shot):
    def setup(s):
        s.l=Local(s.ctx); s.deep=deep(s.ctx.cache); s.cu=Closeup(22*KPC,width=[(.6,118*KPC),(1.6,104*KPC),(3.1,150*KPC)],place=[(.7,.27,.43),(1.5,.17,.19),(2.4,.12,.06),(3.1,.10,.045)],show=(.72,.92),home=(3.05,4.75),flux=.0,path=2.)
    def frame(s,t,w):
        W,H,K=s.W,s.H,s.K; fw=w/KPC; o=np.zeros((H,W,3),np.float32); bgw=max(1-S(np.log(fw/64.8)/np.log(5.)),0.)
        f=S((t-2.93)/.75); a=S((t-1.6)/1.3)*.30+.70*S((t-2.93)/.25)   # 景深打开
        if a>0:
            d=np.zeros((H,W,3),np.float32); s.deep.paint(d,fw/W,expo(fw)); d=disc(d,30*K*(1-f)**1.3) if f<1 else d; o+=d*a
        q=s.cu.at(t,w,(M31[0]*KPC,M31[1]*KPC),W,H,s.ctx.fps)
        n=np.zeros((H,W,3),np.float32) if q and q.focus>.02 else o
        if bgw>0: b=np.zeros((H,W,3),np.float32); draw(b,s.l.g,fw/W); X,Y=lens.grid(W,H,fw); s.l.d.halos(b,X,Y,W/fw,K,np.ones((H,W),np.float32)); n+=b*bgw
        s.l.paint(n,t,W,H,K,w,m31=t>=s.cu.home[1])
        if n is not o: o=o+defocus(n,5.5*K*q.focus,1-.25*q.focus)
        o+=C(.0030,.0036,.0062); r=s.ctx.film; T=s.shot['t0']+t; dd=.25/s.ctx.fps; o=lens.zoomblur(o,r.width(T+dd)/r.width(T-dd)); b=np.minimum(o,6); o=o+lens.blur(b,9*K)*.06+lens.blur(b,45*K)*.045
        if q is None or q.done: return np.zeros_like(o),o
        X,Y=lens.grid(W,H,q.width/KPC); px=W*KPC/q.width; X-=(q.cx-W/2)/px; Y-=(H/2-q.cy)/px; z=andromeda(X,Y,px,-.16*t); k=1.25-.25*q.u; m,sec=over(o,q,z[...,:3]*k,z[...,3],K); return np.zeros_like(o),m+sec
make=LocalGroup
