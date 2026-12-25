"""本星系群：银河缩小，大小麦哲伦云带着气体长流从下方收进来，仙女座与三角座星系随后从上方进入，每一个都在它的真实投影位置上；背后的遥远星系一批批涌出来。
一次曝光，画面中心始终是太阳。Sky 是“本星系群”和“后发座星系团”共用的整片天空，所以两段之间没有接缝。"""
import numpy as np, cv2
from scipy.interpolate import CubicSpline
from shortkit import lens; from shortkit.stage import Shot
from gal_disc import Disc; from galaxy import clock; from gal_field import *; from gal_near import *; from gal_coma import Coma
LOOK={'localgroup':[[0,{'ev':.3,'contrast':1.13,'sat':1.2}],[3.,{'ev':.35,'contrast':1.12,'sat':1.15}]]}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
S=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
GC=(6.885,-4.452); M31=(21.1,711.4); M33=(-135.3,713.9); LMC=(-15.9,-38.5); SMC=(-.1,-44.6)   # 相对太阳的投影位置，kpc
def _gal(l,b,d): a=np.radians(l-32.89); r=d*np.cos(np.radians(b)); return r*np.cos(a),r*np.sin(a)
STR=np.array([_gal(*q) for q in [(265,-26,48),(280,-33,50),(292,-39,55),(302,-44,60),(315,-60,60),(340,-74,64),(40,-81,70),(78,-72,80),(88,-60,95),(93,-46,112),(97,-34,130),(101,-22,150)]]); SW=np.array([1.5,2.2,2.8,3.,3.6,4.4,5.2,6.2,8.,10.,12.,14.]); SA=np.array([.10,.55,1.,1.,.85,.78,.70,.62,.50,.36,.22,.05])
class Local:
    """银河与近邻的主曝光。供后面的段落继续使用"""
    def __init__(s,ctx):
        s.d=Disc(ctx.cache/'gal_movie.npz'); u=np.linspace(0,11,90); s.P=CubicSpline(np.arange(12),STR)(u); s.sw=np.interp(u,np.arange(12),SW); s.sa=np.interp(u,np.arange(12),SA)
        r=np.random.default_rng(12); n=46; G=cat(n,77,1700.,size=.34,far=0.,fe=.45); a=r.uniform(0,2*np.pi,n); q=np.abs(r.normal(0,420,n))+40; G[:,0]=np.where(np.arange(n)%2==0,q*np.cos(a)+GC[0],q*np.cos(a)*.6+M31[0]); G[:,1]=np.where(np.arange(n)%2==0,q*np.sin(a)+GC[1],q*np.sin(a)*.6+M31[1]); G[:,7]=np.where(np.arange(n)%3==0,2,1); G[:,6]*=.34; s.dw=G
    def crop(s,W,H,fw,x,y,R,mn):
        """以 (x,y) 为中心、半径 R 的小画布；太小时先放大渲染再缩小，避免闪烁。返回 画布坐标与贴回函数"""
        px=W/fw; k=max(mn/px,1.); x0=int(np.floor(W/2+(x-R)*px)); x1=int(np.ceil(W/2+(x+R)*px)); y0=int(np.floor(H/2-(y+R)*px)); y1=int(np.ceil(H/2-(y-R)*px)); a,b,c,d=max(x0,0),min(x1,W),max(y0,0),min(y1,H)
        if b-a<2 or d-c<2: return None
        w,h=b-a,d-c; m=max(int(np.ceil(k)),1); X,Y=np.meshgrid(((np.arange(w*m)+.5)/m+a-W/2)/px-x,(H/2-c-(np.arange(h*m)+.5)/m)/px-y); return X.astype(np.float32),Y.astype(np.float32),px*m,(slice(c,d),slice(a,b)),(w,h)
    def milky(s,o,t,W,H,K,fw,gain=1.):
        if fw>6400: return   # 已不到几个像素，由 paint 里的光点接替
        gain=gain*(1-S((fw-5000)/1400)); px=W/fw; q=s.crop(W,H,fw,*GC,24. if fw>140 else 200.,9.)
        if q is None: return
        X,Y,p,sl,(w,h)=q; rgb,tau,warm=s.d.render(clock(11.+t),X,Y,p,min(K,p/42.67*1.6)); u=S(np.log(fw/72.)/np.log(140/72.)); e=1-u+u*np.clip((24.-np.hypot(X,Y))/7.,0,1)[...,None]; rgb=rgb*e; veil=((.6*np.clip(1-warm.clip(0,1)*1.5,0,1)+.4*np.exp(-tau))*np.clip(1-warm*3,0,1))[...,None]; veil=1-(1-veil)*e; r=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA); v=cv2.resize(veil.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA); o[sl]=o[sl]*v.reshape(h,w,1)+r*gain
    def paint(s,o,t,W,H,K,w,m31=True,g=1.):
        fw=w/KPC; X,Y=lens.grid(W//2,H//2,fw); far=1-S((np.log(fw)-np.log(500))/1.2)
        if far>0:
            z=stream(X,Y,s.P,s.sw,s.sa,41,.02*t); o+=cv2.resize(z,(W,H),interpolation=cv2.INTER_CUBIC).clip(0)[...,None]*C(.080,.108,.140)*g*(.35+.65*far)*S(np.log(fw/72.)/np.log(2.2))
        for (x,y),R,bar,ci,az,sd,sf in ((LMC,2.15,.9,.55,.7,61,1.),(SMC,1.35,2.2,.5,1.9,83,.55)):
            q=s.crop(W,H,fw,x,y,R*4.2,8.)
            if q: A,B,p,sl,(a,b)=q; o[sl]+=cv2.resize(cloud(A,B,R,bar,ci,az,sd,sf)[...,:3],(a,b),interpolation=cv2.INTER_AREA)*.85*g
        draw(o,s.dw,fw/W); s.triang(o,W,H,fw,g); s.milky(o,t,W,H,K,fw,g)
        if m31: s.andro(o,W,H,fw,t,g*1.45)
        b=S((np.log(fw)-np.log(4200))/1.0)   # 缩成光点后保持总光量，仍是附近最亮的几粒
        if b>0:
            for (x,y),c,f in ((GC,C(.92,.90,1.02),46.),(M31,C(1.05,.88,.68),80.),(M33,C(.70,.86,1.1),13.)): lens.stars(o,[x*W/fw+W/2],[H/2-y*W/fw],[c*f*b*g*K*K],2.6*max(K,.4)); lens.stars(o,[x*W/fw+W/2],[H/2-y*W/fw],[c*f*1.6*b*g*K*K],8.5*max(K,.4))
    def triang(s,o,W,H,fw,g=1.):
        q=s.crop(W,H,fw,*M33,13.,7.)
        if q: X,Y,p,sl,(a,b)=q; z=andromeda(X*2.5,Y*2.5,p/2.5,.0,ci=.34,az=-2.32,R0=5.,seed=205,ring=.35); z[...,:3]*=np.array([.62,.80,1.05],np.float32); o[sl]+=cv2.resize(z[...,:3],(a,b),interpolation=cv2.INTER_AREA)*.8*g
    def andro(s,o,W,H,fw,t,g=1.):
        q=s.crop(W,H,fw,*M31,34.,7.)
        if q is None: return
        X,Y,p,sl,(a,b)=q; z=cv2.resize(andromeda(X,Y,p,-.02*t),(a,b),interpolation=cv2.INTER_AREA); o[sl]=o[sl]*(1-z[...,3:])+z[...,:3]*g
class Sky:
    """从银河刚离开画面边缘，到后发座星系团缩成宇宙网里的一个节点：深空、本星系群、星系团，同一次曝光"""
    def __init__(s,ctx): s.ctx=ctx; s.W,s.H,s.K=ctx.W,ctx.H,ctx.K; s.l=Local(ctx); s.deep=deep(ctx.cache); s.c=s.web=None
    def draw(s,t,w): # t：从“本星系群”开头起算的秒数，只管缓慢的公转与摆动；其余全由画面宽 w 决定
        W,H,K=s.W,s.H,s.K; fw=w/KPC; o=np.zeros((H,W,3),np.float32); s.deep.paint(o,fw/W)
        if fw<900: X,Y=lens.grid(W,H,fw,-GC[0],-GC[1]); s.l.d.halos(o,X,Y,W/fw,K,np.ones((H,W),np.float32))
        if fw>9e4: return s.net(w,t)
        if fw>2400: s.c=s.c or Coma(); s.c.paint(o,fw,25.*t,K)
        s.l.paint(o,t,W,H,K,w); o+=C(.0030,.0036,.0062); u=S(np.log(fw/72.)/np.log(30.)); b=np.minimum(o,6); o=o+lens.blur(b,9*K)*(.07-.01*u)+lens.blur(b,45*K)*(.06-.015*u)
        if fw>5000: o=o*(1-S((np.log(fw)-np.log(26000))/np.log(90000/26000)))+s.net(w,t)*S((np.log(fw)-np.log(5000))/np.log(7.)); 
        return o
    def net(s,w,t): # 宇宙网：星系小到一个像素以下以后，由它的光点和弥散光接手；两者的星系出自同一份引力模拟
        if s.web is None: from web_core import Web; s.web=Web(s.ctx,flow=True)
        return np.ascontiguousarray(s.web.main(w/MPC,t),np.float32)
class LocalGroup(Shot):
    def setup(s): s.s=Sky(s.ctx)
    def frame(s,t,w): return s.s.draw(t,w)
make=LocalGroup
