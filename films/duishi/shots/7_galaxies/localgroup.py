"""本星系群：银河缩小，仙女座与三角座星系从上方进入，两个大旋涡隔着二百五十万光年遥遥相对，每一个都在它的真实投影位置上；背后的遥远星系一批批涌出来。
一次曝光，画面中心始终是太阳。Sky 是“本星系群”和“后发座星系团”共用的整片天空，所以两段之间没有接缝。"""
import numpy as np, cv2; from numba import njit, prange
from shortkit import lens; from shortkit.stage import Shot
from gal_disc import Disc; from spin import Spin; from gal_field import *; from gal_field import _fb; from gal_near import andromeda, cloud; from gal_coma import Coma; from gal_virgo import Virgo
LOOK={'localgroup':[[0,{'ev':.3,'contrast':1.13,'sat':1.2}],[9.,{'ev':.35,'contrast':1.15,'sat':1.1}]]}   # 从这里到全片最远处，成像参数不再变
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'near500':{'script':'sims/nbody.py','args':['320','480','500','30','23','{cache}/near500.npz','near'],'deps':['sims/nearby.py','sims/nearby_start.json'],'makes':'near500.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'cosmos_points':{'script':'sims/cosmos_points.py','args':['{cache}/near500.npz','{cache}/web500.npz','{cache}/cosmos_points.npz'],'makes':'cosmos_points.npz','deps':['sims/nearby.py','sims/nearby_start.json'],'needs':['near500','web500']}}
S=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
GC=(6.885,-4.452); M31=(21.1,711.4); M33=(-135.3,713.9); LMC=(-15.9,-38.5); SMC=(-.1,-44.6)   # 相对太阳的投影位置，kpc
def _gal(l,b,d): a=np.radians(l-32.89); r=d*np.cos(np.radians(b)); return r*np.cos(a),r*np.sin(a)
@njit(parallel=True,fastmath=True,cache=True)
def _aura(X,Y,rc,R,q,az,seed,o):
    """星系的恒星晕与外面更大更淡的热气体晕。沿半径自然淡没，没有边；星系自己的颜色从里到外由暖转冷"""
    h,w=X.shape; ca,sa=np.cos(az),np.sin(az)
    for i in prange(h):
        for j in range(w):
            a=(X[i,j]*ca+Y[i,j]*sa)/q; b=-X[i,j]*sa+Y[i,j]*ca; r=np.sqrt(a*a+b*b); t=1-(r/R)**2
            if t<=0: continue
            n=_fb(X[i,j]/rc*.55+seed,Y[i,j]/rc*.55,seed,4); m=_fb(X[i,j]/R*2.6+seed,Y[i,j]/R*2.6+3,seed+5,4); t=t*t; I=t*(1+.40*n)/(1+(r/rc)**2)**1.12; G=t*max(.55+.95*m,0.)*np.exp(-r/R*2.2)
            for c in range(3): o[i,j,c]=I*(1.,.86,.72)[c]*(1-.35*min(r/rc/4,1.)*(1.,.45,0.)[c])+.050*G*(.34,.52,1.)[c]
    return o
class Local:
    """银河与近邻的主曝光。供后面的段落继续使用。画面越宽曝光越深：先看见盘的外缘，再看见恒星晕"""
    def __init__(s,ctx):
        s.d=Disc(ctx.cache/'gal_movie.npz'); s.sp=Spin(ctx.film); s.t0=ctx.film.f.key['localgroup']['t0']      # 接着“银河全貌”的转动往下走
        r=np.random.default_rng(12); n=46; G=cat(n,77,1700.,size=.34,far=0.,fe=.45); a=r.uniform(0,2*np.pi,n); q=np.abs(r.normal(0,420,n))+40; G[:,0]=np.where(np.arange(n)%2==0,q*np.cos(a)+GC[0],q*np.cos(a)*.6+M31[0]); G[:,1]=np.where(np.arange(n)%2==0,q*np.sin(a)+GC[1],q*np.sin(a)*.6+M31[1]); G[:,7]=np.where(np.arange(n)%3==0,2,1); G[:,6]*=.34; s.dw=G
    def crop(s,W,H,fw,x,y,R,mn):
        """以 (x,y) 为中心、半径 R 的小画布，尺寸永远照真实比例；太小时先放大渲染再缩小，避免闪烁。返回 画布坐标与贴回函数"""
        px=W/fw; k=max(mn/px,1.); x0=int(np.floor(W/2+(x-R)*px)); x1=int(np.ceil(W/2+(x+R)*px)); y0=int(np.floor(H/2-(y+R)*px)); y1=int(np.ceil(H/2-(y-R)*px)); a,b,c,d=max(x0,0),min(x1,W),max(y0,0),min(y1,H)
        if b<=a or d<=c: return None      # 只有整个在画外才不画；只剩一个像素也照画，亮度自己按面积减下去
        w,h=b-a,d-c; m=max(int(np.ceil(k)),1); X,Y=np.meshgrid(((np.arange(w*m)+.5)/m+a-W/2)/px-x,(H/2-c-(np.arange(h*m)+.5)/m)/px-y); return X.astype(np.float32),Y.astype(np.float32),px*m,(slice(c,d),slice(a,b)),(w,h)
    def milky(s,o,t,W,H,K,fw,gain=1.):
        k=1-S(np.log(fw/9000.)/np.log(4.))   # 缩到两三个像素以后交给 paint 里的光点，到零才停画
        if k<=0: return
        px=W/fw; q=s.crop(W,H,fw,*GC,24. if fw>140 else 200.,20.)
        if q is None: return
        X,Y,p,sl,(w,h)=q; s.d.rot=s.sp.at(s.t0+t)[0]; rgb,tau,warm=s.d.render(s.sp.clock(s.t0+t),X,Y,p,min(K*p/px,p/42.67*1.6),near=1-S(np.log(fw/95.)/np.log(2.)),n=2 if p<1.5*px else 1); u=S(np.log(fw/72.)/np.log(140/72.)); e=1-u+u*np.clip((24.-np.hypot(X,Y))/9.,0,1)[...,None]**2; rgb=rgb*e*k; veil=((.6*np.clip(1-warm.clip(0,1)*1.5,0,1)+.4*np.exp(-tau))*np.clip(1-warm*3,0,1))[...,None]; veil=1-(1-veil)*e*k; r=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA); v=cv2.resize(veil.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA); o[sl]=o[sl]*v.reshape(h,w,1)+r.reshape(h,w,3)*gain
    def aura(s,o,W,H,fw,x,y,rc,R,q,az,seed,g):
        m=4; c=s.crop(W//m,H//m,fw,x,y,R*1.02,0.)
        if g<=0 or c is None: return
        X,Y,_,(a,b),_=c; f=np.zeros((H//m,W//m,3),np.float32); f[a,b]=_aura(X,Y,rc,R,q,az,seed,np.zeros((*X.shape,3),np.float32)); y0,y1,x0,x1=a.start*m,a.stop*m,b.start*m,b.stop*m; o[y0:y1,x0:x1]+=cv2.resize(f[a,b],(x1-x0,y1-y0),interpolation=cv2.INTER_CUBIC).clip(0)*g
    def paint(s,o,t,W,H,K,w,m31=True,g=1.):
        fw=w/KPC; deep=S(np.log(fw/160.)/np.log(12.)); gone=1-S(np.log(fw/7000.)/np.log(5.))   # 曝光加深；晕最后随星系一起缩没
        s.aura(o,W,H,fw,*GC,22.,190.,1.,0.,3,.10*deep*gone*g); s.aura(o,W,H,fw,*M31,26.,230.,.80,.017,8,.11*deep*gone*g)
        for (x,y),R,bar,ci,az,sd,sf in ((LMC,2.15,.9,.55,.7,61,1.),(SMC,1.35,2.2,.5,1.9,83,.55)):
            q=s.crop(W,H,fw,x,y,R*4.2,8.)
            if q and gone>0: A,B,p,sl,(a,b)=q; o[sl]+=cv2.resize(cloud(A,B,R,bar,ci,az,sd,sf)[...,:3],(a,b),interpolation=cv2.INTER_AREA).reshape(b,a,3)*.85*g*gone
        draw(o,s.dw,fw/W); s.triang(o,W,H,fw,g*gone); s.milky(o,t,W,H,K,fw,g*(1+.8*deep))
        if m31: s.andro(o,W,H,fw,t,g*(1.45+.15*deep))
        u=fw/4500.; a=1-S(np.log(fw/9000.)/np.log(4.))      # 缩到只有几个像素、看不清形状以后，由光点接着画。总光量接着星系自己的那个数一路往下走，中间不停也不回升：面积照真实比例减（-2 次方），曝光随画面张开慢慢放，合起来按画面宽的 -0.95 次方变暗，直到没进宇宙网
        if u>1:
            for (x,y),c,f,k in ((GC,C(.92,.95,1.10),29.6,a),(M31,C(1.05,.90,.72),55.7,a),(M33,C(.70,.86,1.1),1.69,gone)): X,Y=[x*W/fw+W/2],[H/2-y*W/fw]; q=c*f*max(u**-.95-u**-2*k,0.)*g*K*K; lens.stars(o,X,Y,[q*.62],.70*max(K,.6)); lens.stars(o,X,Y,[q*.38],2.0*max(K,.45))      # f：画面宽 4500 千秒差距时星系图像自己的总光量（1080p）
    def triang(s,o,W,H,fw,g=1.):
        q=s.crop(W,H,fw,*M33,13.,7.)
        if q and g>0: X,Y,p,sl,(a,b)=q; z=andromeda(X*2.5,Y*2.5,p/2.5,.0,ci=.34,az=-2.32,R0=5.,seed=205,ring=.35); z[...,:3]*=np.array([.62,.80,1.05],np.float32); o[sl]+=cv2.resize(z[...,:3],(a,b),interpolation=cv2.INTER_AREA).reshape(b,a,3)*1.2*g
    def andro(s,o,W,H,fw,t,g=1.):
        k=1-S(np.log(fw/9000.)/np.log(4.)); q=s.crop(W,H,fw,*M31,34.,7.) if k>0 else None
        if q is None: return
        X,Y,p,sl,(a,b)=q; z=andromeda(X,Y,p,-.02*t); d=S(np.log(fw/300.)/np.log(6.))
        if d>0: # 缩到几十个像素以后只剩大结构看得见：暖色核球、尘埃隔开的旋臂与外圈蓝色的恒星形成环。按同一套几何把它们的反差提出来，细节仍取自原图
            u,v=X/.66,Y; T=s.d.T; u,v=u.astype(np.float32),v.astype(np.float32); n1,n2,n3=T(u,v,.055,1),T(u,v,.16,2),T(u,v,.42,3); r=np.sqrt(u*u+v*v)*(1+.035*n1+.012*n2)+.05; th=np.arctan2(v,u); ph=2*th-7.6*np.log(r)*.62+.8+.30*n1+.16*n2; a1=np.exp(2.2*(np.cos(ph)-1)); e=lambda c,q:np.exp(-((r-c)/q)**2); arm=(.75*a1*np.clip((r-2.5)/2.5,0,1)*np.exp(-r/9.5)+.62*e(10.6,1.5)*(.55+.45*a1)+.30*e(15.6,1.9)*(.4+.6*a1))*np.clip(.92+.26*n2+.24*n3,.25,1.8); l=z[...,:3].max(-1); tx=np.clip((l+.02)/(lens.blur(l,1.5*p)+.02),.35,2.6)[...,None]**1.25
            n=(np.exp(-r/2.1)*1.5+.26*np.exp(-r/6.5))[...,None]*C(1.08,.80,.52)+arm[...,None]*C(.66,.80,1.10)*.95; z[...,:3]=z[...,:3]*(1-d)+n*tx*np.clip((30.-r)/8.,0,1)[...,None]*1.05*d; z[...,3]*=1-.45*d
        z=cv2.resize(z,(a,b),interpolation=cv2.INTER_AREA).reshape(b,a,4)*k; o[sl]=o[sl]*(1-z[...,3:])+z[...,:3]*g
def mist(r,w1=2200.,p=1.15,w0=300.):
    """宇宙网在离银河 r 千秒差距处露出几成。只看它在世界里的位置，不看画面有多宽，所以网里每一颗星系从进画面起就是那个亮度，缩小途中不会在原地变亮；
    最里面空着的一小片随画面一起缩小，那里本来就挤满了前面缩进来的星系。新的亮处一律从四边进来，缩没了的星系就化在它的弥散光里"""
    d=np.maximum(2*r,1.); u=np.clip(np.log(d/w0)/np.log(3.),0,1); return (1+(w1/d)**(2*p))**-.5*u*u*(3-2*u)
class Sky:
    """从银河刚离开画面边缘，一直到可观测宇宙收成一个圆：深空、本星系群、星系团、宇宙网，同一次曝光"""
    def __init__(s,ctx): s.ctx=ctx; s.W,s.H,s.K=ctx.W,ctx.H,ctx.K; s.l=s.deep=s.c=s.v=s.web=None
    def draw(s,t,w): # t：从“本星系群”开头起算的秒数，只管缓慢的公转与摆动；其余全由画面宽 w 决定，时间表怎么改都不会露出接缝
        W,H,K=s.W,s.H,s.K; fw=w/KPC
        if fw>9e4: return s.net(w,t)
        if s.l is None: s.l=Local(s.ctx); s.deep=deep(s.ctx.cache)
        o=np.zeros((H,W,3),np.float32); s.deep.paint(o,fw/W); k=1-S(np.log(fw/300.)/np.log(12.))   # 晕里的单颗恒星越缩越密，慢慢让位给 aura 的弥散光
        if k>0: X,Y=lens.grid(W,H,fw,-GC[0],-GC[1]); s.l.d.halos(o,X,Y,W/fw,K,np.ones((H,W),np.float32),k)
        if fw>1500: # 后发座在右上，室女座在左下，银河居中；曝光与背后的深空一同放长。1500 时画面里还一个成员都没有
            g=S(np.log(fw/1500.)/np.log(2.5))*expo(fw)/expo(3000.); s.c=s.c or Coma(); s.v=s.v or Virgo(); s.c.paint(o,fw,5.*t,K,g); s.v.paint(o,fw,g*(1+2.2*S(np.log(fw/5000.)/np.log(3.))))      # 室女座的成员缩到一两个像素以后，曝光再放长一些，否则压不过背景
        n=s.near(fw); s.l.paint(o,t,W,H,K,w); o+=C(.0030,.0036,.0062)*(1-n); u=S(np.log(fw/72.)/np.log(30.)); b=np.minimum(o,6); o=o+lens.blur(b,9*K)*(.07-.01*u)+lens.blur(b,45*K)*(.06-.015*u)
        if fw>260: o=o*(1-S(np.log(fw/26000)/np.log(90000/26000)))+s.net(w,t,n)
        return o
    def near(s,fw): X,Y=lens.grid(s.W,s.H,fw,0.,0.); n=mist(np.sqrt(X*X+Y*Y))[...,None].astype(np.float32); return n+(1-n)*S(np.log(fw/4e4)/np.log(4.))
    def net(s,w,t,n=None): # 宇宙网：星系小到一个像素以下以后，由它的光点和弥散光接手；两者的星系是同一批点
        if s.web is None: from cosmos import Cosmos; s.web=Cosmos(s.ctx)
        q=s.web.main(w/MPC,t); fw=w/KPC
        if fw>=1.6e5: return q      # 露得少的那一小片到这里只剩画面的百分之一，已经全露出来；再往后的画面与定稿逐像素相同
        n=s.near(fw) if n is None else n; m=np.median(q[::4,::4],(0,1))*2; k=s.W*min(.08,900./fw); q=q*n; f=C(.0030,.0036,.0062)
        return q+(1-n)*np.maximum(lens.blur(np.minimum(q,m),k)/(lens.blur(n*np.ones(3,np.float32),k)+.12)-f,0)*.9      # 正中露得少的那一小片，由四周的弥散光匀过来补平（亮点和星系团不算）：看上去只是一片均匀的底光，没有一块发黑的圆
class Space(Shot):
    """“本星系群”“后发座星系团”“长城与空洞”“宇宙网”“宇宙全貌”五段共用"""
    def setup(s): s.s=Sky(s.ctx); f=s.ctx.film; s.z=f.f.key['localgroup']['t0']
    def frame(s,t,w): return np.ascontiguousarray(s.s.draw(s.ctx.film.real(s.shot['t0']+t)-s.z,w),np.float32)   # 用全片的钟，段与段之间的转动接得上
make=Space
