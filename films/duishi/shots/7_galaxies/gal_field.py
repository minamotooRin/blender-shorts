"""远方星系：每个星系单独着色（盘、核球、旋臂、尘埃带、恒星形成区、不规则星系、高红移的红色小点），不是高斯光斑。numba 分带并行，任何机器都能跑。
星系在世界坐标里固定不动，画面张开时只会缩小、变多。平行投影下，视线穿过前后几百亿光年，所以一个银河系宽的画面背后就有几十个星系，画面到几百万光年宽时有上万个。"""
import numpy as np, cv2
from numba import njit, prange
from shortkit import lens
KPC=3.0857e19; MPC=KPC*1e3; C=lambda *a:np.array(a,np.float32)
@njit(fastmath=True,inline='always',cache=True)
def _h(i,j,s):
    n=(i*73856093)^(j*19349663)^(s*83492791); n=(n^(n>>13))&0xffffffff; n=(n*(n*n*15731+789221)+1376312589)&0x7fffffff; return n/2147483648.
@njit(fastmath=True,inline='always',cache=True)
def _vn(x,y,s):
    a=np.floor(x); b=np.floor(y); f=x-a; g=y-b; i=int(a); j=int(b); f=f*f*(3-2*f); g=g*g*(3-2*g); return (_h(i,j,s)*(1-f)+_h(i+1,j,s)*f)*(1-g)+(_h(i,j+1,s)*(1-f)+_h(i+1,j+1,s)*f)*g
@njit(fastmath=True,cache=True)
def _fb(x,y,s,n):
    r=0.; a=.5; t=0.
    for k in range(n): r+=a*_vn(x,y,s+k*17); t+=a; a*=.55; x,y=(x*.8-y*.6)*2.03+7.1,(x*.6+y*.8)*2.03+3.7
    return r/t*2-1
# 星表各列：0-1 位置 2 盘标长或有效半径 3-4 长轴方位 5 轴比 6 面亮度 7 类型(0 旋涡 1 椭圆 2 不规则 3 高红移) 8 核球占比 9 旋臂数 10 旋开程度 11 旋向 12-14 盘色 15-17 核球色 18 尘埃 19 种子 20 权重
@njit(fastmath=True,cache=True)
def _shade(G,g,u,v,rp,out):
    """u,v：以标长为单位、已转到长轴方向的坐标（未去倾斜）；rp：标长占多少像素"""
    ty=int(G[g,7]); q=G[g,5]; sd=int(G[g,19]); soft=.30/rp; I=G[g,6]; big=min(max((rp-1.6)/2.2,0.),1.)
    if ty==1: # 椭圆与透镜星系：四分之一次方律，核心略软，外晕很广
        r=np.sqrt(u*u+(v/q)**2+soft*soft+.004); b=I*(np.exp(-4.6*(r**.25-1))*.105+.02*np.exp(-.6*r))*(1+.05*(G[g,11])*np.cos(2*np.arctan2(v,u))*min(r,1.))
        if G[g,18]>.6 and big>0: b*=1-big*.72*np.exp(-((v/q+.12*np.sin(u*2.2))/.13)**2)*np.exp(-(u/.9)**2)
        k=min(r/3.,1.)
        for c in range(3): out[c]=b*(G[g,15+c]*(1-k)+G[g,15+c]*(.80+.2*G[g,12+c])*k)
        return
    V=v/max(q,.12); r=np.sqrt(u*u+V*V+soft*soft); d=np.exp(-r)
    if ty==3:
        k=1.
        if big>0: k=1+big*1.1*_fb(u*1.6,V*1.6,sd,2)
        d=np.exp(-r*1.3)*max(k,0.); 
        for c in range(3): out[c]=I*d*G[g,12+c]
        return
    if ty==2:
        n1=_fb(u*1.1+3,V*1.1,sd,3) if big>0 else 0.; n2=_fb(u*3.1,V*3.1+5,sd+9,3) if big>0 else 0.; k=max(.55+big*(1.3*n1+.9*max(n2,0.)),.05); hi=max(n2-.32,0.)*big*5
        for c in range(3): out[c]=I*d*(k*G[g,12+c]+hi*(1.25,.45,.75)[c]*.5)
        return
    # 旋涡星系
    rb=np.sqrt(u*u+(v/max(q,.62))**2+soft*soft*.5); bl=G[g,8]*3.2*np.exp(-5.2*np.sqrt(rb+.001))
    arm=.5; tau=0.; hii=0.; fl=1.
    if big>0:
        th=np.arctan2(V,u)*G[g,11]; nz=_fb(u*1.15+11,V*1.15,sd,3); n2=_fb(u*4.3,V*4.3+3,sd+31,3); lr=np.log(r+.12); ph=G[g,9]*(th-lr*G[g,10])+2.3*nz+.7*n2+G[g,19]; ca=np.cos(ph); am=.35+.75*((G[g,19]*.6180339)%1.); a1=np.exp(1.35*(ca-1)); a2=np.exp(2.9*(np.cos(ph+.62+.5*n2)-1)); w=min(r/.55,1.); w=w*w; fl=max(1+1.15*n2,.10)
        arm=.5*(1-big)+big*(.17*(1-w)+w*(.52-.30*am+1.55*am*a1*fl)); tau=big*G[g,18]*w*(1.55*a2*(.30+1.5*max(n2+.25,0.))+.30*max(nz+.1,0.)); hii=big*w*a1*max(n2-.38,0.)*3.2
        if q<.34: # 接近侧立：尘埃盘横过核球
            e=(.34-q)/.34; tau+=big*e*2.6*G[g,18]*np.exp(-((v+.045)/(.055+.03*nz*.5))**2)*np.exp(-abs(u)/2.6)
    e0=np.exp(-.62*tau); e1=np.exp(-1.05*tau); e2=np.exp(-1.7*tau); old=d*.38
    out[0]=I*((d*arm*G[g,12]+hii*d*1.15+old*G[g,15]+bl*G[g,15])*e0); out[1]=I*((d*arm*G[g,13]+hii*d*.36+old*G[g,16]+bl*G[g,16])*e1); out[2]=I*((d*arm*G[g,14]+hii*d*.62+old*G[g,17]+bl*G[g,17])*e2)
@njit(parallel=True,fastmath=True,cache=True)
def draw(img,G,px,cx=0.,cy=0.,smin=.5,ext=5.5):
    """把星表画进画面；px 为一个像素的大小（与星表同单位）。小于像素的星系按总光通量守恒画成软点；侧着的薄盘短轴也不许细过半个像素。
    小的在每个像素里取九个点求平均：只取像素正中一个点的话，细盘落在两行像素之间就看不见，画面一张开便一帧亮一帧暗"""
    H,W=img.shape[:2]; nb=24; hb=(H+nb-1)//nb
    for t in prange(nb):
        t0,t1=t*hb,min((t+1)*hb,H); o=np.zeros(3,np.float32)
        for g in range(G.shape[0]):
            wt=G[g,20]
            if wt<=0: continue
            x=(G[g,0]-cx)/px+W/2; y=H/2-(G[g,1]-cy)/px; R=G[g,2]/px; Re=max(R,smin); f=wt*(R/Re)**2; e=ext*(1.7 if G[g,7]==1 else 1.); r=e*Re+1
            if y+r<t0 or y-r>=t1 or x+r<0 or x-r>=W: continue
            z=f*G[g,6]
            if z<2e-5: continue
            f*=min(1.,(z-2e-5)/4e-5)      # 极暗的不画；到门槛时正好减到零
            qs=G[g,5] if G[g,7]==1 else max(G[g,5],.12); ks=qs/max(qs,min(smin/Re,1.)); f*=ks; n=3 if Re*qs<8. else 1
            for i in range(max(int(y-r),t0),min(int(y+r)+1,t1)):
                for j in range(max(int(x-r),0),min(int(x+r)+1,W)):
                    for a in range(n*n):
                        dx=(j+(a%n+.5)/n-x)/Re; dy=-(i+(a//n+.5)/n-y)/Re; rr=dx*dx+dy*dy
                        if rr>e*e: continue
                        u=dx*G[g,3]+dy*G[g,4]; v=(-dx*G[g,4]+dy*G[g,3])*ks; _shade(G,g,u,v,Re,o); rr=u*u+v*v; k=1-rr/(e*e); k=f*k*k*min(1.,1.+.9*rr/(e*e))/(n*n)
                        for c in range(3): img[i,j,c]+=k*o[c]
def cat(n,seed,L,pos=None,size=1.,far=1.,fe=.24,blue=1.):
    """n 个星系，铺满 L×L·0.5625（kpc）；pos 可指定位置；far 控制高红移红点的比例，fe 为椭圆星系比例"""
    r=np.random.default_rng(seed); G=np.zeros((n,21),np.float32); 
    if pos is None: G[:,0]=r.uniform(-L/2,L/2,n); G[:,1]=r.uniform(-L*.5625/2,L*.5625/2,n)
    else: G[:,:2]=pos
    xi=2*r.random(n)**(1/3); mag=np.clip(1/xi,.5,2.6); u=r.random(n); ty=np.where(u<fe,1,np.where(u<fe+.42,0,np.where(u<fe+.42+.12,2,3))); ty=np.where((ty==3)&(r.random(n)>far),0,ty); G[:,7]=ty; ln=np.exp(r.normal(0,.55,n)); h=np.select([ty==1,ty==0,ty==2],[2.6*ln,2.9*ln,1.7*ln],1.25*ln); G[:,2]=h*mag*size
    p=r.uniform(0,2*np.pi,n); G[:,3]=np.cos(p); G[:,4]=np.sin(p); ci=r.random(n); G[:,5]=np.where(ty==1,r.uniform(.52,1,n),np.sqrt(ci**2*.985+.015)); G[:,6]=np.exp(r.normal(0,.55,n))*np.select([ty==1,ty==0,ty==2],[.60,.42,.36],.34)*np.where(G[:,5]<.3,1.25,1); G[:,8]=np.clip(r.gamma(2.,.16,n),.03,.95); G[:,9]=np.where(r.random(n)<.72,2,np.where(r.random(n)<.6,3,4)); G[:,10]=r.uniform(2.0,4.6,n); G[:,11]=np.where(r.random(n)<.5,-1,1); G[:,18]=np.where(ty==1,r.random(n)*.75,r.uniform(.35,1.35,n)); G[:,19]=r.integers(1,9000,n); G[:,20]=1
    t=r.random((n,1)); G[:,12:15]=(C(.50,.72,1.12)*t+C(.86,.86,.92)*(1-t))*blue+C(1.,.78,.55)*(1-blue); b=r.random((n,1)); G[:,15:18]=C(1.05,.74,.44)*b+C(1.,.82,.60)*(1-b); z=r.random((n,1)); hz=C(1.05,.40,.15)*z+C(.98,.62,.36)*(1-z); hz=np.where(r.random((n,1))<.28,C(.55,.78,1.1),hz); m3=ty==3; G[m3,12:15]=hz[m3]; G[:,12:18]*=(r.uniform(.88,1.12,(n,6))**C(1,.3,1,1,.3,1))*r.uniform(.93,1.07,(n,1)); return G
def near_by(n,seed,L,R):
    """视线上离得较近的少数星系：看得清旋臂、尘埃带和星系核；倾角、大小、颜色各不相同，有几对正在相互靠近"""
    r=np.random.default_rng(seed); G=cat(n,seed,L,far=0.,fe=.10); G[:,2]=np.clip(R*np.exp(r.normal(0,.60,n)),R*.30,R*3.2)*np.where(G[:,7]==1,.55,np.where(G[:,7]==2,.55,1.)); sp=G[:,7]==0; G[:,6]=np.where(sp,r.uniform(.26,.62,n),G[:,6]*.8); G[sp,18]=r.uniform(.8,1.6,sp.sum()); G[sp,8]=np.clip(r.gamma(2.2,.13,sp.sum()),.05,.7); g=np.arange(10); a=r.uniform(0,2*np.pi,10); d=(G[g,2]*2.6)[:,None]; G[g+10,:2]=G[g,:2]+d*np.stack([np.cos(a),np.sin(a)],-1); G[g+10,2]=G[g,2]*r.uniform(.3,.8,10); return G
def true_size(n,seed,L):
    """照真实大小画的星系，标长几千秒差距，与银河同样算法、同样比例：平行投影下，几百万光年宽的画面背后就有几十到几百个银河这样大的星系。
    离得越远，面亮度越低、颜色越暖（红移），所以前后分得出层次；一半成群"""
    r=np.random.default_rng(seed); G=cat(n,seed+5,L,far=0.,fe=.27); ng=max(n//9,2); c=np.stack([r.uniform(-L/2,L/2,ng),r.uniform(-L*.29,L*.29,ng)],-1); i=r.integers(0,ng,n); g=r.random(n)<.60; z=r.random(n)**(1/2.4); z[g]=np.clip(r.random(ng)[i][g]**(1/2.4)+r.normal(0,.03,g.sum()),0,1); G[g,:2]=c[i][g]+r.normal(0,1,(g.sum(),2))*r.uniform(60,260,ng)[i][g][:,None]
    ty=G[:,7]; sp=ty==0; G[:,2]=np.clip(3.2*np.exp(r.normal(0,.58,n)),.9,13.)*np.where(ty==1,.62,np.where(ty==2,.60,1.)); G[:,6]=np.where(sp,r.uniform(.34,.70,n),np.where(ty==1,r.uniform(.45,.80,n),r.uniform(.26,.45,n)))*2.7/(1+.85*z)**2.5; G[sp,18]=r.uniform(.8,1.6,sp.sum()); G[sp,8]=np.clip(r.gamma(2.2,.13,sp.sum()),.05,.7)
    k=z[:,None]; G[:,12:15]*=1-k*C(-.02,.07,.20); G[:,15:18]*=1-k*C(-.02,.08,.24); sat=1.35; m=G[:,12:15].mean(1,keepdims=True); G[:,12:15]=np.maximum(m+(G[:,12:15]-m)*sat,.02); m=G[:,15:18].mean(1,keepdims=True); G[:,15:18]=np.maximum(m+(G[:,15:18]-m)*sat,.02); return G
DENS=60.      # 每平方百万秒差距里有几个照真实大小画的星系。各级都一样，一级传给下一级时个数才对得上
_s01=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
class Deep:
    """跨很多倍变焦的深空背景：每个倍频一张星表，越大的一级收进越亮越大的星系；画面张开时一级级接替，个数大致不变。
    每一级正中央那一块，也就是上一级铺满的范围，不另撒新的，而是从上一级里挑：亮的留在原位、接着缩小，太暗的才让它淡没。所以没有星系会在画面里原地冒出来，新的一律从四边进来。
    最小的一级宽 86 千秒差距，是银河背后的那几十粒；最大的一级宽九千万秒差距，已经是宇宙网"""
    def __init__(s,k0=-6,k1=5,L0=5600.,n=9000,seed=71,size=.80,web=None):
        s.L=[L0*2**k if k>-6 else 86. for k in range(k0,k1)]; s.G=[]
        for k,L in zip(range(k0,k1),s.L):
            if k==-6: G=cat(4600,303,86.,size=.0125,far=.6); G[:,6]*=.42; s.G.append(G); continue   # 与“银河”定稿里的背景相同
            if k<0:
                r=np.random.default_rng(seed*31-k*7); m=5200; pos=np.stack([r.uniform(-L/2,L/2,m),r.uniform(-L*.29,L*.29,m)],-1); c=pos[r.integers(0,m//30,m)]; g=r.random(m)<.22; pos[g]=c[g]+r.normal(0,L*.010,(g.sum(),2)); G=cat(m,seed-k*17,L,pos,size=size*2.**k*1.05,far=.8); G[:,2]*=np.where(G[:,7]==3,1.,np.exp(np.maximum(r.normal(-.6,.75,m),0))); G[:,6]*=.42+.58*(k+6)/6; s.G.append(np.vstack([G,near_by(26,seed-k*13+800,L,13.*2.**k)]) if k<-2 else G); continue
            r=np.random.default_rng(seed*31+k*7+5); m=n if k==0 else int(n*.82); pos=None
            if web is not None and L>7000: pos=web(L,m,r)
            elif k==0: # 一部分成对、成群
                pos=np.stack([r.uniform(-L/2,L/2,m),r.uniform(-L*.29,L*.29,m)],-1); c=pos[r.integers(0,m//30,m)]; g=r.random(m)<.30; pos[g]=c[g]+r.normal(0,55*2**k,(g.sum(),2))
            G=cat(m,seed+k*13,L,pos,size=size*(1+.22*k),far=1. if k==0 else .75)
            if pos is not None and L>7000: e=r.random(m)<np.clip(.40*web.ld-.12,0,.85); G[e,7]=1; G[e,15:18]=C(1.05,.74,.42)*r.uniform(.88,1.1,(e.sum(),3)); G[e,5]=np.maximum(G[e,5],.6); G[e,2]*=1.25   # 密处多是金色的椭圆星系
            G[:,2]*=np.where(G[:,7]==3,1.,np.exp(np.maximum(r.normal(-.6,.75,m),0))); f=int(m*1.3); D=cat(f,seed+k*13+400,L,web(L,f,r) if web is not None and L>7000 else None,size=size*(1+.22*k)*.46,far=1.,fe=.12); D[:,6]*=.80; s.G.append(np.vstack([G,D]))      # 主体、更暗更小的底层
        for k,G in zip(range(k0,k1),s.G):
            if k>1: e=G[:,7]==1; G[e,2]=np.minimum(G[e,2],2.**k*1.7)   # 不让哪颗背景里的椭圆星系抢了星系团的风头
            if -2<=k<=1: q=k<0; G[:,2]=np.minimum(G[:,2]*(.95 if q else .80),2.**k*((2.6 if q else 1.8)+(.42 if q else .22)*np.minimum(G[:,2]/2.**k,12))); G[:,2]=np.where(G[:,7]==1,np.minimum(G[:,2],2.**k*2.4),G[:,2]); G[:,6]*=np.where(G[:,7]==1,.80,1.) if q else np.where(G[:,7]==1,.62,.78)   # 本星系群背后的都在更远处：更小、更暗、更多
        for i,k in enumerate(range(k0,k1)): # 主体和底层都在很远处，只是小点；看得出形状的，另按真实大小撒
            if -3<=k<=2: s.G[i][:,6]*=1. if k==-3 else .46; s.G[i]=np.vstack([s.G[i],true_size(int(DENS*(s.L[i]/1e3)**2*.58),seed+k*13+1600,s.L[i])])
        for k,G in zip(range(k0,k1),s.G): # 给银河、仙女座和三角座星系让出位置：它们附近不放大个的背景星系
            if -4<=k<=2:
                for x,y,R in ((6.9,-4.5,170.),(21.1,711.4,230.),(-135.3,713.9,90.)): G[(G[:,2]>np.where(G[:,7]==1,1.6,3.2))&(np.hypot(G[:,0]-x,G[:,1]-y)<R),0]=1e9
        s.N=[np.zeros(len(s.G[0]),np.int32)]      # 每个星系最早出现在哪一级
        for k in range(1,len(s.G)):
            A,B=s.G[k-1],s.G[k]; h=s.L[k-1]; f=lambda G:G[:,6]*G[:,2]**2; c=(np.abs(B[:,0])<h/2)&(np.abs(B[:,1])<h*.28); t=np.sort(f(B[c]))[::-1]; i=np.where((np.abs(A[:,0])<h/2)&(np.abs(A[:,1])<h*.28))[0]; i=i[np.argsort(-f(A[i]))]; q=np.searchsorted(-f(A[i]),-t); n=0; J=[]
            for x in q: # 按这一级该有的明暗分布，从亮到暗逐个对号
                n=max(n,x)
                if n>=len(i): break
                J.append(i[n]); n+=1
            J=np.array(J,int); s.G[k]=np.vstack([B[~c],A[J]]); s.N.append(np.r_[np.full((~c).sum(),k,np.int32),s.N[k-1][J]])
    def paint(s,im,px,gain=1.,cx=0.,cy=0.):
        W=im.shape[1]; w=px*W; e=expo(w); P=np.ones(len(s.L))      # P：某一级起头的星系，到眼下为止还缺多少没画满
        for k,(L,G) in enumerate(zip(s.L,s.G)):
            u=np.log2(w/L); a=1. if k==len(s.L)-1 else _s01(-u/.95); b=1. if k==0 else _s01((u+2.35)/1.1); g=a*b   # 每一级在露出边缘以前退场，那时它的星系已不到一两个像素
            if g<=0: continue
            m=(np.abs(G[:,0]-cx)<w*.5+G[:,2]*9.4+2*px)&(np.abs(G[:,1]-cy)<w*.5*im.shape[0]/W+G[:,2]*9.4+2*px)      # 按每个星系自己能画到多远来取舍：大的在画外就得开始画，否则中心一过线，半个星系忽然冒出来
            Q=G[m].copy()      # 曝光放长时，本来就亮的少提一些，核心才不会全变成白点
            Q[:,20]=g*P[s.N[k][m]]*gain*e/(1+.30*Q[:,6]*(e-1)); draw(im,Q,px,cx,cy); P[:k+1]*=1-g      # 两级里都有的同一个星系，两份加起来始终是一份
expo=lambda fw:float(np.exp(np.interp(np.log(fw),np.log([75.,2600.]),np.log([1.,4.]))))*max(fw/2600.,1.)**.45   # 银河越小，深空的曝光越长：背后的星系一批批涌出来
XYC=(3254.,1469.)   # 后发座星系团相对太阳的投影位置，kpc（赤经 194.95 度、赤纬 +27.98 度、1 亿秒差距，见 sims/nearby.py）：离正上方只有两度，所以从右上方靠近中心的地方进来
def deep(cache,k0=-6,k1=5): # 从银河背后一直到室女座以外，用的是同一片深空；大尺度上的星系沿引力模拟里的宇宙网分布，与长城那一段是同一批点。坐标以太阳为原点
    f=None
    if k1>1:
        z=np.load(cache/'cosmos_points.npz')['near']; x,y,w=z[:,0]*1e3,z[:,1]*1e3,10**(.12*z[:,2]); w=w*(1-.985*np.exp(-((x-XYC[0])**2+(y-XYC[1])**2)/2600.**2))   # 星系团的核心由 gal_coma.py 逐个画，这里让开一些
        def f(L,m,r):
            k=np.where((np.abs(x)<L/2)&(np.abs(y)<L*.29))[0]; p=w[k].astype(np.float64); i=k[r.choice(len(k),m,p=p/p.sum())]; j=max(L/900.,12.); u=r.random(m)<.40; X=np.stack([x[i],y[i]],-1)+r.normal(0,j,(m,2)); f.ld=np.where(u,0.,z[i,2]); X[u]=np.stack([r.uniform(-L/2,L/2,m),r.uniform(-L*.29,L*.29,m)],-1)[u]; return X
    return Deep(k0,k1,web=f)
def disc(a,r,gain=1.): # 失焦：光斑近似圆盘
    if r<.4: return a*gain
    if r>14: f=max(int(r//7),2); h,w=a.shape[:2]; b=cv2.resize(a,(w//f,h//f),interpolation=cv2.INTER_AREA); return cv2.resize(disc(b,r/f),(w,h),interpolation=cv2.INTER_CUBIC).clip(0)*gain
    n=int(np.ceil(r))*2+1; y,x=np.mgrid[:n,:n]-n//2; k=np.clip(r+.5-np.hypot(x,y),0,1).astype(np.float32); return cv2.filter2D(a,-1,k/k.sum(),borderType=cv2.BORDER_REPLICATE)*gain
def front(im,n,seed,K,gain=1.): # 前景里几颗银河系恒星：唯一带衍射星芒的东西，位置固定
    r=np.random.default_rng(seed); H,W=im.shape[:2]; x,y=r.uniform(0,W,n)/W*W,r.uniform(0,H,n); f=np.minimum(r.pareto(1.1,n)*.5+.2,9); c=lens.bbody(r.uniform(3600,9000,n)); lens.stars(im,x,y,c*(f*3.*gain*K*K)[:,None],.8*max(K,.6)); b=np.argsort(-f)[:max(n//5,3)]; return lens.spikes(im,x[b],y[b],c[b]*(f[b]*.05*gain)[:,None],np.clip(W*.006*f[b]**.4,2,W*.03),.8*max(K,.6))
