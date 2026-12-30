"""后发座星系团：约一千个成员在引力势里各自沿轨道运动；中间两颗巨椭圆星系，周围是被扯出来的星系团内弥散光，外围的旋涡星系掉进来，气体被迎面的热气体吹成尾巴。
背后的星系按透镜方程弯成弧：星系团按核心软化的等温椭圆计算。爱因斯坦半径约 90 千秒差距，相当于从十亿秒差距外看这样一个星系团；从地球上看它太近，只有十来千秒差距。
单位 kpc，原点在两颗巨椭圆之间。"""
import numpy as np, cv2
from shortkit import lens
from gal_field import *; from gal_field import _fb, _shade
XY=XYC   # 相对太阳的真实投影位置
A4889,A4874=(124.8,-3.),(-82.6,-38.)
LK=.42      # 透镜的尺度，相对于一个质量最大的那类星系团
class Coma:
    def __init__(s,n=2400,seed=19):
        r=np.random.default_rng(seed); rc=290.; u=r.random(n); R=np.minimum(rc*np.sqrt((1-u*.985)**(-1.15)-1),3400.); c=r.uniform(-1,1,n); p=r.uniform(0,2*np.pi,n); q=np.sqrt(1-c*c); X=np.stack([q*np.cos(p)*1.15,q*np.sin(p)*.9,c],-1)*R[:,None]; sg=1.0227*.98*(1+R/900.)**-.25; V=r.normal(0,1,(n,3))*sg[:,None]
        sp=(R>520)&(r.random(n)<.62)|(r.random(n)<.05); V[sp]=-.55*X[sp]/R[sp,None]*1.3+V[sp]*.75; s.n=n; dt=10.; s.t0=-300.; P=[X.copy()]; ac=lambda X:-X/( (X**2).sum(-1,keepdims=True)+260.**2)*2.15*1.0227**2
        for k in range(100): V=V+ac(X)*dt/2; X=X+V*dt; V=V+ac(X)*dt/2; P.append(X.copy())
        s.P=np.array(P,np.float32); s.dt=dt; G=cat(n,seed+3,100.,size=.92,far=0.,fe=1.); H=cat(n,seed+4,100.,size=1.7,far=0.,fe=0.); G[sp]=H[sp]; G[sp,6]*=1.7; G[sp,2]=np.minimum(G[sp,2],7.); G[~sp,6]*=2.3; G[~sp,2]*=np.clip(.36*(1+r.pareto(1.7,(~sp).sum())),.36,3.); G[~sp,18]*=.8; d=np.hypot(R,0)<350; G[~sp,15:18]=C(1.06,.74,.43)*r.uniform(.9,1.1,((~sp).sum(),3))**C(.6,.15,1.); g=np.hypot((X[:,0]+XY[0])/800.,(X[:,1]+XY[1])/480.); G[:,20]=np.clip((g-1)/.25,0,1); s.wt=G[:,20].copy()   # 银河近旁让开，不让外围成员挡在它前面
        s.G=G; s.src=s.sources(); s.sp=np.where(sp&(R>420)&(R<1700))[0][:16]
        B=cat(2,1,1.,far=0.,fe=1.); B[:,2]=(21.,25.); B[:,6]=(3.9,3.1); B[:,3:5]=[[.98,.17],[.94,.34]]; B[:,5]=(.68,.84); B[:,15:18]=C(1.05,.76,.47); B[:,18]=0; B[:,0]=(A4889[0],A4874[0]); B[:,1]=(A4889[1],A4874[1]); s.B=B; s.r=r.normal(0,1,(16,70,2)); s.f=r.pareto(1.5,(16,70))+.2
    def pos(s,ma): k=np.clip((ma-s.t0)/s.dt,0,len(s.P)-1.001); i=int(k); f=k-i; return s.P[i]*(1-f)+s.P[i+1]*f,(s.P[i+1]-s.P[i])/s.dt
    def members(s,o,px,ma,cx=0.,cy=0.,K=1.,gain=1.):
        p,v=s.pos(ma); G=s.G.copy(); G[:,0]=p[:,0]; G[:,1]=p[:,1]; G[:,20]=gain*s.wt; W,H=o.shape[1],o.shape[0]; m=max(px*W/2200.,1.)**.52; h=blur_icl(o,px,cx,cy,gain*m); B=s.B.copy(); B[:,20]=gain   # 成员的大小永远照真实比例；画面越宽曝光越深的只有弥散光（m）
        draw(o,G,px,cx,cy); draw(o,B,px,cx,cy,ext=9.)
        s.arcs(o,px,cx,cy,K,gain)
        for q,i in enumerate(s.sp): # 被吹出来的气体尾巴：一串新星团和电离氢的细丝
            d=-v[i,:2]; l=np.linalg.norm(v[i])+1e-6; m=np.hypot(*d)+1e-6; d=d/m; L=95.*m/l; a=(np.arange(70)+.5)/70; wd=(1.2+7.5*a**.8); x=p[i,0]+d[0]*a*L-d[1]*wd*s.r[q,:,0]*.55; y=p[i,1]+d[1]*a*L+d[0]*wd*s.r[q,:,0]*.55; X=(x-cx)/px+W/2; Y=H/2-(y-cy)/px; f=np.minimum(s.f[q],5)*np.exp(-a*2.3)*.16*gain; pk=(s.r[q,:,1]>.35)[:,None]; c=np.where(pk,C(1.15,.42,.62),C(.52,.74,1.2)); lens.stars(o,X,Y,c*(f*.7*max(K,1.)**.8)[:,None]/px**1.2,max(.6*K,.5)); lens.stars(o,X,Y,c*(f*2.2*max(K,1.)**.8)[:,None]/px**1.2,np.clip(2.4*wd/px*.35,.6,30))
    def paint(s,o,fw,ma,K,gain=1.):
        """在主画面里的样子：以太阳为中心、宽 fw（kpc）的画面上，画在真实位置"""
        W=o.shape[1]; s.members(o,fw/W,ma,-XY[0],-XY[1],K,gain)
    def sources(s):
        """被透镜的背景星系：少数几个正落在焦散线附近，被拉成长弧；其余拉成一圈圈短弧"""
        r=np.random.default_rng(33); n=300; G=cat(n,34,1500.,far=.45,fe=.10); q=np.sqrt(r.random(n))*640*LK; a=r.uniform(0,2*np.pi,n); k=22; q[:k]=(45+np.sqrt(r.random(k))*110)*LK; G[:,0]=-5+q*np.cos(a); G[:,1]=-18+q*np.sin(a); G[:,2]=np.exp(r.normal(np.log(3.0),.40,n)); G[:k,2]*=1.25; G[:,5]=np.maximum(G[:,5],.35); G[:,6]=.42*np.exp(r.normal(0,.55,n)); G[:k,6]=r.uniform(.8,1.7,k); b=r.random((n,1)); G[:,12:15]=np.where(b<.70,C(.30,.66,1.40),np.where(b<.90,C(1.20,.52,.22),C(.80,.90,1.1))); G[:,15:18]=G[:,12:15]*.6+G[:,15:18]*.4; G[:,18]*=.4; return G
    def arcs(s,o,px,cx,cy,K,g):
        """逐条视线反推到背景星系所在的平面再着色：面亮度守恒，形状完全由透镜方程决定"""
        H,W=o.shape[:2]; R=760.*LK; k=int(np.clip(np.ceil(px/1.1),2,5)); x0,x1=[int(np.clip(v,0,W)) for v in ((-R-cx)/px+W/2,(R-cx)/px+W/2)]; y0,y1=[int(np.clip(v,0,H)) for v in (H/2-(R-cy)/px,H/2-(-R-cy)/px)]; a=S_(np.log(24./px)/np.log(2.6))
        if x1<=x0 or y1<=y0 or a<=0: return
        X=((np.arange((x1-x0)*k)+.5)/k+x0-W/2)*px+cx; Y=(H/2-(np.arange((y1-y0)*k)+.5)/k-y0)*px+cy; X,Y=np.meshgrid(X.astype(np.float32),Y.astype(np.float32)); u,v=s.lensmap(X,Y); z=_lensed(u,v,s.src,np.clip((R-np.hypot(X,Y))/(160.*LK),0,1).astype(np.float32)); o[y0:y1,x0:x1]+=cv2.resize(z,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA)*(1.25*g*a)
    def lensmap(s,X,Y):
        """透镜方程：像面坐标 → 源面坐标"""
        ax=np.zeros_like(X); ay=np.zeros_like(Y)
        for (x,y),b,rc,q,pa in (((-5.,-18.),LK*168.,LK*34.,.66,.21),((LK*205.,LK*95.),LK*42.,LK*16.,.8,1.1),((-LK*190.,-LK*120.),LK*38.,LK*16.,.75,.5),((LK*40.,-LK*215.),LK*20.,LK*9.,.8,.2),(A4889,LK*30.,LK*6.,.8,.17),(A4874,LK*24.,LK*7.,.9,.35)):   # 主势井之外再有几团次一级的物质：临界线因此不规则，光弧长短不一、半径不一，不会连成一个整圆
            c,z=np.cos(pa),np.sin(pa); u=(X-x)*c+(Y-y)*z; v=-(X-x)*z+(Y-y)*c; d=np.sqrt(q*u*u+v*v/q+rc*rc); a=b*q*u/d; e=b*v/q/d; t=1/np.sqrt(1+(u*u+v*v)/(520.*max(b,LK*60.)/168.)**2); a=a*t; e=e*t; ax+=a*c-e*z; ay+=a*z+e*c
        return (X-ax).astype(np.float32),(Y-ay).astype(np.float32)
S_=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
@njit(parallel=True,fastmath=True,cache=True)
def _lensed(U,V,G,M):
    h,w=U.shape; O=np.zeros((h,w,3),np.float32)
    for i in prange(h):
        o=np.zeros(3,np.float32)
        for j in range(w):
            if M[i,j]<=0: continue
            for g in range(len(G)):
                R=G[g,2]; dx=(U[i,j]-G[g,0])/R; dy=(V[i,j]-G[g,1])/R; r=dx*dx+dy*dy
                if r>25: continue
                _shade(G,g,dx*G[g,3]+dy*G[g,4],-dx*G[g,4]+dy*G[g,3],9.,o); k=(1-r/25)**2*M[i,j]
                for c in range(3): O[i,j,c]+=k*o[c]
    return O
@njit(parallel=True,fastmath=True,cache=True)
def _icl(X,Y,P,g):
    h,w=X.shape; o=np.zeros((h,w,3),np.float32)
    for i in prange(h):
        for j in range(w):
            x=X[i,j]; y=Y[i,j]; r1=np.sqrt((x-15)**2*.7+(y+16)**2*1.25); n=_fb(x*.0045+7,y*.0045,91,4); m=_fb(x*.013+n*1.5,y*.013,97,4); I=.050/(1+(r1/120.)**2)**1.05*(1+.55*n+.30*m)+.0085/(1+(r1/520.)**2)**1.25*(1+.7*n+.4*m)
            J=.0062/(1+((x+60)**2+(y-40)**2*1.3)/430.**2)**1.25*(1+.5*n)   # 百万度的热气体：极淡的一层冷紫色
            for c in range(3): o[i,j,c]=(max(I,0.)*(1.02,.74,.50)[c]+max(J,0.)*(.50,.42,1.)[c])*g
    return o
def blur_icl(o,px,cx,cy,g):
    H,W=o.shape[:2]; k=4; X,Y=lens.grid(max(W//k,8),max(H//k,8),px*W,cx,cy); q=_icl(X,Y,0,g); o+=cv2.resize(q,(W,H),interpolation=cv2.INTER_CUBIC); return o
