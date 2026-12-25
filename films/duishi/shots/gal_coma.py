"""后发座星系团：约一千个成员在引力势里各自沿轨道运动；中间两颗巨椭圆星系，周围是被扯出来的星系团内弥散光，外围的旋涡星系掉进来，气体被迎面的热气体吹成尾巴。
背后的星系按透镜方程弯成弧：星系团按核心软化的等温椭圆计算，爱因斯坦半径约 120 千秒差距。单位 kpc，原点在两颗巨椭圆之间。"""
import numpy as np, cv2
from shortkit import lens
from gal_field import *; from gal_field import _fb
XY=XYC   # 相对太阳的真实投影位置
A4889,A4874=(124.8,-3.),(-82.6,-38.)
class Coma:
    def __init__(s,n=2400,seed=19):
        r=np.random.default_rng(seed); rc=290.; u=r.random(n); R=np.minimum(rc*np.sqrt((1-u*.985)**(-1.15)-1),3400.); c=r.uniform(-1,1,n); p=r.uniform(0,2*np.pi,n); q=np.sqrt(1-c*c); X=np.stack([q*np.cos(p)*1.15,q*np.sin(p)*.9,c],-1)*R[:,None]; sg=1.0227*.98*(1+R/900.)**-.25; V=r.normal(0,1,(n,3))*sg[:,None]
        sp=(R>520)&(r.random(n)<.62)|(r.random(n)<.05); V[sp]=-.55*X[sp]/R[sp,None]*1.3+V[sp]*.75; s.n=n; dt=10.; s.t0=-300.; P=[X.copy()]; ac=lambda X:-X/( (X**2).sum(-1,keepdims=True)+260.**2)*2.15*1.0227**2
        for k in range(100): V=V+ac(X)*dt/2; X=X+V*dt; V=V+ac(X)*dt/2; P.append(X.copy())
        s.P=np.array(P,np.float32); s.dt=dt; G=cat(n,seed+3,100.,size=.92,far=0.,fe=1.); H=cat(n,seed+4,100.,size=1.7,far=0.,fe=0.); G[sp]=H[sp]; G[sp,6]*=1.7; G[sp,2]=np.minimum(G[sp,2],7.); G[~sp,6]*=2.3; G[~sp,2]*=np.clip(.36*(1+r.pareto(1.7,(~sp).sum())),.36,3.); G[~sp,18]*=.8; d=np.hypot(R,0)<350; G[~sp,15:18]=C(1.06,.74,.43)*r.uniform(.9,1.1,((~sp).sum(),3))**C(.6,.15,1.); s.G=G; s.sp=np.where(sp&(R>420)&(R<1700))[0][:16]
        B=cat(2,1,1.,far=0.,fe=1.); B[:,2]=(21.,25.); B[:,6]=(3.9,3.1); B[:,3:5]=[[.98,.17],[.94,.34]]; B[:,5]=(.68,.84); B[:,15:18]=C(1.05,.76,.47); B[:,18]=0; B[:,0]=(A4889[0],A4874[0]); B[:,1]=(A4889[1],A4874[1]); s.B=B; s.r=r.normal(0,1,(16,70,2)); s.f=r.pareto(1.5,(16,70))+.2
    def pos(s,ma): k=np.clip((ma-s.t0)/s.dt,0,len(s.P)-1.001); i=int(k); f=k-i; return s.P[i]*(1-f)+s.P[i+1]*f,(s.P[i+1]-s.P[i])/s.dt
    def members(s,o,px,ma,cx=0.,cy=0.,K=1.,gain=1.):
        p,v=s.pos(ma); G=s.G.copy(); G[:,0]=p[:,0]; G[:,1]=p[:,1]; G[:,20]=gain; W,H=o.shape[1],o.shape[0]; m=max(px*W/5000.,1.)**.6; G[:,2]*=m; h=blur_icl(o,px,cx,cy,gain*m**.5); B=s.B.copy(); B[:,2]*=m**.5; B[:,20]=gain;   # 画面越宽，成员画得相对越大一点，免得缩进一个像素里；看上去仍然一直在缩小
        draw(o,G,px,cx,cy); draw(o,B,px,cx,cy,ext=9.)
        for q,i in enumerate(s.sp): # 被吹出来的气体尾巴：一串新星团和电离氢的细丝
            d=-v[i,:2]; l=np.linalg.norm(v[i])+1e-6; m=np.hypot(*d)+1e-6; d=d/m; L=95.*m/l; a=(np.arange(70)+.5)/70; wd=(1.2+7.5*a**.8); x=p[i,0]+d[0]*a*L-d[1]*wd*s.r[q,:,0]*.55; y=p[i,1]+d[1]*a*L+d[0]*wd*s.r[q,:,0]*.55; X=(x-cx)/px+W/2; Y=H/2-(y-cy)/px; f=np.minimum(s.f[q],5)*np.exp(-a*2.3)*.16*gain; pk=(s.r[q,:,1]>.35)[:,None]; c=np.where(pk,C(1.15,.42,.62),C(.52,.74,1.2)); lens.stars(o,X,Y,c*(f*.7)[:,None]/px**1.2,max(.6*K,.5)); lens.stars(o,X,Y,c*(f*2.2)[:,None]/px**1.2,np.clip(2.4*wd/px*.35,.6,30))
    def paint(s,o,fw,ma,K,gain=1.):
        """在主画面里的样子：以太阳为中心、宽 fw（kpc）的画面上，画在真实位置"""
        W=o.shape[1]; s.members(o,fw/W,ma,-XY[0],-XY[1],K,gain)
    def lensmap(s,X,Y):
        """透镜方程：像面坐标 → 源面坐标"""
        ax=np.zeros_like(X); ay=np.zeros_like(Y)
        for (x,y),b,rc,q,pa in (((-5.,-18.),118.,30.,.80,.17),(A4889,34.,6.,.8,.17),(A4874,28.,7.,.9,.35)):
            c,z=np.cos(pa),np.sin(pa); u=(X-x)*c+(Y-y)*z; v=-(X-x)*z+(Y-y)*c; d=np.sqrt(q*u*u+v*v/q+rc*rc); a=b*q*u/d; e=b*v/q/d; t=1/np.sqrt(1+(u*u+v*v)/(420.*b/118.)**2); a=a*t; e=e*t; ax+=a*c-e*z; ay+=a*z+e*c
        return (X-ax).astype(np.float32),(Y-ay).astype(np.float32)
@njit(parallel=True,fastmath=True)
def _icl(X,Y,P,g):
    h,w=X.shape; o=np.zeros((h,w,3),np.float32)
    for i in prange(h):
        for j in range(w):
            x=X[i,j]; y=Y[i,j]; r1=np.sqrt((x-15)**2*.7+(y+16)**2*1.25); n=_fb(x*.0045+7,y*.0045,91,4); m=_fb(x*.013+n*1.5,y*.013,97,4); I=.050/(1+(r1/120.)**2)**1.05*(1+.55*n+.30*m)+.0055/(1+(r1/620.)**2)**1.2
            for c in range(3): o[i,j,c]=max(I,0.)*g*(1.02,.74,.50)[c]
    return o
def blur_icl(o,px,cx,cy,g):
    H,W=o.shape[:2]; k=4; X,Y=lens.grid(max(W//k,8),max(H//k,8),px*W,cx,cy); q=_icl(X,Y,0,g); o+=cv2.resize(q,(W,H),interpolation=cv2.INTER_CUBIC); return o
