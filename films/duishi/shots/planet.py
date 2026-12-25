"""行星着色：正交俯视、椭球求交、真实相位和自转轴；光环按光深计算受光面与背光面，互相投影。"""
import sys, os; sys.path[:0]=[os.path.abspath(os.path.join(os.path.dirname(__file__),*['..']*3)),os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','sims')]
import numpy as np, cv2
C=lambda *a:np.array(a,np.float32); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
def basis(pole,W0=0.): # 以自转轴建立行星坐标系，W0 为本初子午线转角（度）
    a=np.cross([0,0,1.],pole); a/=np.linalg.norm(a); b=np.cross(pole,a); w=np.radians(W0); return np.cos(w)*a+np.sin(w)*b,-np.sin(w)*a+np.cos(w)*b
def tau(r): # 土星环光深，r 以土星赤道半径 60268 千米为单位
    k=r*60268; o=np.zeros_like(k); j=lambda f,s:.5+.5*np.sin(k/f+s)
    seg=lambda a,b,e=60.:np.clip((k-a)/e+.5,0,1)*np.clip((b-k)/e+.5,0,1)
    o+=seg(66900,74658)*.002+seg(74658,92000)*(.07+.05*j(190,0)*j(77,1)+.10*np.clip((k-86000)/6000,0,1))
    o+=seg(92000,117580)*(1.2+1.3*sm((k-98500)/3000)+1.5*sm((k-104500)/3000)*(1-.5*sm((k-111000)/4000))+.9*(j(233,0)*j(97,2)*j(411,1)-.2)); o+=seg(117580,122170)*(.06+.07*j(160,1)*j(390,0))
    o+=seg(122170,136775)*(.48+.14*j(300,2)*j(121,0)+.12*np.clip((k-133745)/500,0,1))*(1-seg(133426,133753,30)); return np.maximum(o,0)
def view(W,H,width,cx=0.,cy=0.): px=width/W; x=(np.arange(W)+.5)*px-width/2-cx; y=H/2*px-(np.arange(H)+.5)*px-cy; return np.meshgrid(x.astype(np.float32),y.astype(np.float32))
def globe(X,Y,cam,pole,sun,flat=0.,R=1.):
    """返回 掩模 on、点 P、法线 N、受光余弦 mu"""
    e,n,c=cam; k=1/(1-flat)**2-1; O=X[...,None]*e+Y[...,None]*n; pc,po=float(pole@c),O@pole; A=1+k*pc*pc; B=2*k*po*pc; Cc=(O*O).sum(-1)+k*po*po-R*R; D=B*B-4*A*Cc; on=D>0; s=(-B+np.sqrt(np.maximum(D,0)))/(2*A); P=O+s[...,None]*c; N=P+k*(P@pole)[...,None]*pole; N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9; return on,P.astype(np.float32),N.astype(np.float32),(N@sun).astype(np.float32)
def shadow_by_globe(Q,sun,pole,flat): # 点 Q 朝太阳方向是否被椭球挡住
    k=1/(1-flat)**2-1; a=1+k*(sun@pole)**2; b=2*(Q@sun+k*(Q@pole)*(sun@pole)); c=(Q*Q).sum(-1)+k*(Q@pole)**2-1; D=b*b-4*a*c; t=(-b+np.sqrt(np.maximum(D,0)))/(2*a); return (D>0)&(t>1e-3)
def rings(X,Y,cam,pole,sun,flat):
    """环平面求交：返回 深度 s、光深 T、亮度 I（自动区分受光面与背光面）、被土星挡住的部分"""
    e,n,c=cam; mu=float(pole@c); s=-(X*(pole@e)+Y*(pole@n))/mu; Q=X[...,None]*e+Y[...,None]*n+s[...,None]*c; r=np.linalg.norm(Q,axis=-1); T=tau(r); m0=float(pole@sun); a,b=abs(m0),abs(mu)
    I=.55*a/(a+b)*(1-np.exp(-T*(1/a+1/b)))*1.0 if m0*mu>0 else 1.35*a/(b-a if abs(b-a)>1e-3 else 1e-3)*(np.exp(-T/b)-np.exp(-T/a)); return s,T,np.maximum(I,0)*(1-.97*shadow_by_globe(Q,sun,pole,flat)),r
def ring_shadow(P,sun,pole): d=float(pole@sun); t=-(P@pole)/d; Q=P+t[...,None]*sun; return np.where(t>0,np.exp(-tau(np.linalg.norm(Q,axis=-1))/abs(d)),1.)
def latlon(P,pole,W0=0.): a,b=basis(pole,W0); q=P/(np.linalg.norm(P,axis=-1,keepdims=True)+1e-9); return np.arcsin(np.clip(q@pole,-1,1)),np.arctan2(q@b,q@a)
