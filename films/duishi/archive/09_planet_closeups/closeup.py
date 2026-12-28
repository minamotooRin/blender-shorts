"""双重曝光，各自归位：同一台镜头、同一个位置，用更长的焦距再曝光一次，再让焦距回到主曝光，天体就缩成一粒光，落在它的真实位置。
用法（太阳系、脉冲星、星云、黑洞、星系都一样）：
  s.cu=Closeup(size=天体半径米, width=[(秒, 特写画面宽米),…], place=[(秒,x,y),…], show=(淡入起,淡入止), home=(归位起,归位止))
  在 frame(t,w) 里：
    q=s.cu.at(t, w, (X米, Y米), W, H, fps)     # X、Y 为天体此刻在主画面里的真实位置（相对画面中心）
    if q: col,cov=自己渲染(q.width, q.cx, q.cy)     # 特写画面宽 q.width 米，天体中心在像素 (q.cx,q.cy)；col 已乘好亮度，cov 为遮挡率
    main=defocus(main, q.focus*8*K, 1-.45*q.focus)
    return over(main, q, col, cov, K)     # K=画面宽/1920；返回 (扣掉遮挡的主曝光, 第二次曝光)，变焦模糊已经加好，不要再模糊第二次曝光
q.done 为真时已经归位，天体交给主曝光自己画（位置与 (X,Y) 严格相同）；光点亮度和颜色由 flux、spark 决定。急速拉远时可设 q.shut=.4 缩短快门，免得满屏放射状拖影。
path：归位路径，2 为平滑；真实位置在画面外时用 4 左右，先缩成一粒光再飞出去。
place 以画面宽为 1，中心为 (0,0)，上为 +y。归位途中特写宽度从 width 平滑过渡到主画面宽 w，位置从 place 走到真实位置，两者在归位终点严格相等。"""
import numpy as np, cv2
from types import SimpleNamespace
from scipy.interpolate import PchipInterpolator
from shortkit import lens
S=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
class Closeup:
    def __init__(s,size,width,place,show,home,flux=1.,spark=(1.,.95,.85),path=2.):
        s.size=size; a=np.array(width,float); s._w=PchipInterpolator(a[:,0],np.log(a[:,1]),extrapolate=False) if len(a)>1 else None; s.a=a; b=np.array(place,float); s.b=b; s._p=PchipInterpolator(b[:,0],b[:,1:],axis=0,extrapolate=False) if len(b)>1 else None; s.show=show; s.home=home; s.flux=flux; s.spark=spark; s.path=path; s.aim=None
    def look(s,f,t0,t1): s.aim=(np.array(f[:2],float),t0,t1); return s   # 起初对准天体表面的一点 f（以天体半径为 1，相对天体中心），t0 到 t1 之间退回到整颗天体
    def width(s,t): t=np.clip(t,s.a[0,0],s.a[-1,0]); return float(np.exp(s._w(t))) if s._w is not None else s.a[0,1]
    def pos(s,t):
        u=np.clip(t,s.b[0,0],s.b[-1,0]); p=np.array(s._p(u)) if s._p is not None else s.b[0,1:].copy()
        if s.aim is not None: f,a,b=s.aim; p=p-f*(1-S((t-a)/(b-a)))*s.size/s.width(t)
        return p
    def geo(s,t,w,xy,wt=None):
        h0,h1=s.home; u=np.clip((t-h0)/(h1-h0),0,1); true=np.array(xy,float)/w
        if u<=0: return s.width(t),s.pos(t)
        lw=np.log(s.width(h0))+(np.log(w)-np.log(s.width(h0)))*(u*u*(2.2-1.2*u) if s.path>2 else u*u*(1.6-.6*u))   # 加速缩小
        k=u*u*(3-2*u) if s.path<=2 else u**s.path; return float(np.exp(lw)),s.pos(h0)*(1-k)+true*k
    def at(s,t,w,xy,W,H,fps,xy2=None,w2=None):
        """返回这一刻特写的几何；不在场时返回 None"""
        if t<=s.show[0]: return None
        h0,h1=s.home; wc,p=s.geo(t,w,xy); d=.25/fps; wa,pa=s.geo(t-d,w,xy); wb,pb=s.geo(t+d,w,xy); u=float(np.clip((t-h0)/(h1-h0),0,1)); r=s.size/wc*W; F=np.array([1,-1.])
        P0=np.clip(-p*F*W/r,-2.6,2.6); pv=lambda q,k:q*F*W+P0*s.size/k*W   # 天体上离画面中心最近的一点，它在快门期间的位移；天体巨大时直接用中心会损失精度
        piv=pv(p,wc)+[W/2,H/2]; shift=pv(pb,wb)-pv(pa,wa)
        return SimpleNamespace(width=wc,cx=W/2+p[0]*W,cy=H/2-p[1]*W,alpha=S((t-s.show[0])/(s.show[1]-s.show[0])),u=u,done=t>=h1,ratio=wb/wa,shift=shift,piv=piv,radius=r,disc=S((r-.5)/1.2),focus=S((t-s.show[0])/(s.show[1]-s.show[0]))*(1-S((t-h0)/(h1-h0)*1.15-.1)),flux=s.flux,spark=s.spark,t=t,home=s.home)
def defocus(a,r,gain=1.):
    """焦点不在这一层：光斑接近圆盘"""
    if r<.4: return a*gain
    n=int(np.ceil(r))*2+1; y,x=np.mgrid[:n,:n]-n//2; k=np.clip(r+.5-np.hypot(x,y),0,1).astype(np.float32); return cv2.filter2D(a,-1,k/k.sum(),borderType=cv2.BORDER_REPLICATE)*gain
def motion(a,q,k=1.):
    """特写自己的变焦模糊：围绕天体上的一点缩放，再加上这一点的位移；k 为快门长度的倍数，亮的天体用短快门"""
    h,w=a.shape[:2]; k=k*getattr(q,'shut',1.); L=np.log(q.ratio)*k; sh=q.shift*k; r=max(q.radius*(2.6 if q.radius>w else 1.3),3.); c0=np.array([q.cx,q.cy]); c=np.array([[x,y] for x in (0,w) for y in (0,h)],float); c=np.clip(c,c0-r,c0+r)-q.piv; m=np.abs(sh-c*L); m=np.hypot(m[:,0],m[:,1]).max(); px,py=q.piv
    if m<.4: return a
    n=int(np.clip(np.ceil(m/1.3),2,32)); o=np.zeros_like(a)
    for i in range(n): f=(i+.5)/n-.5; s=np.exp(f*L); tx,ty=sh*f; o+=cv2.warpAffine(a,np.float32([[s,0,(1-s)*(px-.5)-tx*s],[0,s,(1-s)*(py-.5)-ty*s]]),(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    return o/n
def spark(im,q,K,gain=1.,rgb=None):
    """缩成一粒光：天体小于几个像素后，总光通量交给一个点光源，归位瞬间略亮一下再回落"""
    k=(1-S((q.radius-1.)/5.))*q.alpha
    if k<=0: return im
    f=q.flux*gain*k*(1+1.8*np.exp(-((q.t-q.home[1])/.22)**2)); c=np.array(rgb or q.spark,np.float32)*f*K*K*17; lens.stars(im,[q.cx],[q.cy],[c],.8*max(K,.55)); lens.stars(im,[q.cx],[q.cy],[c*.55],3.2*K); return im
def over(main,q,col,cov,K,gain=1.):
    """主曝光被天体挡住的部分扣掉，第二次曝光单独返回"""
    if q is None: return main,np.zeros_like(main)
    a=q.alpha*q.disc; o=np.zeros_like(main)
    if col is not None and q.disc>0: x=motion(np.dstack([col,cov]).astype(np.float32),q); main=main*(1-np.clip(x[...,3:]*a,0,1)); o=x[...,:3]*a
    return main,spark(o,q,K,gain)
