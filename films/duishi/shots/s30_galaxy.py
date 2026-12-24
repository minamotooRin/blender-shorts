"""第 30 段 银河正面。气体与空腔来自 galaxy_hydro.py 的流体模拟；恒星盘、棒、年轻星团、电离氢区和尘埃消光在此合成。
用法 python s30_galaxy.py 模拟.npz 输出.exr 宽 高 [画面宽kpc]"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
import numpy as np; from shortkit import lumen; from shortkit.noise import *; from scipy.ndimage import map_coordinates, gaussian_filter
z=np.load(sys.argv[1]); OUT,W,H=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); FW=float(sys.argv[5]) if len(sys.argv)>5 else 44.
d,age,L=z['d'],z['age'],float(z['L']); n=d.shape[0]; px=W/FW; rng=np.random.default_rng(5); T=Tex(1024,8,8)
SS=1; w,h=W*SS,H*SS; x=(np.arange(w)+.5)/w*FW-FW/2; y=((np.arange(h)+.5)/h-.5)*-FW*H/W; X,Y=np.meshgrid(x,y); r=np.hypot(X,Y)+1e-3; th=np.arctan2(Y,X)
# 小尺度湍流：沿盘面剪切方向扭曲采样坐标，补足模拟网格以下的细节
tx,ty=-Y/r,X/r; wa=.10*T(X,Y,1.3,1)+.045*T(X,Y,3.6,2)+.018*T(X,Y,9.,3); wb=.05*T(X,Y,1.3,4)+.028*T(X,Y,3.6,5)+.013*T(X,Y,9.,6)
def S(a,dx=0.): 
    U=X+(tx*wa+X/r*wb)*(.35+.05*r); V=Y+(ty*wa+Y/r*wb)*(.35+.05*r); return map_coordinates(a,[(V/L+.5)*n-.5,(U/L+.5)*n-.5],order=1,mode='constant',cval=2e-3)
ld=np.log(np.maximum(d,2e-3)); bg=np.exp(gaussian_filter(ld,1.1*n/L)); g=np.exp(S(ld)); g0=S(bg); con=g/np.maximum(g0,2e-3)  # 相对周围的压缩程度
edge=1/(1+np.exp((r-13.2-.8*T(np.cos(th)*3,np.sin(th)*3,.5,2))/1.1)); fine=ridged(T,X+wa*2,Y+wb*2,2.2,5,.6,i0=2)
bar=np.radians(28+4); c,s_=np.cos(bar),np.sin(bar); xb,yb=X*c+Y*s_,-X*s_+Y*c
old=gaussian_filter(ld,.45*n/L); arm=np.exp(S(old))/np.maximum(g0,2e-3)
disc=np.exp(-r/2.9); warm=.50*disc*(.72+.42*np.clip(arm-.6,0,2.2))*edge+.62*np.exp(-((np.abs(xb)/3.7)**2.6+(np.abs(yb)/1.05)**2.0)**.6*1.35)+1.35*np.exp(-((xb/1.0)**2+(yb/.72)**2)**.42*1.9)+2.2*np.exp(-r/.10)+.010*np.exp(-r/6.)
sf=np.clip(con-1.15,0,3.2)**1.35*np.exp(-r/6.2)*edge*(1/(1+np.exp(-(r-1.6)/.4)))
clump=np.exp(.75*T(X,Y,1.1,3)+.60*T(X,Y,3.,4)+.4*T(X,Y,8.,5)-.75)
blue=.30*sf*clump*(.35+.9*fine); gl=gaussian_filter(blue,.16*px)*.55+gaussian_filter(blue,.55*px)*.75; blue=blue+gl+.040*np.exp(-r/6.)*edge*(.45+.8*np.clip(con-.5,0,2))
# 尘埃：压缩气体，柱密度略偏向旋臂内缘
tau=(1.75*np.clip(con-.72,0,3.0)**1.15*(.22+1.35*fine**1.4)*np.exp(-r/7.5)*2.1+.10*g0)*edge+.5*np.exp(-r/.8)*fine
cav=np.clip(S(age),0,1); tau*=1-.75*cav
def sample(m,p):
    q=p.ravel()/p.sum(); i=rng.choice(q.size,m,p=q); iy,ix=np.unravel_index(i,p.shape); return ix+rng.random(m),iy+rng.random(m)
def splat(img,xs,ys,amp,sig): # 逐个高斯
    for a,b,A,s in zip(xs,ys,amp,sig):
        R=int(4*s)+2; x0,x1,y0,y1=max(int(a)-R,0),min(int(a)+R+1,w),max(int(b)-R,0),min(int(b)+R+1,h)
        if x1<=x0 or y1<=y0: continue
        gx=np.exp(-.5*((np.arange(x0,x1)+.5-a)/s)**2); gy=np.exp(-.5*((np.arange(y0,y1)+.5-b)/s)**2); img[y0:y1,x0:x1]+=A*gy[:,None]*gx[None]
ha=np.zeros((h,w),np.float32); nh=1500; hx,hy=sample(nh,sf**1.6*(.4+cav)); lum=np.minimum(rng.pareto(1.25,nh)+.25,18); sg=(.020*lum**.36)*px*SS; splat(ha,hx,hy,.050*lum**.45,np.maximum(sg,.6)); ha*=np.clip(np.exp(.9*T(X,Y,6.,6)-.3),0,3)
ob=np.zeros((h,w),np.float32); no=5200; ox,oy=sample(no,sf**1.3*clump+1e-6); lo=np.minimum(rng.pareto(1.3,no)+.2,30); splat(ob,ox,oy,.085*lo**.8,np.full(no,.62*W/1920))
gr=np.zeros((h,w),np.float32); ng=int(1.1e6*W*H/2.07e6); gx_,gy_=sample(ng,(warm*.9+blue*1.4)*np.exp(-.6*tau)+2e-4); np.add.at(gr,(np.minimum(gy_.astype(int),h-1),np.minimum(gx_.astype(int),w-1)),np.minimum(rng.pareto(2.4,ng)+.4,6)); gr=gaussian_filter(gr,.55*W/1920); gr/=max(gr.mean(),1e-6)
base=warm+blue; warm=warm*(.90+.10*np.clip(gr/(gaussian_filter(gr,6)+.05),0,4)); 
k=lambda q:np.exp(-q*tau); f=.42 # 盘中面两侧各一半，尘埃在中间：前一半不受消光
A=lambda q:f*.55+(1-f*.55)*k(q)
R=warm*1.0*A(.78)+blue*.62*A(.78)+ob*.80*A(.6)+ha*1.00*A(.45); G=warm*.76*A(1.02)+blue*.80*A(1.02)+ob*.93*A(.8)+ha*.26*A(.6); B=warm*.50*A(1.32)+blue*1.12*A(1.32)+ob*1.25*A(1.)+ha*.36*A(.7)
rgb=np.stack([R,G,B],-1).astype(np.float32)
# 极远处的背景星系：小而暗
for _ in range(90):
    a,b=rng.uniform(0,w),rng.uniform(0,h); s0=rng.uniform(.5,1.5)*W/1920*(1+rng.pareto(4)); q,p=rng.uniform(.3,1),rng.uniform(0,np.pi); Rr=int(6*s0)+2; yy,xx=np.mgrid[max(int(b)-Rr,0):min(int(b)+Rr,h),max(int(a)-Rr,0):min(int(a)+Rr,w)]
    if xx.size==0: continue
    u=(xx-a)*np.cos(p)+(yy-b)*np.sin(p); v=(-(xx-a)*np.sin(p)+(yy-b)*np.cos(p))/q; rgb[yy,xx]+=(np.exp(-np.sqrt(u*u+v*v)/s0)*rng.uniform(.01,.07))[...,None]*np.array([1.,.82,.62])*rng.uniform(.7,1.3)
lumen.write_exr(OUT,rgb*1.25); print('ok',rgb.mean((0,1)),np.percentile(rgb,[50,99,99.9]))
