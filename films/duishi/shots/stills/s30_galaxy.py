"""第 30 段 银河正面。恒星盘、棒和气体都来自 galaxy_live.py 的动力学模拟；这里只负责发光与消光。
年老恒星偏金，刚诞生的星团偏蓝白，电离氢区发洋红，尘埃吃掉蓝光后剩下红褐。背景里的点是银晕恒星、球状星团和远方星系。
用法 python s30_galaxy.py 模拟.npz 输出.exr 宽 高 [画面宽kpc]"""
import sys, os; from pathlib import Path; D=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=shots(D)
import numpy as np, cv2; from shortkit import lumen; from shortkit.noise import *; from scipy.ndimage import map_coordinates, gaussian_filter
z=np.load(sys.argv[1]); OUT,W,H=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); FW=float(sys.argv[5]) if len(sys.argv)>5 else 40.; e=lambda k,v:float(os.environ.get(k,v))
d,age,L,star,LS=z['d'],z['age'],float(z['L']),z['star'],float(z['LS']); n=d.shape[0]; ns=star.shape[0]; w,h=W,H; px=W/FW; K=W/1920; rng=np.random.default_rng(5); T=Tex(1024,8,8); C=lambda *a:np.array(a,np.float32)
B=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),max(s,.3))
rot=np.radians(e('ROT','0')); x=((np.arange(w)+.5)/w-.5)*FW+e('CX','0'); y=-((np.arange(h)+.5)/h-.5)*FW*H/W+e('CY','0'); X0,Y0=np.meshgrid(x,y); X=X0*np.cos(rot)+Y0*np.sin(rot); Y=-X0*np.sin(rot)+Y0*np.cos(rot); r=np.hypot(X,Y)+1e-3
# 模拟网格以下的湍流：扭曲采样坐标
tx,ty=-Y/r,X/r; wa=.10*T(X,Y,1.1,1)+.050*T(X,Y,3.0,2)+.020*T(X,Y,8.,3); wb=.055*T(X,Y,1.1,4)+.030*T(X,Y,3.0,5)+.014*T(X,Y,8.,6); am=.45+.045*r; U,V=X+(tx*wa+X/r*wb)*am,Y+(ty*wa+Y/r*wb)*am
S=lambda a,L_,m,o=1,c=2e-3:map_coordinates(a,[(V/L_+.5)*m-.5,(U/L_+.5)*m-.5],order=o,mode='constant',cval=c)
ld=np.log(np.maximum(d,2e-3)); g=np.exp(S(ld,L,n)); g0=np.exp(S(gaussian_filter(ld,1.3*n/L),L,n)); con=g/np.maximum(g0,3e-3)
out_=1/(1+np.exp((r-14.6-1.3*T(X,Y,.10,2))/1.0)); fine=ridged(T,X+wa*2,Y+wb*2,2.0,5,.6,i0=2); fine2=ridged(T,X+wa*3,Y+wb*3,5.5,4,.6,i0=5)
st=gaussian_filter(star,.10*ns/LS)/(LS/ns)**2/1e8; st=map_coordinates(st,[(Y/LS+.5)*ns-.5,(X/LS+.5)*ns-.5],order=1,mode='constant')  # 恒星面密度 1e8 Msun/kpc²
far=(LS/ns)**-2/1e8*map_coordinates(gaussian_filter(star,.42*ns/LS),[(Y/LS+.5)*ns-.5,(X/LS+.5)*ns-.5],order=1,mode='constant'); mix=1/(1+np.exp(-(r-6.5)/1.5)); st=st*(1-mix)+far*mix
prof=np.bincount((r*4).astype(int).ravel(),far.ravel())/np.maximum(np.bincount((r*4).astype(int).ravel()),1); prof=np.interp(r,(np.arange(len(prof))+.5)/4,prof); ac=np.clip(far/np.maximum(prof,1e-3),.2,3)   # 恒星旋臂相对同半径平均的浓淡
warm=.125*st**.82*np.clip(ac,.3,2.2)**(1.3*mix)+2.2*np.exp(-(r/.33)**.75)+.55*np.exp(-r/.9)+.010*np.exp(-r/7.)
off=1-.013*np.clip(6/r,.4,1.2); S2=lambda a:map_coordinates(a,[(V*off/L+.5)*n-.5,(U*off/L+.5)*n-.5],order=1,mode='constant',cval=2e-3); gs=np.exp(S2(ld)); cs=gs/np.maximum(np.exp(S2(gaussian_filter(ld,1.3*n/L))),3e-3)   # 气体先在旋臂内侧被压缩成尘埃带，恒星稍后在外侧点亮
sf=np.clip(cs-1.05,0,3.5)**1.25*np.minimum(gs*2.6,1.6)*out_*(1/(1+np.exp(-(r-1.5)/.4)))   # 恒星诞生处：被压缩的气体
clump=np.exp(.85*T(X,Y,.75,3)+.70*T(X,Y,2.3,4)+.45*T(X,Y,6.5,5)-.95); blue=e('BLUE','.185')*sf*clump*(.15+1.25*fine)
pt=np.exp(1.05*T(X,Y,.30,6)+.80*T(X,Y,.85,1)+.55*T(X,Y,2.4,3)-1.0); bs=blue*pt                                  # 恒星形成断断续续：有的臂段明亮，有的已经熄灭
fray=lambda a,q:map_coordinates(a,[(np.arange(h)[:,None]+px*q*(T(X,Y,.8,2)+.6*T(X,Y,2.2,5))),(np.arange(w)[None]+px*q*(T(X,Y,.8,4)+.6*T(X,Y,2.2,7)))],order=1,mode='nearest')   # 光晕的边缘随湍流参差
lag=B(bs,.10*px)*.60+fray(B(bs,.35*px),.45)*.75*(.40+.95*fine)+fray(B(bs,1.0*px),.9)*.62*(.45+.45*fine+.45*fine2); lagd=lag; lag=lag*.62; blue=blue*.8+lag+.030*np.clip(far,0,9)**.55*ac**1.5*(.4+.9*np.clip(con-.4,0,1.8))*np.exp(-r/11.)*out_
tau=(2.3*np.clip(con-.60,0,3.2)**1.0*np.minimum(g*3.2,1.8)*(.16+1.15*fine**1.3+.45*fine2**1.6)*1.25+.28*g0)*np.clip(out_+.05,0,1); tau+=.35*np.exp(-r/1.0)*fine; cav=np.clip(S(age,L,n,c=0.),0,1); tau*=1-.8*cav; tau=(B(tau,1.0*K)*.6+B(tau,3.2*K)*.4)*e('TAU','.88')
def sample(m,p): q=p.ravel().astype(np.float64); q/=q.sum(); i=rng.choice(q.size,m,p=q); iy,ix=np.unravel_index(i,p.shape); return ix+rng.random(m),iy+rng.random(m),i
def splat(img,xs,ys,amp,sig):
    for a,b,A,s in zip(xs,ys,amp,sig):
        R=int(4*s)+2; x0,x1,y0,y1=max(int(a)-R,0),min(int(a)+R+1,w),max(int(b)-R,0),min(int(b)+R+1,h)
        if x1<=x0 or y1<=y0: continue
        gx=np.exp(-.5*((np.arange(x0,x1)+.5-a)/s)**2); gy=np.exp(-.5*((np.arange(y0,y1)+.5-b)/s)**2); img[y0:y1,x0:x1]+=A*gy[:,None]*gx[None]
def dots(N,p,al,lo,hi,seed=0): # 单像素星点：总量守恒，按幂律分配亮度
    X_,Y_,_=sample(N,p); a=np.bincount((np.minimum(Y_.astype(int),h-1)*w+np.minimum(X_.astype(int),w-1)),weights=np.minimum(rng.pareto(al,N)+lo,hi),minlength=w*h).reshape(h,w).astype(np.float32); return a
A2=K*K
ha=np.zeros((h,w),np.float32); nh=2600; hx,hy,_=sample(nh,sf**1.7*(.35+cav+.6*clump)*np.exp(-r/14)); lum=np.minimum(rng.pareto(1.15,nh)+.22,26); splat(ha,hx,hy,.16*lum**.42,np.maximum(.021*lum**.40*px,.55*K)); ha=ha*np.clip(np.exp(1.0*T(X,Y,5.,6)+.6*T(X,Y,11.,3)-.35),0,3.5)+.035*sf*clump*fine*np.exp(-r/12)
young=dots(int(26000*A2),sf**1.25*clump+1e-7,1.25,.15,60); yd=dots(int(9.0e5*A2),lagd*out_+1e-7,1.9,.35,14); yd=B(yd,.50*K); yd*=(lagd*out_).sum()/max(yd.sum(),1e-6); blue+=yd*.68      # 离开旋臂的年轻恒星：散成一颗颗星点，而不是一圈光边
ob=B(young,.55*K)*.26+B(young,1.5*K)*.22+B(young,5*K)*.35
old=dots(int(2.4e6*A2),warm+2e-5,2.6,.5,7); old=B(old,.55*K); old/=max(old[h//2-40:h//2+40].mean()/ (warm[h//2-40:h//2+40].mean()),1e-6); warm=warm*.72+old*.30
F=.13; Q=lambda q:F+(1-F)*np.exp(-q*tau)      # 盘中面的尘埃：约五分之一的星光在尘埃前面
tg=np.exp(-r/5.5)[...,None]; wc=C(1.16,.80,.44)*tg+C(.92,.86,.86)*(1-tg)
rgb=warm[...,None]*wc*np.stack([Q(.70),Q(1.12),Q(1.75)],-1)+blue[...,None]*C(.42,.70,1.32)*np.stack([Q(.62),Q(1.05),Q(1.6)],-1)+ob[...,None]*C(.72,.90,1.25)*np.stack([Q(.5),Q(.7),Q(.9)],-1)+ha[...,None]*C(1.25,.24,.46)*np.stack([Q(.35),Q(.5),Q(.6)],-1)
# 背景：银晕恒星与球状星团（向盘面集中），再往后是成千上万个远方星系
halo=np.exp(-r/16.)*.9+.35; nst=int(e('NST','15000')*A2*(FW/40)**0); s1=dots(nst,halo,1.35,.12,90); tcol=B(rng.standard_normal((h,w)).astype(np.float32),1.2)*4; tc=np.clip(.5+tcol*.5,0,1)[...,None]; col=C(1.15,.80,.52)*(1-tc)+C(.70,.88,1.25)*tc
bgs=(B(s1,.50*K)*.10+B(s1,1.3*K)*.055+B(s1,4*K)*.05)[...,None]*col; veil=.6*np.clip(1-warm.clip(0,1)*1.5,0,1)[...,None]+.4*np.exp(-tau)[...,None]
fg=np.zeros((h,w,3),np.float32)
for _ in range(int(e('NGAL','1500')*1)):
    a,b=rng.uniform(0,w),rng.uniform(0,h); s0=min(.50*(1+rng.pareto(2.6)),6.5)*K; q=rng.uniform(.22,1); p=rng.uniform(0,np.pi); Rr=int(7*s0)+2; ys=slice(max(int(b)-Rr,0),min(int(b)+Rr,h)); xs=slice(max(int(a)-Rr,0),min(int(a)+Rr,w)); yy,xx=np.mgrid[ys,xs]
    if xx.size==0: continue
    u=(xx-a)*np.cos(p)+(yy-b)*np.sin(p); v=(-(xx-a)*np.sin(p)+(yy-b)*np.cos(p))/q; rr=np.sqrt(u*u+v*v)/s0; t=rng.random(); c=C(1.1,.74,.46)*(1-t)+C(.62,.82,1.15)*t; f=np.exp(-rr)*(1+(.5*np.cos(2*np.arctan2(v,u)-2.2*np.log(rr+.2)) if s0>2.2*K else 0))+.9*np.exp(-rr*3.5); fg[ys,xs]+=(f*rng.uniform(.05,.30)*min(1.,1.6*K/s0*1.6))[...,None]*c
rgb=rgb*1.35+(bgs+fg)*veil*e('BG','1.')+C(.0030,.0036,.0062); b_=np.minimum(rgb,6).astype(np.float32); rgb=rgb+cv2.GaussianBlur(b_,(0,0),9*K)*.07+cv2.GaussianBlur(b_,(0,0),45*K)*.06
lumen.write_exr(OUT,rgb.astype(np.float32)); print('ok',np.percentile(rgb,[50,90,99,99.9]))
