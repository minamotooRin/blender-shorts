"""镜头的公共部分：变焦模糊、点光源、远方星系、下采样、嵌套合成。numpy + numba，任何机器都能跑。"""
import numpy as np, cv2
from numba import njit, prange
C=lambda *a:np.array(a,np.float32)
def sm(a,b,x): t=np.clip((np.asarray(x,np.float32)-a)/(b-a),0,1); return t*t*(3-2*t)
def blur(a,s,edge=cv2.BORDER_REFLECT): # 高斯模糊；大半径先缩小再放大。画外按镜像补：把最边上一行往外抄的话，一颗亮星压到画面边上那一两帧会被抄成一整条，柔光忽然亮好几倍
    if s<.3: return a
    if s<12: return cv2.GaussianBlur(a,(0,0),float(s),borderType=edge)
    k=2**int(np.log2(s/6)); h,w=a.shape[:2]; b=cv2.resize(a,(max(w//k,2),max(h//k,2)),interpolation=cv2.INTER_AREA); return cv2.resize(cv2.GaussianBlur(b,(0,0),float(s)/k,borderType=edge),(w,h),interpolation=cv2.INTER_LINEAR)
def down(a,W,H): return a if a.shape[1]==W else cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA)
def grid(W,H,fw,cx=0.,cy=0.): # 像素中心坐标，右为 +x，上为 +y
    px=fw/W; return np.meshgrid(((np.arange(W)+.5)*px-fw/2+cx).astype(np.float32),(H/2*px-(np.arange(H)+.5)*px+cy).astype(np.float32))
def zoomblur(a,ratio,n=None):
    """快门打开期间画面宽度放大了 ratio 倍：对不同放大率的画面求平均。平行投影下这就是准确的变焦模糊"""
    h,w=a.shape[:2]; L=np.log(ratio); m=abs(L)*w/2
    if m<.35: return a
    n=n or int(np.clip(np.ceil(m/1.6),2,24)); o=np.zeros_like(a)
    for i in range(n): s=np.exp(((i+.5)/n-.5)*L); o+=cv2.warpAffine(a,np.float32([[s,0,(1-s)*(w-1)/2],[0,s,(1-s)*(h-1)/2]]),(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
    return o/n
@njit(fastmath=True,cache=True)
def _stars(img,x,y,c,s):
    H,W=img.shape[:2]
    for i in range(len(x)):
        r=int(4*s[i])+1; j0=int(np.floor(x[i])); i0=int(np.floor(y[i]))
        if j0+r<0 or j0-r>=W or i0+r<0 or i0-r>=H: continue
        k=1/(2*s[i]*s[i]); a=k/np.pi
        for q in range(max(i0-r,0),min(i0+r+1,H)):
            gy=np.exp(-k*(q+.5-y[i])**2)
            for p in range(max(j0-r,0),min(j0+r+1,W)):
                g=a*gy*np.exp(-k*(p+.5-x[i])**2)
                for b in range(3): img[q,p,b]+=g*c[i,b]
def stars(img,x,y,c,s=.62):
    """画点光源。x,y 为像素坐标（可为小数），c (n,3) 为总光通量，s 为像差圆半径（像素）。总光通量与位置无关，移动时不闪烁"""
    x=np.asarray(x,np.float32); _stars(img,x,np.asarray(y,np.float32),np.asarray(c,np.float32),np.broadcast_to(np.asarray(s,np.float32),x.shape).copy()); return img
def spikes(img,x,y,c,L,s=.75,rot=0.):
    """衍射星芒：六道主芒加两道短芒（与韦伯相同），只给很亮的点光源；L 为长度（像素），不超过画面宽的 4%"""
    H,W=img.shape[:2]
    for i in range(len(x)):
        l=float(np.broadcast_to(L,(len(x),))[i]); r=int(l*3.2)+3; a,b=int(x[i]),int(y[i]); x0,x1,y0,y1=max(a-r,0),min(a+r+1,W),max(b-r,0),min(b+r+1,H)
        if x1<=x0 or y1<=y0 or l<1: continue
        X,Y=np.meshgrid(np.arange(x0,x1)+.5-x[i],np.arange(y0,y1)+.5-y[i]); d=np.hypot(X,Y); g=0
        for k in range(3): t=np.radians(90+60*k+rot); g=g+.30*np.exp(-(np.abs(-X*np.sin(t)+Y*np.cos(t))/s)**2)*np.exp(-d/l)/(1+d/(.10*l+3))
        t=np.radians(rot); g=g+.11*np.exp(-(np.abs(-X*np.sin(t)+Y*np.cos(t))/s)**2)*np.exp(-d/(l*.45))/(1+d/(.10*l+3)); img[y0:y1,x0:x1]+=(g[...,None]*c[i]).astype(np.float32)
    return img
def bbody(T): # 黑体颜色（线性 RGB，亮度归一）
    T=np.clip(np.asarray(T,np.float64),900,40000); l=np.array([612.,549.,465.])*1e-9; b=1/(l**5*(np.exp(np.minimum(1.4388e-2/(l*T[...,None]),600))-1)); w=1/(l**5*(np.exp(1.4388e-2/(l*6200))-1)); b=b/w; return (b/(b@np.array([.2126,.7152,.0722]))[...,None]).astype(np.float32)
def deepfield(n,seed,fw,fh):
    """远方星系的星表：0-1 位置(以画面宽为 1) 2 半光半径 3-4 方位 5 扁率 6 亮度 7-9 颜色 10 类型(0 盘 1 椭圆) 11 旋向"""
    r=np.random.default_rng(seed); G=np.zeros((n,12),np.float32); p=r.uniform(0,np.pi,n); G[:,0]=r.uniform(-fw/2,fw/2,n); G[:,1]=r.uniform(-fh/2,fh/2,n); G[:,2]=1+np.minimum(r.pareto(2.3,n),9); G[:,3]=np.cos(p); G[:,4]=np.sin(p); G[:,5]=r.uniform(.25,1,n); G[:,6]=r.pareto(1.9,n)+.35
    pal=np.array([(1.,.62,.34),(1.,.78,.55),(.62,.80,1.15),(.85,.92,1.1),(1.,.42,.18)],np.float32); G[:,7:10]=pal[r.choice(5,n,p=[.25,.25,.25,.13,.12])]*r.uniform(.85,1.15,(n,3)); G[:,10]=r.random(n)>.62; G[:,11]=np.sign(r.random(n)-.5); return G
@njit(parallel=True,fastmath=True,cache=True)
def galaxies(img,G,px,cx=0.,cy=0.,smin=.55):
    """把星表画进画面。G 的位置和半径用同一单位，px 为一个像素的大小。小于像素的星系按总光通量守恒画成软点，短轴也不许细过半个像素。
    星系的核很尖，小的在每个像素里取十六个点求平均，否则核落在像素正中还是边上，亮度能差几倍，画面一张开便一帧亮一帧暗"""
    H,W=img.shape[:2]; nb=16; hb=(H+nb-1)//nb
    for t in prange(nb):
        t0,t1=t*hb,min((t+1)*hb,H)
        for g in range(G.shape[0]):
            x=(G[g,0]-cx)/px+W/2; y=H/2-(G[g,1]-cy)/px; R=G[g,2]/px; Re=max(R,smin); f=(R/Re)**2; r=int(6*Re)+2
            if y+r<t0 or y-r>=t1 or x+r<0 or x-r>=W: continue
            e=G[g,5] if R>smin else 1-(1-G[g,5])*R/smin; big=min(max((R-2.2)/3.,0.),1.)
            k=max(e,min(.5/Re,1.)); f*=e/k; e=k; n=4 if Re*e<6 else 1
            for i in range(max(int(y-r),t0),min(int(y+r)+1,t1)):
                for j in range(max(int(x-r),0),min(int(x+r)+1,W)):
                    for a in range(n*n):
                        dx=j+(a%n+.5)/n-x; dy=-(i+(a//n+.5)/n-y); u=dx*G[g,3]+dy*G[g,4]; v=(-dx*G[g,4]+dy*G[g,3])/e; q=np.sqrt(u*u+v*v)/Re
                        if q>6: continue
                        if G[g,10]<.5:
                            I=np.exp(-1.68*(q-1))
                            if big>0: I*=1+big*(max(.2,1+.8*np.cos(2*(np.arctan2(v,u)*G[g,11]-2.4*np.log(q+.06)))*min(q,1.))-1)
                            I+=1.6*np.exp(-6.*q)
                        else: I=np.exp(-3.67*(np.sqrt(q)-1))*.6
                        I*=G[g,6]*f*min(1.,(6-q)*2)/(n*n)
                        for c in range(3): img[i,j,c]+=I*G[g,7+c]
def nest(inner,outer,R,seed=0,soft=.55,gone=1.):
    """空间套合：小尺度的画面留在它的真实位置继续缩小，大尺度的结构从画面边缘包进来。
    R：套合边界的半径（以半个画面宽为 1），由变焦决定，在世界里固定不动。边界不是正圆，外层亮的、有细节的结构会先探进来；
    两层的明暗和色彩先在大范围里对齐，再拼细节，所以看不出接缝。gone：内层最后还剩多少"""
    h,w=inner.shape[:2]; X,Y=np.meshgrid((np.arange(w)+.5-w/2)/(w/2),(np.arange(h)+.5-h/2)/(w/2)); r=np.sqrt(X*X+Y*Y)+1e-6; a=np.arctan2(Y,X); g=np.random.default_rng(seed); wob=sum(np.cos(k*a+g.uniform(0,6.28))*g.uniform(.4,1.)/k**.8 for k in (2,3,5,7,11,16))*.10
    on=1-float(sm(np.log(1.9),np.log(2.86),np.log(max(R,1e-9))))   # 套合从 R=1.30/.45≈2.89 开始：那一刻外层在四角的份额和两层明暗的互相迁就都必须是零，再随变焦放开
    if on<=0: return inner
    if R<.012: return outer      # 到这里 gone 已经乘到零，两边一样
    gone=gone*float(sm(.012,.05,R))   # 缩到几个像素以后不再留痕
    # 对齐明暗时，画外按镜像补，不能把最边上一行一直往外抄：一颗很亮的星刚压到画面边上时，会被抄成一整条亮带，四周一两帧里忽然亮起来
    sg=max(R*.16*w/2,1.5); lb=lambda im,s: blur(im,s,cv2.BORDER_REFLECT); lo=outer.mean(-1); d=lo-lb(lo.astype(np.float32),max(sg*.8,2.)); d=np.clip(d/(np.abs(d).mean()*3+1e-5),-1,1)
    q=r/R*(1+wob)+.22*d*sm(.25,.6,r/R); M=1-on*(1-(1-sm(1-soft,1.,q))*gone); M2=1-on*(1-(1-sm(.10,1.35,r/R))*gone)
    m=(r<R*1.05).astype(np.float32); k=np.maximum(lb(m,sg),.02); La=lb(inner*m[...,None],sg)/k[...,None]+1e-4; Lb=lb(outer,sg)+1e-4; Lt=np.exp(np.log(La)*M2[...,None]+np.log(Lb)*(1-M2[...,None]))
    return (inner*np.clip(Lt/La,.35,2.8)*M[...,None]+outer*np.clip(Lt/Lb,.35,2.8)*(1-M[...,None])).astype(np.float32)
