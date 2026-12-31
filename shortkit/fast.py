"""提速用的公共小工具：大半径高斯、一遍算完的统一成像。只换算法，不换画面；与原来写法的差见 films/duishi/tools/bench.py --diff，远小于成片 10 比特的一级。"""
import functools, numba, numpy as np, cv2
from numba import njit, prange
def _fold(i,n,edge): # 画外的行列号按镜像折回来
    if edge==cv2.BORDER_REFLECT: m=i%(2*n); return np.where(m<n,m,2*n-1-m)
    m=i%(2*n-2); return np.where(m<n,m,2*n-2-m)
def gauss(a,s,edge=cv2.BORDER_REFLECT_101,fine=8.):
    """高斯模糊，结果与 cv2.GaussianBlur 对浮点图的相同。后者按 ±4σ 逐点求和，σ 上百像素时一遍要乘九百多个数；这里 σ 大时先按面积平均缩小 k 倍，在小图上模糊，再三次插值放回来，
    缩小时带来的一点展宽从 σ 里扣掉，小图上 σ 仍不小于 fine 个像素。画外的部分先由原图镜像补足再缩小，所以画幅不必整除"""
    s=float(s); k=int(s//fine)
    if k<2: return cv2.GaussianBlur(a,(0,0),s,borderType=edge)
    h,w=a.shape[:2]; r=int(np.ceil(4*s/k))+3; H,W=-(-h//k),-(-w//k); sm=lambda y,x:cv2.resize(a[np.ix_(y,x)],(len(x)//k,len(y)//k),interpolation=cv2.INTER_AREA)
    yi,xi=_fold(np.arange(-r*k,(H+r)*k),h,edge),_fold(np.arange(-r*k,(W+r)*k),w,edge); L=r*k; b=np.empty((H+2*r,W+2*r)+a.shape[2:],np.float32); h0,w0=h//k,w//k
    b[r:r+h0,r:r+w0]=cv2.resize(a[:h0*k,:w0*k],(w0,h0),interpolation=cv2.INTER_AREA); b[:r]=sm(yi[:L],xi); b[r+h0:]=sm(yi[L+h0*k:],xi); b[r:r+h0,:r]=sm(yi[L:L+h0*k],xi[:L]); b[r:r+h0,r+w0:]=sm(yi[L:L+h0*k],xi[L+w0*k:])
    b=cv2.GaussianBlur(b,(0,0),float(np.sqrt((s/k)**2-(1-1/k**2)/12)),borderType=cv2.BORDER_REPLICATE)[r-3:r+H+3,r-3:r+W+3]
    return cv2.resize(b,((W+6)*k,(H+6)*k),interpolation=cv2.INTER_CUBIC)[3*k:3*k+h,3*k:3*k+w]
# ---------- 统一成像，逐像素一遍算完 ----------
_B=4096      # 色调曲线查表：每个二倍区间分这么多格，格内线性插值，相对误差千万分之一以下
_LO,_HI=-24,16      # 表从 2^-24 到 2^16；更暗的画出来都是零，更亮的都是一（表的格号由浮点数的尾数前 12 位给出，_B 不能改）
@functools.lru_cache(64)
def _curve(con): # 反差、胶片肩部、伽马合成一条曲线
    a=np.exp2(_LO+np.arange((_HI-_LO)*_B+2)//_B)*(1+(np.arange((_HI-_LO)*_B+2)%_B)/_B); a=.18*(np.maximum(a,1e-6)/.18)**con; v=np.clip(a*(2.51*a*.62+.03)*.62/(a*.62*(2.43*a*.62+.59)+.14),0,1); return (v**(1/2.2)).astype(np.float32)
@functools.lru_cache(4)
def _vignette(h,w,vig): # 暗角只和到中心的距离有关，做成按距离平方查的表
    n=8192; m=1.+(h/w)**2; r=np.sqrt(np.arange(n+2)/n*m); return (1-vig*np.clip(r-.35,0,1)**1.6).astype(np.float32),np.float32(n/m)
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _develop(a,h1,h2,h3,o,ev,halo,sat,T,V,kv,LO,HI):
    H,W=a.shape[:2]; one=np.float32(1); lo=np.float32(2.**LO); hi=np.float32(2.**HI*.99999); z=np.float32(0); k0,k1,k2,k3,ev,sat=np.float32(1-halo),np.float32(halo*.5),np.float32(halo*.3),np.float32(halo*.2),np.float32(ev),np.float32(sat); g0,g1,g2=np.float32(.2126),np.float32(.7152),np.float32(.0722); u=np.float32(1/2048)
    for y in prange(H):
        yy=((y-H/2)/W*2)**2; bits=np.empty(1,np.float32); ib=bits.view(np.int32)
        for x in range(W):
            q=(((x-W/2)/W*2)**2+yy)*kv; i=int(q); f=np.float32(q-i); g=V[i]*(one-f)+V[i+1]*f
            r0=(max(a[y,x,0],z)*ev*k0+h1[y,x,0]*k1+h2[y,x,0]*k2+h3[y,x,0]*k3)*g; r1=(max(a[y,x,1],z)*ev*k0+h1[y,x,1]*k1+h2[y,x,1]*k2+h3[y,x,1]*k3)*g; r2=(max(a[y,x,2],z)*ev*k0+h1[y,x,2]*k1+h2[y,x,2]*k2+h3[y,x,2]*k3)*g
            l=r0*g0+r1*g1+r2*g2
            for c in range(3):
                v=r0 if c==0 else r1 if c==1 else r2; bits[0]=min(max(l+(v-l)*sat,lo),hi); e=ib[0]; j=(((e>>23)-127-LO)<<12)+((e&0x7fffff)>>11); f=np.float32(e&0x7ff)*u; o[y,x,c]=T[j]*(one-f)+T[j+1]*f      # 浮点数的指数和尾数直接就是表里的格号
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _grain(v,g,k):
    H,W=g.shape; k=np.float32(k); a=np.float32(.3); b=np.float32(1.);      # 近黑处留一点底，只够把渐变打散、不出色带
    one=np.float32(1); z=np.float32(0); t=np.float32(1/3)
    for y in prange(H):
        for x in range(W):
            m=(v[y,x,0]+v[y,x,1]+v[y,x,2])*t; d=g[y,x]*k*(a+b*np.sqrt(max(m*(one-m),z)))
            for c in range(3): v[y,x,c]=min(max(v[y,x,c]+d,z),one)
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _u16(v,o):
    H,W=v.shape[:2]; k=np.float32(65535); h=np.float32(.5)
    for y in prange(H):
        for x in range(W):
            for c in range(3): o[y,x,c]=np.uint16(v[y,x,c]*k+h)
def u16(v): o=np.empty(v.shape,np.uint16); _u16(v,o); return o
@functools.lru_cache(2)
def film_grain(h,w,seed):
    """颗粒。粗细随画幅走；画幅大于 1920 时把振幅补到“缩回 1920 宽来看”与 1080p 一样重"""
    s=.55*w/1920+.2; g=np.random.default_rng(seed).standard_normal((h,w)).astype(np.float32); g=cv2.GaussianBlur(g,(0,0),s); g/=g.std(); k=w/1920
    if k>1: d=np.arange(int(np.ceil(k))); d=(d[:,None]-d)**2; g*=np.float32(1/np.exp(-d/(4*s*s)).mean())      # 横竖两个方向的相关各开一次方，乘起来正好是这一个数
    return g
def develop(a,ev,halo,contrast,vig,sat):
    a=np.ascontiguousarray(a,np.float32); h,w=a.shape[:2]; b=np.clip(a*np.float32(2**ev),0,12); H=[gauss(b,w*s,fine=4. if s<.005 else 8.) for s in (.0025,.009,.03)]; V,kv=_vignette(h,w,vig); o=np.empty((h,w,3),np.float32); _develop(a,*[np.ascontiguousarray(x) for x in H],o,2**ev,halo,sat,_curve(contrast),V,kv,_LO,_HI); return o
# ---------- 镜头里的公共动作 ----------
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _zoom(a,o,S):
    """几次曝光的平均，S 是各次的放大率。同一次曝光里，一行只落在两行之间，横向的格号每行都一样，所以先把格号算好，再逐行两两插值；画外按镜像取"""
    H,W,C=a.shape; n=len(S); inv=np.float32(1/n); cx=(W-1)/2; cy=(H-1)/2; X=np.empty((2,n,W),np.int32); F=np.empty((n,W),np.float32)
    for i in prange(n):
        for x in range(W):
            u=S[i]*(x-cx)+cx; j=int(np.floor(u)); F[i,x]=u-j
            for e in range(2): k=j+e; k=-1-k if k<0 else k; k=2*W-1-k if k>W-1 else k; X[e,i,x]=min(max(k,0),W-1)*C
    for y in prange(H):
        r=np.zeros(W*C,np.float32); t=np.empty(W*C,np.float32); R=o[y].reshape(-1)
        for i in range(n):
            v=S[i]*(y-cy)+cy; j=int(np.floor(v)); g=np.float32(v-j); k=j+1; j=-1-j if j<0 else j; j=2*H-1-j if j>H-1 else j; k=-1-k if k<0 else k; k=2*H-1-k if k>H-1 else k; A=a[min(max(j,0),H-1)].reshape(-1); B=a[min(max(k,0),H-1)].reshape(-1)
            for q in range(W*C): t[q]=A[q]+(B[q]-A[q])*g
            for x in range(W):
                p=X[0,i,x]; p1=X[1,i,x]; f=F[i,x]
                for c in range(C): r[x*C+c]+=t[p+c]+(t[p1+c]-t[p+c])*f
        for q in range(W*C): R[q]=r[q]*inv
def zoom(a,S): a=np.ascontiguousarray(a,np.float32); b=a if a.ndim==3 else a[...,None]; o=np.empty_like(b); _zoom(b,o,np.asarray(S,np.float64)); return o.reshape(a.shape)
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _stars(img,x,y,c,s,nb):
    """点光源。高斯横竖可分，每颗星只算一行、一列的指数，再相乘；画面分成横带，各线程只管自己那一带，不会抢同一个像素"""
    H,W=img.shape[:2]; n=len(x)
    for t in prange(nb):
        t0=t*H//nb; t1=(t+1)*H//nb; gx=np.empty(W+2,np.float32)
        for i in range(n):
            r=int(4*s[i])+1; i0=int(np.floor(y[i]))
            if i0+r<t0 or i0-r>=t1: continue
            j0=int(np.floor(x[i]))
            if j0+r<0 or j0-r>=W: continue
            k=1/(2*s[i]*s[i]); a=k/np.pi; p0=max(j0-r,0); p1=min(j0+r+1,W); c0,c1,c2=c[i,0],c[i,1],c[i,2]
            for p in range(p0,p1): gx[p-p0]=np.exp(-k*(p+.5-x[i])**2)
            for q in range(max(i0-r,t0),min(i0+r+1,t1)):
                gy=np.float32(a*np.exp(-k*(q+.5-y[i])**2)); u0=gy*c0; u1=gy*c1; u2=gy*c2
                for p in range(p0,p1): g=gx[p-p0]; img[q,p,0]+=g*u0; img[q,p,1]+=g*u1; img[q,p,2]+=g*u2
def stars(img,x,y,c,s): # 没几颗星时不分带，省得开线程比画星还久
    n=numba.get_num_threads(); _stars(img,x,y,c,s,1 if n<2 or float(np.sum((4*s+1)**2))<3e4 else max(1,min(n*4,img.shape[0]//32)))
# ---------- 空间套合 ----------
@functools.lru_cache(4)
def _polar(h,w,seed): # 到画面中心的距离，和边界不圆的程度。只和画面大小、种子有关，一段衔接里算一次就够
    g=np.random.default_rng(seed); K=[(k,g.uniform(0,6.28),g.uniform(.4,1.)/k**.8) for k in (2,3,5,7,11,16)]; r=np.empty((h,w),np.float32); q=np.empty((h,w),np.float32); _polar_(r,q,np.array(K)); return r,q
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _polar_(r,q,K):
    h,w=r.shape
    for i in prange(h):
        for j in range(w):
            x=(j+.5-w/2)/(w/2); y=(i+.5-h/2)/(w/2); z=np.sqrt(x*x+y*y)+1e-6; a=np.arctan2(y,x); s=0.
            for n in range(K.shape[0]): s+=np.cos(K[n,0]*a+K[n,1])*K[n,2]
            r[i,j]=z; q[i,j]=z*(1+s*.10)
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _mean3(a,o):
    for i in prange(a.shape[0]):
        for j in range(a.shape[1]): o[i,j]=(a[i,j,0]+a[i,j,1]+a[i,j,2])/np.float32(3)
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _mask(a,r,lim,m,o):
    for i in prange(a.shape[0]):
        for j in range(a.shape[1]):
            v=np.float32(1. if r[i,j]<lim else 0.); m[i,j]=v
            for c in range(3): o[i,j,c]=a[i,j,c]*v
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _absmean(lo,b):
    s=0.
    for i in prange(lo.shape[0]):
        t=0.
        for j in range(lo.shape[1]): t+=abs(lo[i,j]-b[i,j])
        s+=t
    return s/lo.size
@njit(fastmath=True,nogil=True,inline='always',cache=True)
def _sm(a,b,x): t=min(max((x-a)/(b-a),0.),1.); return t*t*(3-2*t)
@njit(fastmath=True,nogil=True,parallel=True,cache=True)
def _nest(A,B,r,rq,lo,bl,dn,k,La,Lb,R,on,gone,soft,o):
    for i in prange(A.shape[0]):
        for j in range(A.shape[1]):
            z=r[i,j]/R; d=min(max((lo[i,j]-bl[i,j])/dn,-1.),1.); q=rq[i,j]/R+.22*d*_sm(.25,.6,z)
            M=1-on*(1-(1-_sm(1-soft,1.,q))*gone); M2=1-on*(1-(1-_sm(.10,1.35,z))*gone); kk=max(k[i,j],np.float32(.02))
            for c in range(3):
                la=La[i,j,c]/kk+1e-4; lb=Lb[i,j,c]+1e-4; t=np.exp(np.log(la)*M2+np.log(lb)*(1-M2)); o[i,j,c]=A[i,j,c]*min(max(t/la,.35),2.8)*M+B[i,j,c]*min(max(t/lb,.35),2.8)*(1-M)
def nest(A,B,R,on,gone,seed,soft,sg,blur):
    A,B=np.ascontiguousarray(A,np.float32),np.ascontiguousarray(B,np.float32); h,w=A.shape[:2]; r,rq=_polar(h,w,seed); lo=np.empty((h,w),np.float32); m=np.empty((h,w),np.float32); t=np.empty_like(A)
    _mean3(B,lo); bl=blur(lo,max(sg*.8,2.)); dn=_absmean(lo,bl)*3+1e-5; _mask(A,r,R*1.05,m,t); k=blur(m,sg); La=blur(t,sg); Lb=blur(B,sg); _nest(A,B,r,rq,lo,bl,dn,k,La,Lb,R,on,gone,soft,t2:=np.empty_like(A)); return t2
