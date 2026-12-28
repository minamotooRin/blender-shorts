"""由真实地形和影像预先算出月夜里的父岛：陆地在月光下的样子、灯火照亮的地方、海浪怎样绕着岛走、在哪里碎开。
用法 python sims/isles.py 粗地形.npz 精细数据.npz 输出.npz
三级网格：G0 父岛与南岛 2 米；G1 连兄岛、弟岛 8 米；far 小笠原各岛 136 米。每级三张四通道图：
  a 陆地的月夜颜色（已乘覆盖率）和覆盖率
  b 灯火照出的颜色（已乘地面反照率）和亮起的时刻（相对“父岛”一段开头的秒数）
  c 碎浪（多年平均的位置乘上这一夜涌浪的强弱）、浅滩的水色、波峰走过的等效路程（米）、涌浪强弱
月亮在西北偏西 290 度、高 25 度。林冠和岩壁的细部取自空中写真：先除掉写真自带的日照明暗，只留下十几米以内的纹理。"""
import sys, numpy as np, cv2, scipy.ndimage as nd; from pathlib import Path; from numba import njit, prange; from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parents[1]; AZ,EL=np.radians(290),np.radians(25); M=np.array([np.sin(AZ)*np.cos(EL),np.cos(AZ)*np.cos(EL),np.sin(EL)]); SW=np.array([np.sin(np.radians(298)),np.cos(np.radians(298))])      # 月亮的方向；涌浪从东南偏东来，往西北偏西去
LAM=150.      # 深水里涌浪的波长（米）
KEYS=((2546.,-1458.,1.9,1.,6.2,4.),(4001.,2231.,2.1,1.,6.9,6.5),(4279.,1935.,2.6,1.,7.5,6.5))      # 与配乐对拍的三盏：南岛鲨鱼池湾里靠岸过夜的小船（空中写真里那儿正停着一条），小曲海边路口，小港。列同 lamps 的返回值
B=lambda a,s:cv2.GaussianBlur(a,(0,0),s) if s>.2 else a
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def seacov(water,h,p):
    """水面多边形里只有连着外海的才算海；河和水库算陆地，另记下来画得暗一些。没有高程的地方不会是陆地"""
    w=water.astype(np.float32)/255; m=(w>.5).astype(np.uint8); k=max(int(round(26/p)),2); o=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))); lb,n=nd.label(o); e=np.unique(np.r_[lb[0],lb[-1],lb[:,0],lb[:,-1]]); core=np.isin(lb,e[e>0]).astype(np.uint8); core=cv2.dilate(core,np.ones((k+1,k+1),np.uint8)); land=cv2.dilate((h>.25).astype(np.uint8),np.ones((5,5),np.uint8)); return (1-w*core)*land,w*(1-core)
@njit(parallel=True,fastmath=True)
def moonlit(h,p,mx,my,te):
    """每一点看得见月亮的多少：朝月亮一路走过去，被更高的地方挡住就在影子里；离得越远，影子的边越虚"""
    H,W=h.shape; o=np.ones((H,W),np.float32)
    for i in prange(H):
        for j in range(W):
            z=h[i,j]; d=p*1.2; v=1.
            while d<1500.:
                x=j+mx*d/p; y=i-my*d/p; a=int(x); b=int(y)
                if x<0 or y<0 or a>=W-1 or b>=H-1: break
                f=x-a; g=y-b; q=(h[b,a]*(1-f)+h[b,a+1]*f)*(1-g)+(h[b+1,a]*(1-f)+h[b+1,a+1]*f)*g; t=(z+d*te-q)/(.35+d*.012)*.5+.5
                if t<v:
                    v=t
                    if v<=0: v=0.; break
                if z+d*te>330.: break
                d+=p*.9+d*.035
            o[i,j]=v*v*(3-2*v)
    return o
@njit(parallel=True,fastmath=True)
def skyview(h,p):
    H,W=h.shape; o=np.empty((H,W),np.float32); n=12
    for i in prange(H):
        for j in range(W):
            s=0.
            for k in range(n):
                a=6.28318*k/n; c=np.cos(a); q=np.sin(a); m=0.; d=p*1.5
                while d<700.:
                    x=int(j+c*d/p+.5); y=int(i-q*d/p+.5)
                    if x<0 or y<0 or x>=W or y>=H: break
                    m=max(m,(h[y,x]-h[i,j])/d); d*=1.5
                s+=1/(1+m*m)      # 天穹被地平线遮去一部分以后剩下的
            o[i,j]=s/n
    return o
@njit(fastmath=True)
def sweep(T,n,p,fix,it): # 波峰走过的等效路程：快速扫掠解 |∇T|=n，n 是水浅以后波慢下来的倍数
    H,W=T.shape
    for r in range(it):
        for sy,sx in ((1,1),(1,-1),(-1,-1),(-1,1)):
            for i in (range(H) if sy>0 else range(H-1,-1,-1)):
                for j in (range(W) if sx>0 else range(W-1,-1,-1)):
                    if fix[i,j]: continue
                    a=min(T[i,max(j-1,0)],T[i,min(j+1,W-1)]); b=min(T[max(i-1,0),j],T[min(i+1,H-1),j]); f=n[i,j]*p; t=min(a,b)+f if abs(a-b)>=f else .5*(a+b+np.sqrt(2*f*f-(a-b)**2))
                    if t<T[i,j]: T[i,j]=t
    return T
def exposure(land,p):
    """涌浪能从多宽的方向直接到这里：主方向两侧各六十度里，被岛挡住的那些方向扣掉"""
    k=max(int(round(32/p)),1); L=cv2.resize(land,None,fx=1/k,fy=1/k,interpolation=cv2.INTER_AREA); q=p*k; H,W=L.shape; o=np.zeros((H,W),np.float32); S=0.
    for a in np.radians(np.arange(-60,61,8)):
        c,s=np.cos(a),np.sin(a); d=np.array([SW[0]*c-SW[1]*s,SW[0]*s+SW[1]*c]); w=np.cos(a)**4; v=np.zeros((H,W),np.float32); r=q
        while r<16000: v=np.maximum(v,cv2.warpAffine(L,np.float32([[1,0,d[0]*r/q],[0,1,-d[1]*r/q]]),(W,H))); r+=q*.8
        o+=w*(1-np.clip(v*1.6,0,1)); S+=w
    return cv2.resize(B(o/S,1.),(land.shape[1],land.shape[0]),interpolation=cv2.INTER_LINEAR)
def land_look(h,p,cov,alb,tex,roof=None):
    """月夜里的陆地。反照率乘月光与天光，再收成接近黑的冷灰；夜里人眼几乎看不见颜色，只留一点原来的冷暖"""
    m=h+np.clip(tex-1,-.6,1.)*(1.5 if p<4 else 0.); gy,gx=np.gradient(m,-p,p); n=np.sqrt(1+gx*gx+gy*gy); lam=np.clip((-gx*M[0]-gy*M[1]+M[2])/n,0,1); vis=moonlit(h.astype(np.float32),p,M[0]/np.cos(EL),M[1]/np.cos(EL),np.tan(EL)); s=skyview(cv2.resize(h,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),p*2) if p<4 else skyview(h,p); s=cv2.resize(s,(h.shape[1],h.shape[0]),interpolation=cv2.INTER_LINEAR)
    a=alb*np.clip(tex,.45,2.2)[...,None]; y=a@np.float32([.30,.59,.11]); a=(y[...,None]*.80+a*.20); E=(1.28*lam**1.45*vis)[...,None]*np.float32([1.50,1.90,2.12])+(s**1.6)[...,None]*np.float32([.056,.098,.158]); return (a*E).astype(np.float32)
def lamps(raw,h,cov,p,g):
    """灯：街灯沿真实道路排开，有房子的地方才密；码头边是一排白一些的灯；每座房子窗下漏出一点光。全部落在陆地或码头上。返回 x、y、强弱、色别、亮起时刻、离地高"""
    r=np.random.default_rng(12); b=raw['bxy']; b=b[b[:,2]>12]; bt=cKDTree(b[:,:2]); at=lambda a,x,y:a[np.clip(((g[1]-y)/p).astype(int),0,a.shape[0]-1),np.clip(((x-g[0])/p).astype(int),0,a.shape[1]-1)]; C=[]
    k=0
    for n in raw['roadn']:
        q=raw['road'][k:k+n]; k+=n; w=int(q[0,2])
        if w>=8 or n<2: continue
        d=np.r_[0,np.cumsum(np.hypot(*np.diff(q[:,:2],axis=0).T))]; s=np.arange(r.uniform(0,6),d[-1],6.); x,y=np.interp(s,d,q[:,0]),np.interp(s,d,q[:,1])
        if len(s): dens=np.array([len(i) for i in bt.query_ball_point(np.stack([x,y],-1),75.)]); C+=[(a,c,30. if e>=5 and w%4>0 else 40. if e>=4 else 75. if e>=1 else 9e9,(1.15 if w%4>1 else 1. if w%4>0 else .7),0) for a,c,e in zip(x,y,dens)]
    D=cv2.distanceTransform((cov>.5).astype(np.uint8),cv2.DIST_L2,3)*p; i,j=np.nonzero((D>2.5)&(D<5.5)&(h<4.6)&(cv2.blur(np.abs(cv2.Laplacian(h,cv2.CV_32F)),(9,9))<.5)); X,Y=g[0]+(j+.5)*p,g[1]-(i+.5)*p; e=np.array([len(i) for i in bt.query_ball_point(np.stack([X,Y],-1),170.)]); nd_=at(raw['_ndvi'],X,Y); z=(e>=6)&(nd_<.33); C+=[(a,c,46.,1.5,1) for a,c in zip(X[z],Y[z])]
    C=[C[i] for i in r.permutation(len(C))]; C.sort(key=lambda c:-c[4]); P=[]; cell={}
    for a,c,s,I,t in C: # 彼此至少隔开各自的间距
        if s>1e3 or at(cov,np.array([a]),np.array([c]))[0]<.6: continue
        u,v=int(a//25),int(c//25)
        if any((a-q[0])**2+(c-q[1])**2<min(s,q[2])**2 for i in range(-3,4) for j in range(-3,4) for q in cell.get((u+i,v+j),())): continue
        cell.setdefault((u,v),[]).append((a,c,s)); P.append((a,c,I*np.exp(r.normal(0,.30)),1.+(r.random()<.12) if t==0 else 2.,6.5 if t==0 else 9.))
    for a,c,s in b:
        if r.random()<.55 and at(cov,np.array([a]),np.array([c]))[0]>.6: t=r.uniform(0,6.28); q=np.sqrt(s)*.55+1.5; P.append((a+q*np.cos(t),c+q*np.sin(t),.10+.22*min(s/300.,1.5)*r.random(),0. if r.random()<.82 else 2.,2.6))
    P=np.array(P); P=P[at(cov,P[:,0],P[:,1])>.5]; n=len(P)
    o=TIN(np.abs(P[:,0]),np.abs(P[:,1])); on=np.clip(o-.10+.30*r.random(n),7.7+.25*r.random(n),9.1); P=np.c_[P[:,:4],on,P[:,4]]; q=np.array(KEYS); P=P[np.min([np.hypot(P[:,0]-a[0],P[:,1]-a[1]) for a in q],0)>18]; return np.concatenate([q,P]).astype(np.float32)
def TIN(x,y): # 进到画面里的时刻（“父岛”一段开头起算的秒数）：灯都在刚进画面的时候亮
    sys.path.insert(0,str(HERE.parents[1])); from shortkit.stage import Film; f=Film(HERE); t0=f.key['island']['t0']; t=np.linspace(5,12,200); w=np.array([f.width(t0+a) for a in t]); return np.interp(np.maximum(2*x,2*y*16/9),w,t)
COL=np.float32([[1.,.60,.27],[1.,.68,.34],[1.,.93,.78]])      # 窗光、暖色街灯、码头的白灯
def glow(L,cov,alb,roof,p,g):
    """灯照亮的地面。每盏灯按离地的高度往四周减弱，亮处有街道、有墙脚；屋顶在灯的上面，暗得多，所以看得出一栋一栋。水面反不回多少光，只有近岸一层薄薄的暖色"""
    H,W=cov.shape; E=np.zeros((H,W,3),np.float32); t=np.full((H,W),9.,np.float32); n=int(110/p); y,x=np.mgrid[-n:n+1,-n:n+1]*p; r2=x*x+y*y
    for hz in np.unique(L[:,5]):
        q=L[L[:,5]==hz]; a=np.zeros((H,W,3),np.float32); i=np.clip(((g[1]-q[:,1])/p).astype(int),0,H-1); j=np.clip(((q[:,0]-g[0])/p).astype(int),0,W-1); np.add.at(a,(i,j),q[:,2:3]*COL[q[:,3].astype(int)]); k=(hz**3/(r2+hz*hz)**1.5+.016*hz/np.sqrt(r2+hz*hz)*np.exp(-r2/60.**2)).astype(np.float32); k*=np.clip(1-np.sqrt(r2)/(n*p),0,1); f=nd.zoom(k,1) ; F=[cv2.filter2D(a[...,c],-1,f,borderType=cv2.BORDER_CONSTANT) for c in range(3)]; E+=np.stack(F,-1)
    T=cKDTree(L[:,:2]); near=E.max(-1)>1e-4; i,j=np.nonzero(near); _,k=T.query(np.stack([g[0]+(j+.5)*p,g[1]-(i+.5)*p],-1),workers=4); t[near]=L[k,4]
    A=alb*(1-.72*roof[...,None])+.05; A=A*cov[...,None]+np.float32([.062,.072,.078])*(1-cov[...,None]); return (E*A).astype(np.float32),t
def waves(cov,s2,foam,p,g):
    """涌浪。水深由影像里蓝绿两个波段的衰减估出（只到二十来米，再深按深水算）；浅处波慢下来，波峰随之弯向岸边，被岛挡住的一侧只剩绕过来的余波。影像只到北纬 27.03 度，再往南的浅滩和碎浪渐渐收掉。碎浪的位置取三十几个晴天里近红外白浪的平均，再乘上这一夜东南偏东来的涌浪在当地的强弱"""
    H,W=cov.shape; w=1-cov; wd=B(w,14/p)**6; b,gn=s2[...,0].astype(np.float32),s2[...,1].astype(np.float32); sea=(w>.99)&(B(cov,160/p)<1e-3); d2,d3=np.median(b[sea][::97]),np.median(gn[sea][::97]); fill=lambda a,s:B(a*wd,s)/np.maximum(B(wd,s),1e-6); f3=np.where(wd>.8,gn,fill(gn,18/p)); f2=np.where(wd>.8,b,fill(b,18/p)); sh=np.clip((f3-d3-25)/950,0,1); far=cv2.distanceTransform((cov<.5).astype(np.uint8),cv2.DIST_L2,5)*p; yy=(g[1]-(np.arange(H)+.5)*p)[:,None]; sh=sh*(1-sm(1500.,3200.,far))*sm(-2200.,-1500.,yy); z=np.where(sh>.01,np.clip(-np.log(np.maximum(sh,1e-3))/(2*.085),.8,30),45.); z=B(z.astype(np.float32),10/p)
    T0=2*np.pi*LAM/9.81; k=np.full(z.shape,2*np.pi/LAM); 
    for _ in range(30): k=.5*k+.5*(4*np.pi**2/T0/9.81)/np.tanh(k*z)
    n=(k*LAM/2/np.pi).astype(np.float64); n=np.where(cov>.5,14.,n); y,x=np.mgrid[:H,:W]; ph0=(x*SW[0]-y*SW[1])*p; fix=np.zeros((H,W),bool); fix[:,-1]=fix[-1]=True; T=np.where(fix,ph0,1e12); T=sweep(T.astype(np.float64),n,p,fix,3); q=np.minimum(T,ph0+4000)
    A=exposure(cov.astype(np.float32),p); f=foam.astype(np.float32); f=np.maximum(f-cv2.resize(cv2.erode(cv2.resize(B(f,60/p),None,fx=.1,fy=.1,interpolation=cv2.INTER_AREA),np.ones((9,9))),(W,H)),0); f=np.where(wd>.75,f,fill(f,12/p)); f=np.clip(f-.028,0,1)*(1-sm(500.,1300.,far))*sm(-2200.,-2060.,yy); f=np.clip(f*3.4,0,1)*(.10+.90*np.clip(A*1.25,0,1)**1.1); return np.stack([f*(w>.02),sh**.8,q,A],-1).astype(np.float32)
def main():
    z=np.load(sys.argv[1]); raw=dict(np.load(sys.argv[2])); o={}; g0,g1=tuple(raw['G0']),tuple(raw['G1']); lum=lambda a:a.astype(np.float32)@np.float32([.11,.59,.30])
    s2=raw['s2'].astype(np.float32)/1e4; nd1=(s2[...,3]-s2[...,2])/(s2[...,3]+s2[...,2]+1e-3); H0,W0=int(g0[4]),int(g0[3]); X,Y=np.meshgrid(((g0[0]+(np.arange(W0)+.5)*g0[2]-g1[0])/g1[2]-.5).astype(np.float32),((g1[1]-g0[1]+(np.arange(H0)+.5)*g0[2])/g1[2]-.5).astype(np.float32)); up=lambda a:cv2.remap(a.astype(np.float32),X,Y,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    (c1,r1),(c0,r0)=seacov(raw['water1'],raw['h1'],g1[2]),seacov(raw['water0'],raw['h0'],g0[2]); wl=B(c1,1.)**4+1e-4; alb1=np.stack([B(s2[...,i]*wl,2.)/B(wl,2.) for i in (2,1,0)],-1); alb1=np.where(c1[...,None]>.97,s2[...,2::-1],alb1).clip(.004,.6)      # 岸边一格混着水，用岸上的补
    print('G0 陆地',float(c0.sum()*g0[2]**2/1e6),'平方公里，最高',float((raw['h0']*c0).max())); h0=np.where(c0>.02,np.maximum(raw['h0'],.4),0).astype(np.float32); h1=np.where(c1>.02,np.maximum(raw['h1'],.4),0).astype(np.float32); h0=np.where(raw['fine0'],h0,B(h0,2.))
    t0=lum(raw['photo0'])+3; t0=t0/B(t0*np.maximum(c0,.02),8.)*B(np.maximum(c0,.02),8.); t1=lum(raw['photo1'])+3; t1=t1/B(t1*np.maximum(c1,.02),2.5)*B(np.maximum(c1,.02),2.5); a0=up(alb1).clip(.004,.6)*(1-.8*r0[...,None]); raw['_ndvi']=up(nd1); roof=raw['roof0'].astype(np.float32)/255
    L0=land_look(h0,g0[2],c0,a0,t0.clip(.3,2.6)); L1=land_look(h1,g1[2],c1,alb1,t1.clip(.4,2.)); lm=lamps(raw,h0,c0,g0[2],g0); E0,on0=glow(lm,c0,a0*t0.clip(.4,2.4)[...,None],roof,g0[2],g0); print('灯',len(lm),'盏')
    v=waves(c1,raw['s2'],raw['foam'],g1[2],g1); v0=up(v); s=cv2.GaussianBlur(1-c0,(0,0),1.); v0[...,0]=np.where(c0<.98,v0[...,0],0)
    o['a0']=np.concatenate([L0*c0[...,None],c0[...,None]],-1); o['b0']=np.concatenate([E0,on0[...,None]],-1); o['c0']=v0; o['a1']=np.concatenate([L1*c1[...,None],c1[...,None]],-1); o['c1']=v; q=np.zeros((*c1.shape,4),np.float32); q[...,3]=9.; r=cv2.resize(o['b0'],None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); i=int(round((g1[1]-g0[1])/g1[2])); j=int(round((g0[0]-g1[0])/g1[2])); q[i:i+r.shape[0],j:j+r.shape[1]]=r; o['b1']=q; o['g0']=raw['G0']; o['g1']=raw['G1']; o['lamps']=lm
    a=z['far'].astype(np.float32); gx0,gy0,pf=z['far_g']; m=(a>2).astype(np.uint8); lb,n=nd.label(m); sz=np.bincount(lb.ravel()); c=((sz>=3)[lb]&(lb>0)).astype(np.float32); c=B(c,.6); hf=np.where(c>.02,np.maximum(a,1),0); Lf=land_look(hf,float(pf),c,np.full((*c.shape,3),.045,np.float32)*np.float32([.8,1.1,.6]),np.ones_like(c)); A=exposure(c,float(pf)); s=np.clip(B(c,1.2)*1.6,0,.35)*(1-c); o['a2']=np.concatenate([Lf*c[...,None],c[...,None]],-1); y,x=np.mgrid[:c.shape[0],:c.shape[1]]; o['c2']=np.stack([np.clip(B(c,.8)*(1-c)*2,0,1)*.10*A,s,(gx0+x*pf-g1[0])*SW[0]+(gy0-y*pf-g1[1])*SW[1],A],-1).astype(np.float32); o['g2']=np.array([gx0,gy0,pf,c.shape[1],c.shape[0]])
    o={k:v.astype(np.float16) if k[0] in 'ab' else v for k,v in o.items()}; np.savez(sys.argv[3],**o); print({k:v.shape for k,v in o.items()})
if __name__=='__main__': main()
