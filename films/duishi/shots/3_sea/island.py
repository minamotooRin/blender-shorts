"""父岛：画面宽 600 米到 2 万米。地形是 1 米精度的真实高程，林冠、岩壁、房屋和街道取自空中写真，全都放进同一轮西北偏西、25 度高的月亮下面；浪只在迎着涌浪的礁石和岬角上碎开；灯沿真实的道路和码头亮起来。鲸在岛的西南方约 5 公里，始终在画面中心。
Isles 是一组可复用的着色函数，海的纹理一段也用它画小笠原群岛。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, tix; from shortkit.tix import v2, v3, v4, sat, ss, mix, noise2, fbm2, fbm2l, ridge2, worley2, tex2c
import nightsea, pelagic, whale_motion as wm
LOOK={'island':[[0,{'ev':.65,'contrast':1.15,'sat':1.}],[9.3,{'ev':.95,'contrast':1.14,'sat':1.}]]}
SIMS={'isles':{'script':'sims/isles.py','args':['{cache}/chichijima_dem.npz','{cache}/island_raw.npz','{cache}/isles.npz'],'makes':'isles.npz','needs':['chichijima_dem','island_raw']},'chichijima_dem':{'script':'tools/fetch_terrain.py','args':[],'makes':'chichijima_dem.npz'},'island_raw':{'script':'tools/fetch_island.py','args':[],'makes':'island_raw.npz','needs':['chichijima_dem']},'whale_wake':{'script':'sims/whale_wake.py','args':['{cache}/whale_wake.npz'],'makes':'whale_wake.npz','deps':['shots/stills/s16_whales.py','shots/2_whale/humpback.py','shots/2_whale/whale_motion.py']}}
C=lens.C; KL=.62      # 月光下陆地与浪花的亮度，相对海面
COL=np.float32([[1.,.60,.27],[1.,.68,.34],[1.,.93,.78]])      # 窗光、暖色街灯、码头的白灯
def mips(a,n): # 逐级缩小一半：画面张开时按像素大小取用，山脊和街道不闪
    o=[np.asarray(a,np.float32)]
    for _ in range(n-1): h,w=o[-1].shape[:2]; o.append(cv2.resize(o[-1],(w//2,h//2),interpolation=cv2.INTER_AREA))
    return [tix.field(q,True) for q in o]
_M={}
@ti.data_oriented
class Isles:
    def isles_setup(s,cache,skip=0):
        """skip：最细的一级里略去几层（海的纹理和地球用不着 2 米）"""
        k=next((k for k in sorted(_M) if k<=skip),None)
        if k is not None: s.lm,s.gl,s.mp,s.nm=_M[k]; return      # 父岛、海的纹理和地球共用同一份，不重复占显存
        z=np.load(cache/'isles.npz'); s.lm=z['lamps']; s.gl=[]; s.mp=[]; s.nm=[]
        for k,n in ((0,5),(1,4),(2,3)):
            q=[z[c+str(k)].astype(np.float32) if c+str(k) in z.files else None for c in 'abc']
            if q[1] is not None: q[1][...,3]*=q[1][...,:3].sum(-1)      # 亮起的时刻按亮度加权，缩小以后仍是对的
            m=skip if k==0 else 1 if k==2 else 0
            for _ in range(m): q=[a if a is None else cv2.resize(a,(a.shape[1]//2,a.shape[0]//2),interpolation=cv2.INTER_AREA) for a in q]
            g=z['g'+str(k)]; s.gl.append((float(g[0]),float(g[1]),float(g[2]*2**m),float(g[2]*g[3]),float(g[2]*g[4]))); s.nm.append(n-m); s.mp.append([None if a is None else mips(a,n-m) for a in q])
        del z; _M[skip]=(s.lm,s.gl,s.mp,s.nm)
    @ti.func
    def mip(s,k:ti.template(),j:ti.template(),u,v,p): # 第 k 级网格的第 j 张图，相邻两级缩图之间按像素大小插值
        o=v4(0.,0.,0.,0.); l=ti.max(ti.min(ti.log(ti.max(p,1e-3)/s.gl[k][2])/.6931472,s.nm[k]-1.),0.)
        for i in ti.static(range(s.nm[k])):
            w=1-ti.abs(l-i)
            if w>0: o+=w*tex2c(s.mp[k][j][i],u,v)
        return o
    @ti.func
    def isle_maps(s,x,y,p):
        """三级网格叠起来：最细的只在像素小于四十米时用。返回 a 陆地、b 灯火、c 海浪（见 sims/isles.py）"""
        a=v4(0.,0.,0.,0.); b=v4(0.,0.,0.,0.); c=v4(0.,0.,0.,1.)
        for k in ti.static((2,1,0)):
            g=s.gl[k]; u=(x-g[0])/g[3]; v=(g[1]-y)/g[4]; e=ti.min(ti.min(u,1-u)*g[3],ti.min(v,1-v)*g[4])
            if e>0:
                w=ss(0.,(60.,900.,8000.)[k],e)*(1. if k==2 else 1-ss((14.,90.,0.)[k],(44.,210.,0.)[k],p))
                if w>0:
                    a+=(s.mip(k,0,u,v,p)-a)*w; c+=(s.mip(k,2,u,v,p)-c)*w
                    if ti.static(k<2): b+=(s.mip(k,1,u,v,p)-b)*w
                    else: b*=1-w
        return a,b,c
    @ti.func
    def surface(s,X,Y,p,c,L,G,S,t,gain,ng):
        """把一处海面和岛合起来。c 是开阔海面的颜色；涌浪在岛的附近按绕射折射后的波峰画，背着涌浪的一侧水面平、映不出碎光，所以更暗更匀"""
        n=noise2(v2(X,Y)/820.+v2(t*.004,0.),77)+.5*noise2(v2(X,Y)/330.,78); ph=6.2831853*(S[3]/150.-t*.105+.10*noise2(v2(X,Y)/520.,79)); A=1-S[2]; c*=mix(v3(1.,1.,1.),v3(.36,.40,.50)*(.62+.38*A),ng); c*=1+ng*A*(.05+.17*sat(.15+1.1*n))*ti.cos(ph)*ss(40.,12.,p); c+=v3(.010,.088,.104)*(S[1]*mix(1.,.34,ng)*gain)
        c+=v3(.40,.52,.60)*(S[0]*KL*.62); return c*(1-L[3])+v3(L[0],L[1],L[2])+G*.55
    @ti.func
    def isle(s,x,y,px,t,T=99.):
        """t：海浪的钟；T：灯火的钟（“父岛”一段开头起算的秒数）。返回 陆地颜色（已乘覆盖率）与覆盖率，灯火照出的光，(碎浪, 浅滩, 涌浪被挡住多少, 波峰走过的路程)"""
        a,b,c=s.isle_maps(x,y,px); q=v2(x,y); lu=b[0]+b[1]+b[2]; on=b[3]/(lu+1e-9); glow=v3(b[0],b[1],b[2])*ss(on-.05,on+.30,T); f=0.
        if c[0]>.004: # 碎浪：每一道波峰走到浅处就碎开，亮一下，往后拖成渐散的泡沫；波峰按绕射折射后的路程一道道来，所以沿岸此起彼伏，没有一圈同时发白
            n1=fbm2l(q/42.,95,px/42.,4); n2=fbm2l(q/13.,97,px/13.,4,.62); u=ti.math.fract(c[2]/-150.+t*.105+.22*n1); pu=ss(0.,.10,u)*ti.exp(-2.7*u); pu=mix(pu,.36,ss(18.,60.,px)); f=sat(c[0]*(.22+1.6*pu)*ti.max(.30+1.15*sat(.5+.95*n1)+1.1*n2,0.))
        return v4(a[0]*KL,a[1]*KL,a[2]*KL,a[3]),glow,v4(f,c[1],1-c[3],c[2])
def swell_clock(film,t): # 海浪的钟。t：“父岛”一段开头起算的秒数。与上一段套合的时候浪同速，随后才加快
    return float(1.6*(film.key['migration']['seconds']+t)+6.4*np.where(t<1,0,np.where(t<3,(t-1)**2/4,t-2)))
def night(w): return float(lens.sm(np.log(1100.),np.log(5200.),np.log(w)))      # 拉到岛的尺度，海面随之沉进月夜：近处的海是被荧光和水下的光照亮的，远处只剩月光
def town(out,lm,px,K,t,a=1.):
    """一盏盏看得见的灯：先是灯头本身，再是空气里极淡的一圈光。地面和水面被照亮的部分在 isles 的 b 图里。前三盏与配乐对拍，亮起时多闪一下。B：画幅比 1080p 大多少倍，光点跟着变大，总光量按面积补足"""
    H,W=out.shape[:2]; B=max(K,1.); x,y=lm[:,0]/px+W/2,H/2-lm[:,1]/px; k=(x>-20)&(x<W+20)&(y>-20)&(y<H+20)&(t>=lm[:,4]-1e-4)
    if a<=0 or not k.any(): return
    i=np.nonzero(k)[0]; d=np.maximum(t-lm[i,4],0); I=lm[i,2]*np.where(i<3,1.5+5.*np.exp(-d/.8),1-.6*np.exp(-d/.10)); A=(COL[lm[i,3].astype(int)]*(I*min((9./(px*B))**.9,5.)*B*B*1.15*a)[:,None]).astype(np.float32); o=np.zeros_like(out); lens.stars(o,x[i],y[i],A,max(.78*B,1.4/px)); out+=o+lens.blur(o,max(22/px,1.7*K))*.46+lens.blur(o,max(85/px,4*K))*.30+lens.blur(o,max(320/px,10*K))*.20
@ti.data_oriented
class Island(nightsea.NightSea,Isles):
    PATCH=.36
    def extra(s): s.isles_setup(s.ctx.cache)
    @ti.kernel
    def sea(s,px:ti.f32,ox:ti.f32,oy:ti.f32,sub:ti.f32,t:ti.f32,plk:ti.f32,gain:ti.f32,T:ti.f32,ng:ti.f32):
        for y,x in s.img:
            a=v3(0.,0.,0.); p=px/s.SS
            for sy in range(s.SS):
                for sx in range(s.SS):
                    u=x+(sx+.5)/s.SS; v=y+(sy+.5)/s.SS; X=u*px-px*s.W/2; Y=px*s.H/2-v*px; L,G,S=s.isle(X,Y,p,t,T); a+=s.surface(X,Y,p,s.water(X+ox,Y+oy,p,sub*(1-.55*S[2]),t,plk,1-.93*ss(700.,1800.,p*s.SS*s.W),u/s.W,v/s.H)*gain,L,G,S,t,gain,ng)
            s.img[y,x]=a/(s.SS*s.SS)
    def frame(s,t,w):
        px=w/s.W; W,H=s.W,s.H; m=s.ctx.film.key['migration']['seconds']; tau=swell_clock(s.ctx.film,t)
        sub=s.bands(tau,px/s.SS); lw=np.log(w); gain=float(1-.45*lens.sm(np.log(900.),np.log(1.8e4),lw)); plk=float(1-lens.sm(np.log(1200.),np.log(9e3),lw)); T=s.T0+m+t; o=pelagic.off(T)-pelagic.off(wm.tref(s.ctx.film))
        A=s.lights(m+t,T,tau,w,o,plk,1.); s.sea(px,float(o[0]),float(o[1]),sub,tau,plk,gain,t,night(w)); out=s.img.to_numpy(); q=T-max(t,0)+float(np.clip(t,0,3)-np.clip(t,0,3)**3/9*(1-np.clip(t,0,3)/6))      # 母子的动作在头三秒里慢慢停住：那时鲸只剩几个像素，之后就用同一张
        if s.sprite is None or abs(s.sprite[0]-q)>1e-4: s.sprite=(q,s.whales(q))
        out=s.paste(out,s.sprite[1],w,gain); out=out*(1-A[...,3:])+A[...,:3]*gain; town(out,s.lm,px,s.K,t); b=np.minimum(out,5); return (out+lens.blur(b,W*.006)*.06+lens.blur(b,W*.03)*.05).astype(np.float32)
make=Island
