"""宇宙网的公共引擎：长城、宇宙网、TON 618 的主曝光和全貌的开头都用它，所以各段之间是同一张网。
近处直接画几百万个星系（sims/web_slices.py 取出的一层），远处换成同一层的密度图。长度单位 Mpc，右为 +x，上为 +y。
颜色有依据：星系团里以年老的红黄色椭圆星系为主，纤维上多是还在造星的蓝色星系，所以节点偏金、纤维偏蓝。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, lumen; from shortkit.lens import C, blur
MPC=3.0857e22; HS=np.array([.62,.42,.26,.15,.09])*500/256*1.45; VOID=(76.3,80.8); THICK=34.; NBAR=256**3/500.**3; BACK=.42; HOLE=42000.; FILL_=(-600.,270.)
C0=(3.2788,1.3893)   # 后发座星系团（网的原点）相对太阳的投影位置：画面中心始终是太阳
S=lambda a,b,x:float(np.clip((x-a)/(b-a),0,1)**2*(3-2*np.clip((x-a)/(b-a),0,1)))
fil,mid,gold,core=C(.17,.36,.88),C(.60,.50,.88),C(1.,.58,.22),C(1.,.85,.60)
_s=lambda g,a,b:(lambda t:t*t*(3-2*t))(np.clip((g-a)/(b-a),0,1))[...,None]
def tint(g): c=fil*(1-_s(g,.15,.75))+mid*_s(g,.15,.75); c=c*(1-_s(g,.55,1.05))+gold*_s(g,.55,1.05); return c*(1-_s(g,1.15,1.8))+core*_s(g,1.15,1.8)
def shade(m,pts,px,K,gam=2.75,gas=.30,halo=.45,PA=.12,web_=1.,soft=0.):
    """m: 面密度（平均为 1）；pts: 星系光点；px: 一个像素多少 Mpc。公式与全貌样张相同"""
    f=max(.55,.62/max(px,.02)**.30)*max(K,.4); lg=np.log10(blur(m,4.*f)*.75+blur(m,11*f)*.45+1e-3); g=np.log10(np.maximum(m,1e-3)); c=tint(lg+.12-3.4*soft); web=np.clip((g+.25)/1.9,0,1.5)**gam
    G=np.clip(blur(m,3.2*f),0,6)*.045+np.clip(blur(m,11*f),0,5)*.040+np.clip(blur(m,38*f),0,3)*.020; h=np.minimum(np.maximum(m-9,0),120); h=blur(h,6*f)*.055+blur(h,24*f)*.10
    s=blur(pts,.62*max(K,.6))*1.4+blur(pts,2.4*K)*2.2
    if soft>0: s=s/(1+soft*blur(s,5*K))   # 密得成片时压住整体，留下一粒粒星系
    o=(web*.80*web_)[...,None]*c+G[...,None]*(c*.6+fil*.4)*gas+(s*PA)[...,None]*(c*(.6+min(soft*2.2,.35))+(.4-min(soft*2.2,.35))*C(1,.95,.9))+h[...,None]*gold*halo; l=o.max(-1,keepdims=True)+1e-6; return o*(2.6*(1-np.exp(-l/2.6))/l)+C(.0020,.0028,.0066)   # 高光柔和收住，不改色相
@ti.data_oriented
class Web:
    def __init__(s,ctx,lists=('near','mid','wide'),flow=False):
        lumen.init(); s.ctx=ctx; s.disc=None; s.W,s.H,s.K=ctx.W,ctx.H,ctx.K; D=ctx.cache/'web_slices'; s.L={}
        for n in lists: a=np.vstack([s.relax(np.load(D/(n+'.npy'))),s.cluster({'near':54000,'mid':10000,'wide':2000}[n])]).astype(np.float32); f=ti.Vector.field(3,ti.f32,len(a)); f.from_numpy(a); s.L[n]=(f,len(a))
        s.acc=ti.Vector.field(5,ti.f32,(s.H,s.W)); s.st=ti.field(ti.f32,(s.H,s.W)); s.fl=ti.field(ti.f32,(s.H,s.W))
        if flow: a=np.load(D/'flow.npy'); s.nf=len(a); s.pth=ti.Vector.field(18,ti.f32,s.nf); s.pth.from_numpy(a)
        s.G=s.catalog(ctx.cache/'web_slices'/'mid.npy') if 'mid' in lists else None
        s.far={}   # 大范围的密度图，用到时才读
    def relax(s,a): # 高密处的星系早已在引力里搅匀，没有棱角；模拟的粒子插值会留下薄片的折痕，这里按密度散开
        r=np.random.default_rng(7); g=(.05+.75*np.clip((a[:,2]-.5)/1.3,0,1)**1.3).astype(np.float32); return np.concatenate([a[:,:2]+r.standard_normal((len(a),2),dtype=np.float32)*g[:,None]*(.35+1.3*r.random((len(a),1),dtype=np.float32)**2),a[:,2:]],1)
    def cluster(s,n): # 后发座星系团：把模拟里那个最大的团再收紧一些，让它是全网最亮的节点
        r=np.random.default_rng(41); R=np.minimum(.36*np.sqrt((1-r.random(n)*.985)**(-1/.72)-1),7.); a=r.uniform(0,2*np.pi,n); x,y=R*np.cos(a)*1.2,R*np.sin(a)*.85; c,q=np.cos(.35),np.sin(.35); return np.stack([x*c-y*q,x*q+y*c,np.clip(2.9-1.1*np.log10(1+R/.36)+r.normal(0,.1,n),.4,3.)],-1)
    def catalog(s,f): # 够大、能看出形状的星系：密处多是金色椭圆星系，疏处多是蓝色旋涡星系；尺寸放大约四倍，否则不到一个像素
        a=np.load(f); r=np.random.default_rng(17); a=a[r.random(len(a))<.0065*10**(.22*np.clip(a[:,2],0,2))]; n=len(a); G=np.zeros((n,12),np.float32); G[:,:2]=a[:,:2]; d=np.clip(a[:,2],-1,2.4); el=r.random(n)<np.clip(.16+.38*d,.05,.93); p=r.uniform(0,np.pi,n); G[:,2]=.020*(1+np.minimum(r.pareto(2.4,n),4.5))*np.where(el,1.+.35*np.clip(d-1,0,1.4),1.1); G[:,3]=np.cos(p); G[:,4]=np.sin(p); G[:,5]=np.where(el,r.uniform(.55,1,n),r.uniform(.22,1,n)); G[:,6]=(r.pareto(2.2,n)*.8+.5)*.30
        G[:,7:10]=np.where(el[:,None],C(1.,.70,.40)*r.uniform(.8,1.2,(n,1)),np.where(r.random(n)[:,None]<.7,C(.55,.78,1.25),C(.95,.88,.95)))*r.uniform(.9,1.1,(n,3)); G[:,10]=el; G[:,11]=np.sign(r.random(n)-.5); return G
    @ti.func
    def h(s,i,k):
        n=ti.cast(i,ti.u32)*ti.u32(2654435761)+ti.u32(k)*ti.u32(1013904223); n^=n>>15; n*=ti.u32(2246822519); n^=n>>13; n*=ti.u32(3266489917); n^=n>>16; return (ti.cast(n>>8,ti.f32)+.5)/16777216.
    @ti.func
    def put1(s,F,a,b,v):
        i=ti.cast(ti.floor(a),ti.i32); j=ti.cast(ti.floor(b),ti.i32); f=a-i; e=b-j
        if i>=0 and j>=0 and i<s.W-1 and j<s.H-1: F[j,i]+=v*(1-f)*(1-e); F[j,i+1]+=v*f*(1-e); F[j+1,i]+=v*(1-f)*e; F[j+1,i+1]+=v*f*e
    @ti.kernel
    def clear(s):
        for I in ti.grouped(s.acc): s.acc[I]=ti.Vector([0.,0.,0.,0.,0.]); s.st[I]=0.; s.fl[I]=0.
    @ti.func
    def dep(s,q,x,y,i,px,g,p0,gs,seed,cx,cy):
        a=(x-cx)/px+s.W/2-.5; b=s.H/2-(y-cy)/px-.5; I=ti.cast(ti.floor(a),ti.i32); J=ti.cast(ti.floor(b),ti.i32)
        if I>=0 and J>=0 and I<s.W-1 and J<s.H-1:
            f=a-I; e=b-J; k=0 if q[2]<0 else 1 if q[2]<.4771 else 2 if q[2]<.9542 else 3 if q[2]<1.4771 else 4
            s.acc[J,I][k]+=g*(1-f)*(1-e); s.acc[J,I+1][k]+=g*f*(1-e); s.acc[J+1,I][k]+=g*(1-f)*e; s.acc[J+1,I+1][k]+=g*f*e
            h=s.h(i,seed); p=p0*ti.pow(10.,-.30*ti.max(q[2]-.6,0.))
            if h<p*1.5: s.put1(s.st,a,b,gs*ti.min(ti.pow(p/h,.667),45.)*ti.min(1.,(1.5-h/p)*1.6))
    @ti.kernel
    def splat(s,P:ti.template(),n:ti.i32,px:ti.f32,g:ti.f32,p0:ti.f32,gs:ti.f32,seed:ti.i32,cx:ti.f32,cy:ti.f32,sg:ti.f32):
        for i in range(n):
            q=P[i]
            if sg>0.: s.dep(q,q[0],q[1],i,px,g,p0,gs,seed,cx,cy)
            else: # 另一层里不重复出现同一道长城：把它挖掉，用别处的一块补上，免得留下一个暗洞
                h=s.h(i,5)*HOLE; x=q[0]-FILL_[0]; y=q[1]-FILL_[1]
                if q[0]*q[0]+q[1]*q[1]>=h: s.dep(q,-q[0],-q[1],i,px,g,p0,gs,seed,cx,cy)
                if x*x+y*y<h: s.dep(q,-x,-y,i,px,g,p0,gs,seed,cx,cy)
    @ti.kernel
    def stream(s,px:ti.f32,t:ti.f32,P:ti.f32,p0:ti.f32,g:ti.f32):
        for i in range(s.nf):
            h=s.h(i,71)
            if h<p0*1.4:
                u0=t/P+s.h(i,72); q=s.pth[i]; v=g*ti.min(ti.pow(p0/h,.5),8.)*ti.min(1.,(1.4-h/p0)*2.5)
                for k in range(6): # 光点沿路径前进，拖出很短的一段轨迹
                    u=u0-k*.011; u-=ti.floor(u); y=u*7.999; j=ti.cast(y,ti.i32); f=y-j; x_=q[2*j]*(1-f)+q[2*j+2]*f; y_=q[2*j+1]*(1-f)+q[2*j+3]*f; b=ti.sin(3.14159*u); s.put1(s.fl,x_/px+s.W/2-.5,s.H/2-y_/px-.5,v*b*b*(1-k*.13)*.24)
    def lists(s,w): # 画面宽 w（Mpc）时用哪几份星系表，以及各占多少
        a=S(np.log(150),np.log(235),np.log(w)) if 'near' in s.L else 1.; b=S(np.log(420),np.log(690),np.log(w)) if 'wide' in s.L else 0.; o=[]
        for n,k,c in (('near',1-a,27),('mid',a*(1-b),5),('wide',b,1)):
            if n in s.L and k>1e-3: o.append((n,k,c))
        return o
    def image(s,w,cx=-C0[0],cy=-C0[1],NP=.03,flow=None,PA=.12,gas=.30,halo=.45,fg=.10):
        """画面宽 w（Mpc）的主曝光。flow=(秒, 强度)"""
        px=w/s.W; K=s.K; k1=S(np.log(90),np.log(520),np.log(w)); k0=S(np.log(16),np.log(210),np.log(w)); NP*=1-.5*S(np.log(500),np.log(1300),np.log(w)); b=0.
        if fg>0 and 'wide' in s.L: # 焦平面之外的另一层：虚成淡淡的光斑，空处因此不是死黑
            P,cnt=s.L['wide']; n0=NBAR*THICK*px*px; s.clear(); s.splat(P,cnt,px,0.,min(.0035/n0/K**2,.3),K*K,97,cx-150*min(1.,w/500),cy-62*min(1.,w/500),-1.); r=11*K; n=int(np.ceil(r))*2+1; y,x=np.mgrid[:n,:n]-n//2; k=np.clip(r+.5-np.hypot(x,y),0,1).astype(np.float32); b=cv2.filter2D(np.minimum(s.st.to_numpy(),9.),-1,k/k.sum()); b=(b*fg)[...,None]*C(.55,.66,1.)+(blur(b,40*K)*fg)[...,None]*C(.35,.42,.85)
        s.clear()
        for n,k,c in s.lists(w): P,cnt=s.L[n]; n0=NBAR*c*THICK*px*px; s.splat(P,cnt,px,k/n0,min(NP/n0/K**2,.6),k*K*K,11+c,cx,cy,1.)
        a=s.acc.to_numpy(); m=np.zeros((s.H,s.W),np.float32)
        for k in range(5): m+=blur(a[...,k],max(HS[k]/px*(1.7 if k==0 else 1.),.55))
        o=shade(m,s.st.to_numpy(),px,K,gas=gas*(.35+.65*k1)*(.12+.88*k0),halo=halo*(.10+.90*k1)*k0,PA=PA*(.55+.45*k0),web_=(.16+.84*k1)*(.03+.97*k0**1.5),soft=.16*(1-k0))+b
        d2=S(np.log(560),np.log(1150),np.log(w))
        if d2>0 and 'wide' in s.L: # 视场大了，景深也随之变大：另一层星系慢慢显出来，叠成有前后的网
            P,cnt=s.L['wide']; n0=NBAR*THICK*px*px; s.clear(); s.splat(P,cnt,px,1/n0,min(NP/n0/K**2,.6),K*K,41,cx-150,cy-62,-1.); a=s.acc.to_numpy(); m2=np.zeros((s.H,s.W),np.float32)
            for k in range(5): m2+=blur(a[...,k],max(HS[k]/px*(1.7 if k==0 else 1.),.55))
            o=o*(1-.10*d2)+blur(shade(m2,s.st.to_numpy(),px,K,PA=PA),1.6*K)*BACK*d2
        if s.G is not None and w<800: g=np.zeros_like(o); lens.galaxies(g,s.G,px,cx,cy); o=o+g*(1-.6*S(np.log(300),np.log(790),np.log(w)))*(1-S(np.log(600),np.log(800),np.log(w)))
        if flow and flow[1]>1e-3: n1=s.nf/(1800*1016)*px*px; s.stream(px,flow[0],4.6,min(.11/n1/K**2,.9),K*K); f=s.fl.to_numpy(); o+=((blur(f,.7*max(K,.6))*1.5+blur(f,3.*K)*1.6)*flow[1])[...,None]*(C(.30,.52,1.)*.75+tint(np.log10(blur(m,6*K)+1e-3))*.35)*.42
        return o
    # ---------- 更大的范围：同一层的密度图 ----------
    def pyramid(s,m,px):
        r=np.random.default_rng(3); N=r.poisson(np.clip(m,0,40)**1.2*.020); st=np.where(N>0,np.minimum(r.pareto(1.5,m.shape)+.2,45),0).astype(np.float32); a=shade(m,st,px,1.); y_,x_=np.ogrid[:a.shape[0],:a.shape[1]]; k_=np.clip((((x_-a.shape[1]/2)*px)**2+((y_-a.shape[0]/2)*px)**2)/HOLE,0,1)[...,None].astype(np.float32); b=np.roll((a*k_+np.roll(a,(int(FILL_[1]/px),int(-FILL_[0]/px)),(0,1))*(1-k_))[::-1,::-1],(int(-62/px),int(150/px)),(0,1)); a=np.ascontiguousarray(a*.9+cv2.GaussianBlur(b,(0,0),1.)*BACK,np.float32); o=[a]
        while a.shape[1]>300: a=cv2.resize(a,(a.shape[1]//2,a.shape[0]//2),interpolation=cv2.INTER_AREA); o.append(a)
        return o,px
    def wide(s,w,n):
        if n not in s.far: z=np.load(s.ctx.cache/'web_slices'/(n+'.npz')); s.far[n]=s.pyramid(z['m'].astype(np.float32),float(z['px']))
        P,px=s.far[n]; q=w/s.W/px; l=float(np.clip(np.log2(max(q,1e-3)),0,len(P)-1.001)); i=int(l); f=l-i; o=0
        for j,k in ((i,1-f),(i+1,f)):
            if k<1e-3: continue
            a=P[j]; sc=q*P[0].shape[1]/a.shape[1]/1.; sc=q/(P[0].shape[1]/a.shape[1]); z=P[0].shape[1]/a.shape[1]; M=np.float32([[sc,0,(a.shape[1]-1)/2-sc*(s.W-1)/2-C0[0]/px/z],[0,sc,(a.shape[0]-1)/2-sc*(s.H-1)/2+C0[1]/px/z]]); o=o+k*cv2.warpAffine(a,M,(s.W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
        return o
    def map(s,w): # w: Mpc
        k=S(np.log(3000),np.log(4900),np.log(w)); return s.wide(w,'far0') if k<=0 else s.wide(w,'far1') if k>=1 else s.wide(w,'far0')*(1-k)+s.wide(w,'far1')*k
    def main(s,w,T):
        """从长城一直到全貌的主曝光。w 为画面宽（Mpc），T 为秒（只管物质沿纤维缓缓流动）。
        更大的结构不是另外叠上去的一张图：定稿的全貌先以“哪里更密”的形式存在，小网在密处更亮更暖，在疏处变暗；
        拉远时小网缩成细绒，大尺度的纤维便由它们织成，从画面四周收进来，一直收成整个圆。"""
        k=S(np.log(1050),np.log(1650),np.log(w)); o=0.; f=S(np.log(330),np.log(900),np.log(w))*(1-S(np.log(900),np.log(1500),np.log(w))); v=S(np.log(6500),np.log(26000),np.log(w))
        if v<1:
            if k<1: o=s.image(w,flow=(T,f*.30) if f>0 else None)*(1-k)
            if k>0: o=o+s.map(w)*k
        if w<=700: return o
        if s.disc is None: from universe import Disc; s.disc=Disc(s.W,s.H,1600000)
        d=s.disc; D=d.DIAM/w*s.W; M=d.at(D); z=D/d.n
        if z>.8: M=blur(M,1.1*z)
        l=M.max(-1,keepdims=True)+1e-4
        if v<1: # 大尺度的明暗：小网的亮度跟着它走；它自己的光也由小网的纹理织出来
            q=S(np.log(700),np.log(3600),np.log(w)); p=S(np.log(1300),np.log(9000),np.log(w)); x=l/d.m0; G=.36+1.0*np.minimum(x,3.4)**1.1; lw=o.max(-1,keepdims=True); tx=np.clip((lw+.02)/(blur(lw,16*s.K)[...,None]+.02),.25,3.2)**.75; c=M/l; c=c/(c.mean(-1,keepdims=True)+1e-6)
            o=(o*(1+(G-1)*q)*(1+(c-1)*.6*q)*(1-.75*p)+M*tx*(1.15*p))*(1-v)
        if v>0:
            K=max(s.W/1920,.4); h=1-S(np.log(3.2e4),np.log(7.6e4),np.log(w)); g=min(D*D*.785/1.6e6*1.5,9.); I=d.at(D)
            if h>1e-3: u=d.dust(D)*(.11*h*g); I=I*(1-.30*h)+u/(1+u.max(-1,keepdims=True)/1.5)
            o=o+d.glow(I)*v
        return o
