"""眼底：从一根视杆的膜盘端面，一路退到眼底缩进瞳孔。单位微米，画面宽 0.4 微米到 2.6 厘米，全程是同一个世界、同一条代码路径，没有任何叠化。
由远到近：一根根立着的视杆和它们脚下的反光膜（端面 z≈0，往下三十多微米）、神经网（z≈10–40）、轴突束（z≈60）、血管（z≈70–130）。镜头是一只离得很近的广角，沿正中的轴往后退，
近处的东西大而虚、退得快，远处的小而清楚，层与层之间有真正的视差；退到比它们高以后它们才从四边进来。视杆用解析的光线步进，神经和血管由 tissue.py 沿视线积分。
颜色从正中 0.2 微米以外才开始有（比可见光波长小的地方谈不上颜色），所以是从画面边缘包进来的；照明就是鲸眼那一段瞳孔里的那团光，从头到尾是同一团。
细到分辨不出的结构按面积平均并入下一级质感，不闪烁，也不靠虚焦收场。Fundus.draw(T,w) 也供鲸眼那一段使用。
依据：视杆端面与切迹、反光膜的多边形细胞和暗点（毛细血管穿过反光膜处）、中央无血管区、血红蛋白吸收光谱；光子命中与电信号的亮度是转译。"""
import os, numpy as np, cv2, taichi as ti
from shortkit import lumen, lens; from shortkit.noise import Tex, fbm as nfbm; from shortkit.stage import Shot, Ctx, Inner, detail; from shortkit.relief import *; from tissue import Tissue, KAPPA
LOOK={'colour':[[0,{'ev':.88,'contrast':1.18,'sat':1.}],[2.5,{'ev':.9,'contrast':1.18,'sat':1.0833}],[3.,{'ev':.9,'contrast':1.18,'sat':1.1}]],'rods':[[0,{'ev':.9,'contrast':1.18,'sat':1.1}],[5.,{'ev':.9,'contrast':1.24,'sat':1.05}]],'neurons':[[0,{'ev':.9,'contrast':1.24,'sat':1.05}],[4.5,{'ev':.9,'contrast':1.24,'sat':.86}]],'capillaries':[[0,{'ev':.9,'contrast':1.24,'sat':.86}],[1.6,{'ev':.9,'contrast':1.24,'sat':.86}],[4.,{'ev':.9,'contrast':1.13,'sat':.97}]]}      # 开头与“信号级联”的收尾相同，末尾与鲸眼相同，中间反差略大；蓝绿色在血管一带最满，这里把饱和度压低一些
SIMS={'neurons':{'script':'sims/neurons.py','args':['{cache}/neurons.npz'],'makes':'neurons.npz'},'capillaries':{'script':'sims/capillaries.py','args':['{cache}/capillaries.npz'],'makes':'capillaries.npz'}}
OD=(13200.,-7000.)      # 视神经乳头：神经纤维和血管都朝它汇拢，它自己藏在瞳孔缘后面
def beat(T,P=1.5): # 心跳：流速与走过的路程
    x=np.linspace(50,100,25001); q=x%P; v=.16+2.9*(q/.10)*np.exp(1-q/.10)+.55*np.exp(-((q-.55)/.14)**2); F=np.cumsum(v)*(x[1]-x[0]); return float(np.interp(T,x,v)),float(np.interp(T,x,F))
def push(P,r0,r1): # 中央凹：前面几层往四周让开，正中留出一块不规则的空地。越远挤压越少
    for a in (0,4):
        r=np.hypot(P[:,a],P[:,a+1])+1e-6; th=np.arctan2(P[:,a+1],P[:,a]); q=r0*(1+.16*np.sin(2*th+.7)+.11*np.sin(3*th+2.1)+.06*np.sin(5*th+4.)); k=1+q*np.exp(-r/r1)/r; P[:,a]*=k; P[:,a+1]*=k
        if P.shape[1]<8: break
    return P
sm_=lambda x,a,b:np.clip((x-a)/(b-a),0,1)
pit=lambda x,y:np.clip((np.hypot(x,y)*(1+.15*np.sin(2*np.arctan2(y,x)+.7)+.10*np.sin(3*np.arctan2(y,x)+2.1))-42)/75.,0,1)**.6      # 正中那块空地的边：细枝在这里收尾
def fair(G,m=3,n=14,sort=True): # 每条血管先按路程排好、逐段等分，再把折点磨圆；分叉处的端点不动
    G=G[np.lexsort((G[:,8],G[:,10]))] if sort else G; f=(np.arange(m)/m)[None,:,None]; a,b=G[:,None,:4],G[:,None,4:8]; P=(a+(b-a)*f).reshape(-1,4); Q=(a+(b-a)*(f+1/m)).reshape(-1,4); o=np.repeat(G,m,0); o[:,:4],o[:,4:8]=P,Q; l,h=np.repeat(G[:,8],m),np.repeat(G[:,9],m); k=np.tile(np.arange(m),len(G))/m; o[:,8]=l+(h-l)*k; o[:,9]=l+(h-l)*(k+1/m)
    j=(o[1:,10]==o[:-1,10])&(np.abs(o[1:,0]-o[:-1,4])+np.abs(o[1:,1]-o[:-1,5])<1.)       # 第 i 段末端与第 i+1 段起点相接
    for _ in range(n): x=o[:-1,4:6][j]; y=.25*o[:-1,0:2][j]+.5*x+.25*o[1:,4:6][j]; t=o[:-1,4:6].copy(); t[j]=y; o[:-1,4:6]=t; t=o[1:,0:2].copy(); t[j]=y; o[1:,0:2]=t
    return o.astype(np.float32)
# 噪声写成真正的函数调用，不在每个用到的地方展开：着色器很长，展开以后要编译好几分钟
_n3,_n2=noise3,noise2; REAL={}
def real(f): REAL[f.__name__]=f; return ti.real_func(f)
def fresh(): # Taichi 重新初始化以后，这些函数要重新登记
    for k,f in REAL.items(): globals()[k]=ti.real_func(f)
@real
def noise3(p:v3,s:ti.i32)->ti.f32: return _n3(p,s)
@real
def noise2(p:v2,s:ti.i32)->ti.f32: return _n2(p,s)
@real
def _F3L(p:v3,s:ti.i32,px:ti.f32,n:ti.i32,g:ti.f32)->ti.f32: # 与 tix.fbm3l 相同
    r=0.; a=1.; f=1.
    for o in range(n):
        w=sat(1.6-px*f*3.2)
        if w>0.: r+=a*w*noise3(turn(p*f,o)+ti.cast(o,ti.f32)*v3(7.13,3.71,5.17),s+o)
        a*=g; f*=2.03
    return r
@real
def _F2L(p:v2,s:ti.i32,px:ti.f32,n:ti.i32,g:ti.f32)->ti.f32:
    r=0.; a=1.; f=1.
    for o in range(n):
        w=sat(1.6-px*f*3.2)
        if w>0.: r+=a*w*noise2(rot2(p*f,o*2.4)+ti.cast(o,ti.f32)*v2(7.13,3.71),s+o)
        a*=g; f*=2.03
    return r
@real
def worley2(p:v2,s:ti.i32,jit:ti.f32)->v3: # (F1, F2, 最近点编号)；与 tix.worley2 相同，写成循环
    i=ti.floor(p); I=i.cast(ti.i32); a=9.; b=9.; h=0.
    for m in range(9):
        x=m%3-1; y=m//3-1; q=i+v2(x,y)+.5+(v2(rnd2(I[0]+x,I[1]+y,s),rnd2(I[0]+x,I[1]+y,s+1))-.5)*jit-p; e=q.norm()
        if e<a: b=a; a=e; h=rnd2(I[0]+x,I[1]+y,s+2)
        elif e<b: b=e
    return v3(a,b,h)
@ti.func
def fbm3(p,s,n,g=.5): return _F3L(p,s,0.,n,g)
@ti.func
def fbm3l(p,s,px,n,g=.5): return _F3L(p,s,px,n,g)
@ti.func
def fbm2l(p,s,px,n,g=.5): return _F2L(p,s,px,n,g)
sm=lambda a,b,x:float(lens.sm(a,b,x)); lg=np.log; mix_=lambda a,b,t:a+(b-a)*t
CW,CX=.470,1.72      # 正中这一小片（微米）沿用“信号级联”里那些分子的真实位置，所以从上一段过来，蛋白一颗都不换。CX：同一片膜接着往外铺，铺满整张膜盘；四周的视杆也用它，各转一个角度
def spread(C): # 上一段只铺了 470×280 纳米，这里照同样的规矩（片区、双排、疏密）往外铺满，原有的分子留在原地
    class Wide(C):
        def setup(s):
            super().setup(); g=np.random.default_rng(77); X0=Y0=CX*515; M=s.M; q0=10; d=lambda P:(np.abs(P[:,0])/235)**8+(np.abs(P[:,1])/140)**8+.16*np.sin(P[:,0]*.13+1.7*np.sin(P[:,1]*.09))+.12*np.sin(P[:,1]*.21+1.3*np.sin(P[:,0]*.07+2.)); seeds=[]
            for p in g.uniform(-1,1,(9000,2))*(X0+60,Y0+60):
                if (abs(p[0])>285 or abs(p[1])>190) and all((p[0]-q[0])**2+(p[1]-q[1])**2>98**2 for q in seeds): seeds.append(p)
            seeds=np.array(seeds); an=g.uniform(0,np.pi,len(seeds)); A=np.concatenate([seeds,np.array([(0,0),(118,42),(-126,30),(70,-98),(-62,-105),(-30,112),(205,-60),(-215,-70),(190,110),(-190,125)],float)]); an=np.r_[an,.32,1.35,-.5,2.4,.9,1.9,.1,1.6,.7,2.7]; O=[]; from scipy.spatial import cKDTree; tr=cKDTree(A); import cascade
            for q,(x0,y0) in enumerate(A):
                i,j=[a.ravel() for a in np.meshgrid(np.arange(-17,18),np.arange(-36,37),indexing='ij')]
                for m in (0,1):
                    u=i*8.4+(1.85 if m else -1.85)+.55*np.sin(j*.23+i*1.7+q)+.30*np.sin(j*.61+i*2.9); v=j*3.85+(1.9 if m else 0)+i*.35+.6*np.sin(i*2.1+q)+.35*np.sin(j*.47+i); u=u+.0022*(1 if q%2 else -1)*v*v; c,z=np.cos(an[q]),np.sin(an[q]); x=x0+u*c-v*z; y=y0+u*z+v*c; e,k=tr.query(np.stack([x+cascade.warp(x,y,.4),y+cascade.warp(y,x,2.1)],-1),k=2); gap=e[:,1]-e[:,0]
                    nz=np.sin(x*.045+q)+np.sin(y*.052+1.7*q)+.7*np.sin((x+y)*.083+q)+.6*np.sin((x-y)*.11)+.5*np.sin(x*.19+1.3*np.sin(y*.15)); pr=np.clip((gap-2)/16,0,1)*np.clip((nz+.35)/1.1,0,1); ok=(k[:,0]==q)&((g.random(len(x))<.93*pr)|(g.random(len(x))<.10)); O.append(np.stack([x[ok],y[ok],np.full(ok.sum(),an[q]+(np.pi if m else 0)),np.full(ok.sum(),q%10)],-1))
            O=np.concatenate(O); O[:,:2]+=g.normal(0,.34,(len(O),2)); O=O[(np.abs(O[:,0])<X0)&(np.abs(O[:,1])<Y0)&(d(O)>.70)]; k=d(M)<=.70; k[0]=True; O=O[cKDTree(M[k,:2]).query(O[:,:2])[0]>3.6]; n=len(O); add=lambda a,b:np.concatenate([a[k],b]); r3=cascade.rot3; tl=g.normal(0,.24,(n,2)); yw=g.normal(0,.95,n)
            wd=g.normal(0,1,(n,3,3)); wd*=np.array([.75,1.35,2.3])[None,:,None]/np.linalg.norm(wd,axis=-1,keepdims=True); wa=g.normal(0,1,(n,3,3)); wa*=np.array([.34,.24,.17])[None,:,None]/np.linalg.norm(wa,axis=-1,keepdims=True)
            for nm,b in (('ph',g.uniform(0,6.28,(n,6))),('var',g.integers(1,9,n)),('Rm',np.stack([r3(tl[i,0],tl[i,1],yw[i]) for i in range(n)])),('sz',np.clip(g.normal(.96,.075,n),.80,1.14)),('dz',np.clip(g.normal(0,.36,n),-.8,.9)),('wd',wd),('wp',g.uniform(0,6.28,(n,3))),('wa',wa),('an',1+g.normal(0,.075,(n,3))),('tone',np.clip(g.normal(.5,.27,n),0.,1.))): setattr(s,nm,add(getattr(s,nm),b))
            s.M=add(M,O); f=[p for p in g.uniform(-1,1,(300,2))*(X0,Y0) if abs(p[0])>235 or abs(p[1])>140]; s.Pp=np.concatenate([s.Pp,f]); s.Rp=list(s.Rp)+[r3(*g.normal(0,.35,2),g.uniform(0,6.28)) for _ in f]
    return Wide
class Core:
    """膜盘正中这一片蛋白：就是“信号级联”那一段的画面，接着往下演。画面宽到两三微米、一个蛋白只剩两三个像素以前，每一帧都照这一刻重画，所以换到这一段时没有哪个分子忽然停住；
    再往后它们的动静已经看不出来，钟匀匀地慢下来，停在最后一刻，那一刻的画面存成缓存。a：正中一小片；b：往外铺开的一片，都是灰度，除掉了暗角"""
    SLOW,STOP=1.7e-6,2.9e-6      # 画面宽在这两者之间时，钟慢慢停下来
    def __init__(s,cache,film,W,H):
        import hashlib,json,pathlib,inspect,cascade; d=pathlib.Path(__file__).parent; s.g=Inner(film,'cascade'); s.q=s.g.key['cascade']; s.t0,s.ta,s.tb=film.key['cascade']['t1'],film.when(s.SLOW),film.when(s.STOP); s.S={}; s.t=None
        v=hashlib.sha1((d/'cascade.py').read_bytes()+(d/'retinal.py').read_bytes()+(d/'gel.py').read_bytes()+(inspect.getsource(spread)+inspect.getsource(Core)).encode()+json.dumps([CW,CX,film.key['cascade'],s.tb],sort_keys=True,default=str,ensure_ascii=False).encode()).hexdigest()[:10]; f=cache/f'retina_core_{v}.npz'   # 上一段改过就重画
        if not f.exists():
            a,b=s.raw('a',s.t0),s.raw('b',s.t0); n=int(2560*CW/CX); m=int(n*9/16); y,x=(2560-m)//2,(2560-n)//2; c=b[y:y+m,x:x+n]; k=cv2.resize(a,(n,m),interpolation=cv2.INTER_AREA); s.n=np.array([c.mean(),k.std()/c.std(),k.mean()],np.float32)      # 两张的曝光对齐，此后一直用这一组数
            t=f.with_name(f'{f.stem}_{os.getpid()}.npz'); np.savez(t,n=s.n,a0=a.astype(np.float16),a=s.get('a',s.tb).astype(np.float16),b=s.get('b',s.tb).astype(np.float16)); os.replace(t,f)
        z=np.load(f); s.n=z['n']; s.end={k:z[k] for k in 'ab'}; r=f.with_name(f'{f.stem}_{W}.npy')
        if not r.exists(): # 上一段收尾那一格在这个画幅下的平均亮度和明暗分布：曝光以它为准，接过去才没有明暗的跳变。上一段的光池跟着画面走，这一段的钉在膜上，正中和四边差到一成，所以记下两者之比，交接后慢慢放开
            X,Y=lens.grid(W,H,1.); w=film.width(s.t0); v=cascade.make(Ctx(s.g,W,H,30),s.q).frame(s.q['seconds'],w).mean(-1)/(1.06-.55*(X*X+Y*Y)); a=z['a0'].astype(np.float32); k=.5*w*1e6/CW; h,l=a.shape; t=r.with_name(f'{r.stem}_{os.getpid()}.npy'); c=a[int(h*(.5-k)):int(h*(.5+k)),int(l*(.5-k)):int(l*(.5+k))]; e=v.mean()/c.mean(); g=lambda q:lens.blur(cv2.resize(q.astype(np.float32),(192,108),interpolation=cv2.INTER_AREA),9.); np.save(t,np.r_[np.float32(e),(g(v)/(g(c)*e)).ravel()].astype(np.float32)); os.replace(t,r)
        q=np.load(r); s.k=float(q[0]); s.even=cv2.resize(q[1:].reshape(108,192),(W,H),interpolation=cv2.INTER_CUBIC)[...,None]
    def raw(s,k,T): # 上一段的渲染器在全片第 T 秒的画面
        import cascade; c,x,y=(CW,2304,1296) if k=='a' else (CX,2560,2560)
        if k not in s.S: s.S[k]=(cascade.make if k=='a' else spread(cascade.make))(Ctx(s.g,x,y,30),s.q)
        X,Y=lens.grid(x,y,1.); return s.S[k].frame(s.g.c(T)-s.q['t0'],c*1e-6).mean(-1)/(1.06-.55*(X*X+Y*Y))
    def get(s,k,T): v=s.raw(k,T); return v if k=='a' else cv2.resize(np.maximum((v-s.n[0])*s.n[1]+s.n[2],0).astype(np.float32),(1720,1720),interpolation=cv2.INTER_AREA)
    def clock(s,T): x=float(np.clip((T-s.ta)/(s.tb-s.ta),0,1)); return min(T,s.ta)+(s.tb-s.ta)*(x-x**3+x**4/2)
    def __call__(s,k,T): # 第 T 秒的各级缩小图
        a=(s.end[k].astype(np.float32) if T>=s.tb else s.get(k,s.clock(T)))*s.k; o=[a]
        for i in range(1,5 if k=='a' else 7): o.append(lens.blur(a,.5*2**i))
        return np.stack(o).astype(np.float32)
class Glow:
    """瞳孔里的光：鲸眼定稿画面里那团蓝绿光的解析写法（反光膜经角膜放大后的样子，加上正中的视网膜反光），单位厘米，钉在世界里不动。眼底全程由它照亮，所以退到瞳孔以外时已经是那幅定稿画面"""
    P0=np.float32([.1318,.4982,.4554])      # 正中的亮度
    def __init__(s): s.T=Tex(1024,8,8)
    def __call__(s,W,H,w):
        X,Y=lens.grid(W,H,w*100); T=s.T; r=np.hypot(X/1.25,Y); m=np.clip(1+.16*T(X,Y,2.6,1)+.13*T(X,Y,7.,2)+.11*T(X,Y,19.,3)+.09*T(X,Y,46.,4),.3,2); g=np.exp(-(r/.60)**2)*.10+np.exp(-(r/.20)**2)*.16+np.exp(-(r/.045)**2)*.9
        x,y=(X-.0245)*1.196,(Y+.0198)*1.208; q=np.hypot((x+.10)/1.05,(y+.04)/.80); c=nfbm(T,x,y,.8,3,.45,i0=6); e=(.09*np.exp(-(q/.34)**2)+.36*np.exp(-(q/.70)**2)+.14*np.exp(-(q/1.05)**2)+.012)*(1+.12*c)*.2956; k=np.clip(q/.95+.10*c,0,1)[...,None]; C=lens.C
        return ((C(.12,.70,.66)*(1-k)**2+C(.045,.46,.56)*2*k*(1-k)+C(.012,.12,.30)*k*k)*e[...,None]+C(.0024,.0043,.0062))*(1+(m-1)*.528)[...,None]+(.33*g*m)[...,None]*C(.22,.72,.62)
@ti.func
def disc_sd(q,h,T): # 膜盘轮廓：正值在盘内，等于到最近边缘或切迹的距离。q 为到盘心的向量，h 为编号
    r=q.norm()+1e-5; th=ti.atan2(q[1],q[0]); k=ti.cast(h*977.,ti.i32); R=.80+.045*noise3(v3(ti.cos(th)*1.3,ti.sin(th)*1.3,h*31.),k%50+3)+.018*noise3(v3(ti.cos(th)*4.,ti.sin(th)*4.,h*17.+T*.05),k%50+4)
    e=R-r; n=3+ti.cast(rnd2(k,3,21)*2.99,ti.i32)
    for m in range(n): # 切迹：从盘缘伸向盘心的窄缝，口子微微张开、往里渐细，末端是圆的
        a=6.2831853*(m+.95*(rnd2(k,m,5)-.5))/n+h*6.; L=(.20+.36*rnd2(k,m,6)**1.4)*R; r0=R-L; bend=(rnd2(k,m,7)-.5)*1.25; c=(r-r0)/L; d=th-a-bend*(R-r)-.045*ti.sin(r*6.5+6.28*rnd2(k,m,8))*(R-r); d=d-6.2831853*ti.round(d/6.2831853); lat=ti.abs(d*r+.011*noise2(v2(r*5.5,h*13.+m*3.),10)+.0035*noise2(v2(r*17.,h*13.+m*3.),11))
        w=.0052+.0075*sat(c)**1.5*(.7+.6*rnd2(k,m,12))+.034*ti.exp(-ti.max(R-r,0.)/.028); g=ti.sqrt((ti.max(r0-r,0.))**2+lat**2)-w; e=e-.5*ti.max(.05-ti.abs(e-g),0.)**2/.05 if g>e else g-.5*ti.max(.05-ti.abs(e-g),0.)**2/.05
    return e
@ti.func
def lod(px,l): return sat(1.6-3.2*px/l)      # 波长 l 的结构：细到两个像素左右时淡出
KF=[float(x)*.96 for x in Glow.P0]; KT=[.0770,.2120,.1970]      # 沿视杆透上来的光；整层视杆连同侧光在内的平均颜色，视杆细到分不清以后就是这个颜色
@ti.func
def tapetum(p,px):
    """反光膜在世界坐标 p（微米）处的相对颜色，平均是 1。只有几百微米以下的质感；更大的明暗由照明（Glow）给。从几微米到几厘米都用这一个函数，所以拉远时底色从不跳变"""
    b=fbm3l(v3(p/230.,7.),138,px/230.,6,.60); h=fbm3l(v3(p/310.,1.),134,px/310.,4,.55)
    q=p+9.*v2(noise2(p*.021,131),noise2(p*.021+9.,132))+3.2*v2(noise2(p*.11,141),noise2(p*.11+9.,142)); tl=worley2(q/34.,133,.9); lt=lod(px,34.); te=ss(.0,.42,tl[1]-tl[0]); ti_=(tl[2]-.5)*te       # 多边形的反光细胞，每块薄膜厚度略有不同
    c=v3(1.)+(.26*h+lt*.46*ti_)*v3(-.75,.05,.62); c*=(1.+.15*b)*(1.+.22*fbm3l(v3(p/52.,9.),143,px/52.,4,.55))*(1.+lt*(.44*ti_-.10*(1-te)))
    s1=worley2(p/265.+.2*v2(noise2(p/190.,151),noise2(p/190.+5.,152)),153,1.); r=s1[0]*265.; a=8.+13.*s1[2]; dot=ti.exp(-(r/a)**2*.8)*(.35+.65*s1[2])*lod(px,26.)*.8+ti.exp(-(r/(a*2.6))**2)*.05    # 毛细血管穿过反光膜留下的小暗点
    return c*(1-dot*v3(.44,.54,.56))
@ti.data_oriented
class Fundus:
    """眼底。draw(T,w)：T 为全片秒数，w 为画面宽（米），返回 (H,W,3) 线性光；view(T,w) 返回还没有乘上照明的相对亮度"""
    def __init__(s,W,H,cache,film=None):
        import cascade; lumen.init(); s.core=Core(cache,film,W,H); fresh(); s.ca=ti.field(ti.f32,(5,1296,2304)); s.cb=ti.field(ti.f32,(7,1720,1720)); s.at={'a':None,'b':None}; s.cg=2**(cascade.LOOK['cascade'][-1][1]['ev']-.9); s.gl=Glow()
        s.W,s.H,s.K,s.G=W,H,W/1920,detail(W); s.Fl=ti.Vector.field(4,ti.f32,(H,W)); s.I4=ti.Vector.field(4,ti.f32,(H,W)); s.Ts=Tissue(W,H)
        # 神经网：深处是树突和胞体，上面盖着一束束轴突，再上面是血管。正对着镜头的那一小块让开，镜头退过它们的高度时不会有东西贴着镜头扫过去
        d=np.load(cache/'neurons.npz'); G0,O0=d['seg'].astype(np.float32),d['soma'].astype(np.float32); g=np.random.default_rng(3); G=G0.copy(); O=O0.copy(); r=np.minimum(np.hypot(G[:,0],G[:,1]),np.hypot(G[:,4],G[:,5])); G=G[r>6]; G=fair(push(G,9.,45.),2,6,False); O=O[(O[:,3]>7.)&(np.hypot(O[:,0],O[:,1])>6)]; O[:,:4]=push(O[:,:4],9.,45.)
        n=int(max(G[:,10].max(),O[:,5].max()))+1; s.nn=n; t=np.full((n,2),999.,np.float32); r=np.hypot(G[:,0],G[:,1])
        for a,(T0,R0) in enumerate(((81.4,70.),(83.6,190.))): # 两次脉冲：波前正好扫过画面里看得最清楚的那一圈
            q=np.abs(r-R0*(1+.25*(G[:,10]%7)/7)); o=np.lexsort((q,G[:,10])); u,i=np.unique(G[o,10].astype(int),return_index=True); k=o[i]; t[u,a]=np.where(q[k]<R0*.9,T0-G[k,8]/s.V-.02+g.normal(0,.22,len(k)),999.); t[u[(g.random(len(u))<.35)],a]=999.
        s.pulse=t
        # 神经网往外接着铺：照抄近处细胞的胞体和粗枝，各转一个角度。细枝在画面放宽到那里以前早已细得看不见，不必抄
        C=[]; T=O0[O0[:,3]>8]; cs=T[np.unique(T[:,5],return_index=True)[1],:2]; B_=[(G0[(G0[:,10]==c)&(G0[:,11]==0)&(np.minimum(G0[:,3],G0[:,7])>1.0)],O0[(O0[:,5]==c)&(O0[:,3]>3.)]) for c in range(len(cs))]; g=np.random.default_rng(9); gs=[]; os_=[]; H_={}
        for p in g.uniform(-1,1,(9000,2))*(4000.,2400.):
            i,j=int(p[0]//260),int(p[1]//260)
            if (abs(p[0])<1420 and abs(p[1])<900) or any((p[0]-q[0])**2+(p[1]-q[1])**2<190.**2 for x in (-1,0,1) for y in (-1,0,1) for q in H_.get((i+x,j+y),())): continue
            H_.setdefault((i,j),[]).append(p); c=int(g.integers(len(cs))); a=g.uniform(0,6.283); Rt=np.float32([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            for X,o,l in ((B_[c][0],gs,(0,4)),(B_[c][1],os_,(0,))):
                Y=X.copy()
                for k in l: Y[:,k:k+2]=(X[:,k:k+2]-cs[c])@Rt.T+p
                Y[:,10 if o is gs else 5]=n+c; o.append(Y)
        G=np.concatenate([G]+gs).astype(np.float32); O=np.concatenate([O]+os_).astype(np.float32); hill=lambda P,c,a,k:a*(np.sin(P[:,c]/k+1.3*np.sin(P[:,c+1]/k*.8))+.6*np.sin(P[:,c+1]/k*1.7+2.))      # 高低起伏，不是平平的一层
        for X,cs_ in ((G,(0,4)),(O,(0,))):
            for c in cs_: ax=X[:,11]==1 if X is G else np.zeros(len(X),bool); X[:,c+2]=np.where(ax,64+X[:,c+2]*.35+hill(X,c,3.,150.),14+(X[:,c+2]+24)*1.1+hill(X,c,5.,85.))
        from scipy.spatial import cKDTree      # 枝梢慢慢收尖，不是齐头剪断的
        N=np.r_[G[:,0:3],G[:,4:7]]; lab=np.unique(np.round(N/.35).astype(np.int64),axis=0,return_inverse=True)[1].ravel(); m=len(G); L=np.linalg.norm(G[:,4:7]-G[:,0:3],axis=1); X=np.zeros((lab.max()+1,3)); X[lab]=N; near=cKDTree(X).query(X,k=2)[0][:,1]<.6*np.bincount(lab,np.r_[L,L]); dist=np.where((np.bincount(lab)==1)&~near&(cKDTree(O[:,:2]).query(X[:,:2])[0]>24),0.,99.)      # 每个节点沿着枝子离最近的梢头有多远
        for _ in range(9): x=np.minimum(dist[lab[:m]],dist[lab[m:]]+L); y=np.minimum(dist[lab[m:]],dist[lab[:m]]+L); np.minimum.at(dist,lab[:m],x); np.minimum.at(dist,lab[m:],y)
        dg=np.bincount(lab); r=np.r_[G[:,3],G[:,7]]      # 粗细沿着枝子匀开：分叉和接头处不会一下子粗一截
        for _ in range(16): n_=np.bincount(lab,r)/dg; a,b=n_[lab[:m]],n_[lab[m:]]; r=np.r_[.62*a+.38*b,.38*a+.62*b]
        q=.10+.90*lens.sm(0.,1.,dist/26.)**.6; n_=np.bincount(lab,r)/dg*q; G[:,3],G[:,7]=n_[lab[:m]],n_[lab[m:]]
        s.den,s.axo,s.som=G[G[:,11]==0],G[G[:,11]==1],O; X=np.load(cache/'capillaries.npz')['seg'].astype(np.float32)
        for c in (0,4): X[:,c+2]=np.where(X[:,11]==0,66+X[:,c+2]+hill(X,c,13.,120.),92+X[:,c+2]*1.6+X[:,c+3]*.35)
        s.ves=X
    def wake(s,T,w): # 把膜盘上的蛋白换成这一刻的样子
        for k,f in (('a',s.ca),('b',s.cb)):
            t=min(max(T,s.core.t0),s.core.tb)
            if s.at[k]!=t: f.from_numpy(s.core(k,t)); s.at[k]=t
    V=380.      # 脉冲速度，微米每秒
    @ti.func
    def pick(s,f:ti.template(),p,c,px): # 在宽 c 微米的一片里取亮度；越小看得越粗
        h=f.shape[1]; w=f.shape[2]; x=(p[0]/c+.5)*w-.5; y=(.5*h/w-p[1]/c)*w-.5; l=ti.min(ti.max(ti.log(px*w/c)/ti.log(2.)-.8,0.),f.shape[0]-1.01); m=ti.cast(l,ti.i32); i=ti.max(ti.min(ti.cast(y,ti.i32),h-2),0); j=ti.max(ti.min(ti.cast(x,ti.i32),w-2),0); a=sat(x-j); b=sat(y-i); r=0.
        for e in ti.static(range(2)): g=m+e; r+=((f[g,i,j]*(1-a)+f[g,i,j+1]*a)*(1-b)+(f[g,i+1,j]*(1-a)+f[g,i+1,j+1]*a)*b)*((1-l+m) if e==0 else l-m)
        return r
    @ti.func
    def tex(s,q,d,h,px): # 膜盘上蛋白的明暗。正中那根用真实位置，四周的把同一张膜各转一个角度
        me=(q-d).norm()<.1; a=0. if me else h*6.2831853*7.; p=rot2(d,a); r=s.pick(s.cb,p,CX,px)
        if me:
            e=ti.abs(v2(q[0]/.226,q[1]/.126)); g=1-ss(.62,1.,ti.pow(e[0],6.)+ti.pow(e[1],6.)+.25*noise2(q/.030,171))
            if g>0. and e[0]<1.03 and e[1]<1.03: r=mix(r,s.pick(s.ca,q,CW,px),g)
        return r

    # ---------- 视杆的林子 ----------
    @ti.func
    def top(s,ctr,h): # 每根视杆的端面有多高（微米）。正中那根在零点；四周高低错落，像玄武岩的柱子，再往外整片林子有缓缓的坡
        r=ctr.norm(); a=ss(.5,2.4,r); return a*(-1.5-3.6*h*h+2.0*noise3(v3(ctr*.075,2.),101)+1.1*noise3(v3(ctr*.21,5.),102)-1.2*ss(1.,9.,r))+5.*ss(14.,90.,r)*noise3(v3(ctr*.018,8.),103)
    @ti.func
    def lean(s,q,z,T): # 视杆不是笔直的：越深越偏，随组织液极轻地摇
        n=v2(noise3(v3(q*.055,z*.05),104),noise3(v3(q*.055+7.,z*.05),105)); w=v2(noise3(v3(q*.09,T*.22),106),noise3(v3(q*.09+3.,T*.22),107)); return -z*(.10*n+.012*w)+ss(2.,16.,q.norm())*(1.5*v2(noise2(q*.055,110),noise2(q*.055+9.,111))+.5*v2(noise2(q*.17,112),noise2(q*.17+9.,113)))      # 后一项让拼图不成行
    @ti.func
    def cap(s,q,d,h,k,em,px,T,w,hit0,z): # 端面的颜色：膜盘、它的薄膜干涉色、从下面顺着视杆透上来的光
        r=d.norm(); fi=lod(px*s.G,.34); rp=q.norm(); rp+=ss(.20,.45,rp)*(.10*noise3(v3(q*3.1,1.7),64)+.05*noise3(v3(q*8.,1.7),65)); far=ss(1.6,7.,w); m=ti.max(ss(.185,1.08,rp),.85*far); L=v3(-.80,.50,.36).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        e=.80-r; g=d/(r+1e-5)
        if fi>0.: # 膜盘的轮廓和切迹
            e1=disc_sd(d,h,T); u=.008+.3*px; gx=disc_sd(d+v2(u,0.),h,T)-e1; gy=disc_sd(d+v2(0.,u),h,T)-e1; gg=-v2(gx,gy)/u; e=mix(e,e1,fi); g=mix(g,gg/(gg.norm()+.2),fi)
        inn=ss(-.004-.6*px,.004+.6*px,e); bev=ti.exp(-ti.max(e,0.)/.045)*inn+(1-inn)*(ti.exp(-ti.max(em,0.)/.05)+.35*ti.exp(-ti.max(-e,0.)/.03)*-1.); und=v2(noise3(v3(q*1.7,T*.35),51),noise3(v3(q*1.7+5.,T*.35),52)); fine=v2(noise3(v3(q*17.,h*9.),53),noise3(v3(q*17.+3.,h*9.),54))*lod(px*s.G,.06)
        n=v3(g*.9*bev+.10*und+.10*fine,1.).normalized(); dif=sat((n.dot(L)+.22)/1.22); tx=mix(.05,s.tex(q,d,h,px)*s.cg,ss(-.03,0.,e));  raft=sat(tx*2.6)
        sh=1.; 
        if w>1.4: # 旁边更高的视杆投下的影子：沿着侧光的方向看过去几步
            for i in range(5): t=.9+1.15*i; qs=q+v2(-.848,.530)*t; c=hexcell(qs/2.,40,.46); dd=v2(c[0],c[1])*2.; tp=s.top(qs-dd,c[3]); sh=ti.min(sh,1-ss(-.25,.9,(tp-z-t*.38))*ss(1.1,.8,dd.norm())*ss(1.4,5.,w))
        # 薄膜叠层的干涉色
        g2=v2(noise3(v3(q*1.15+2.,T*.10),71)+.45*noise3(v3(q*2.9,T*.15),73),noise3(v3(q*1.15+9.,T*.10),72)+.45*noise3(v3(q*2.9+4.,T*.15),74)); nm=v3(n[0]*.55+g2[0]*.42,n[1]*.55+g2[1]*.42,1.).normalized(); ch=ti.max(nm.dot(Hv),0.); lam=v3(.612,.549,.465)
        t_=.232+.070*noise3(v3(q*.70+3.,T*.08),61)+.036*noise3(v3(q*1.9,T*.13),62)+.016*fbm3(v3(q*8.,T*.2),63,3)*lod(px*s.G,.12)+.030*r+.24*(ch-.86)+.09*(h-.5); f=v3(0.)
        for a in ti.static(range(3)): x=.5+.5*ti.cos(6.2831853*2.*t_/lam[a]); f[a]=x*x*(.35+.65*x)+.06
        lu=f.dot(v3(.3,.55,.15)); f=mix(v3(lu*.8+.08),f*.9+.05,.62)
        # 每根视杆是一根光导纤维，反光膜的光从里面透出来
        me=1. if (q-d).norm()<.1 else 0.; hue=rnd2(k,8,8)-.5; amp=mix(.16+1.5*rnd2(k,7,8)**2.4,.62,me)*(1+.05*ti.sin(T*1.3+h*60.)+.03*ti.sin(T*2.3+h*200.)); th=hit0+.4+2.3*rnd2(k,2,31); on=1. if (rnd2(k,1,31)<.045 or me>.5) else 0.; th=mix(th,hit0,me); dt=T-th; amp*=1-.55*on*ss(0.,1.3,dt)*(1-.80*ss(1.8,4.6,dt))      # 被光子击中：慢慢暗下去，再慢慢回来
        off=.12*v2(rnd2(k,11,8)-.5,rnd2(k,12,8)-.5); q2=(d-off).norm()/.93; spk=1+.34*noise3(v3(d*3.4,h*77.+T*.25),117)*lod(px*s.G,.30)+.18*noise3(v3(d*9.,h*40.),115)*lod(px*s.G,.11); w1=rnd2(k,13,8)**2.2*.9*(1-me); ax=rnd2(k,14,8)*3.1416+T*.05; x1=(d[0]*ti.cos(ax)+d[1]*ti.sin(ax))/.93; sg=.42+.22*rnd2(k,15,8)
        mode=(mix(ti.exp(-(q2/sg)**2)*(.36/(sg*sg)),(x1*x1*3.6+.10)*ti.exp(-(q2/.52)**2)*1.9,w1)*.98+.22*ti.exp(-((q2-.72)/.24)**2)*(.6+.8*rnd2(k,9,8)))*spk; det=1-.45*(1-inn)+fi*.45*(raft-.45)*inn
        KL=v3(KF[0],KF[1],KF[2]); tc=mix(v3(1.),v3(1+1.1*hue,1+.10*hue,1-.6*hue),.6); C=KL*tc*(mode*amp*.92+.05)*det*m
        key=mix(v3(1.),v3(1.06,.86,.60),m); rose=mix(v3(1.),v3(.92,.62,.60),m*(1-.5*raft))      # 侧光偏暖；没见过强光的视紫红质本来是淡淡的玫瑰色
        C+=tx*mix(.45,1.,inn)*mix(v3(1.),key*rose*(.55+1.25*f)*(dif*(.10+.90*sh)*1.55+.10),m)      # 蛋白自己的明暗，一直是上一段那盏侧光照出来的
        sp=(ti.pow(ch,60.)*.20+ti.pow(ti.max(n.dot(Hv),0.),30.)*.16)*sh*inn; C+=key*(.5+.8*f)*sp*m+KL*(bev*.10*inn+.12*(1-inn)*ti.exp(-ti.max(em,0.)/.04))*ti.max(n[0]*.75-n[1]*.66,0.)*m*1.6      # 右下方的边被下面透上来的光勾亮
        return C
    @ti.func
    def pool(s,p,w,D): # 从下面透上来的光不是平的：脉络膜的血管和色素在反光膜背后，亮处一片一片的，暗处沉成深蓝。看得见整个眼底以后，明暗交给瞳孔里那团光自己的样子
        k=ss(70.,260.,w)*(1-ss(1100.,5600.,w)); a=.5+.5*fbm2l(p/520.+.35*v2(noise2(p/300.,121),noise2(p/300.+4.,122)),123,w/s.W*s.G/520.,3,.55); b=sat(a*1.45-.20); b=b*b*(3-2*b); g=ss(-.25,.45,noise2(p/900.+3.,124)+.4*noise2(p/330.,125)); return mix(v3(1.),mix(v3(.07,.12,.18),mix(v3(1.05,1.25,1.30),v3(2.5,1.42,.80),g*.75),b),k)      # 反光膜的颜色本来就不匀：有的地方偏蓝，有的地方偏金绿
    @ti.func
    def bed(s,p,px,w): # 视杆细到分不清以后，看到的是反光膜本身：一块块多边形的细胞，里面嵌着细小的晶体，零星闪光
        k=1-ss(2600.,5600.,w); c=tapetum(p,px); c=mix(c,ti.max(v3(1.)+(c-1.)*1.75,v3(.05)),k); v=worley2(p/7.5,155,1.); g=lod(px,5.)*k*ti.pow(v[2],26.)*ti.exp(-(v[0]/.30)**2)*(1+.5*noise2(p/40.,156)); return v3(KT[0],KT[1],KT[2])*(c+g*v3(1.3,1.3,1.05))
    @ti.kernel
    def forest(s,off:ti.template(),out:ti.template(),T:ti.f32,w:ti.f32,hit0:ti.f32,n:ti.i32,gain:ti.f32): # 从针孔看下去，每条视线在一根根视杆之间往下走，直到碰上端面、侧壁或最底下的反光膜。out：颜色与高度
        D=KAPPA*w; KL=v3(KF[0],KF[1],KF[2]); KM=v3(KT[0],KT[1],KT[2])
        for y,x in out:
            px=w/s.W; A=v4(0.); o=v2(off[y,x][0],off[y,x][1]); lc=lod(px*s.G,1.6); sp=ss(40.,66.,w)      # sp：从一点取样换到四点取样时，四个点从正中慢慢散开，换的那一帧画面不变
            for a in range(n*n):
                p0=v2((x+.5+((a%n+.5)/n-.5)*sp-s.W*.5)*px,(s.H*.5-y-.5-((a//n+.5)/n-.5)*sp)*px)+o; tan=p0.norm()/D+1e-4; z=ti.min(1.7+5.*ss(9.,70.,p0.norm()*1.1),.72*D) if lc>0. else 0.; C=v3(0.); fog=0.; q=p0; hit=0; z1=0.; d=v2(0.); h=0.; k=0; em=0.; tp=0.; r=0.
                if lc>0.:
                    for it in range(34):
                        q=p0*(1-z/D); q+=s.lean(q,z,T); c=hexcell(q/2.,40,.46); d=v2(c[0],c[1])*2.; h=c[3]; k=ti.cast(h*9e4,ti.i32); ctr=q-d; r=d.norm(); tp=s.top(ctr,h); e1=.975+.05*(rnd2(k,3,4)-.5)-r; b=c[2]*2.; e2=b-.028-.02*rnd2(k,4,4); em=ti.min(e1,e2)-.25*ti.max(.12-ti.abs(e1-e2),0.)**2/.12
                        if z>tp+.002: # 还在这根的上方
                            dz=z-tp; db=(b+.07)/tan
                            if dz<=db:
                                z=tp; q=p0*(1-z/D); q+=s.lean(q,z,T); c=hexcell(q/2.,40,.46); d2=v2(c[0],c[1])*2.
                                if (q-d2-ctr).norm()<.2:
                                    e1=.975+.05*(rnd2(k,3,4)-.5)-d2.norm(); e2=c[2]*2.-.028-.02*rnd2(k,4,4); em=ti.min(e1,e2)-.25*ti.max(.12-ti.abs(e1-e2),0.)**2/.12
                                    if em>-.004-.4*px: hit=1; d=d2; break
                                z-=.02
                            else: z-=db
                        elif em>0.: hit=1 if tp-z<.30 else 2; break
                        else: st=ti.min(ti.max(ti.min(-em+.01,b+.02),.02)/tan,3.5); z-=st; fog+=st
                        if z<-34.: break
                    if hit==0 and z>tp-.3 and em>-.1: hit=1
                    z1=z; dp=ti.exp(-fog*.10)
                    if hit==1: C=s.cap(q,d,h,k,em,px,T,w,hit0,z)
                    elif hit==2: # 侧壁：叠着上千层膜盘，横着一道道细纹；光从里面透出来，越深越暗
                        t=tp-z; nr=d/(r+1e-5); V=-p0/(p0.norm()+1e-5); li=sat(nr.dot(v2(-.848,.530))*.9+.1); rb=.5+.5*ti.cos(6.2831853*(z/.115+.6*noise3(v3(q*2.,z*3.),108))); rb=mix(.5,rb,sat(1.6-px*s.G/(.115*tan+1e-4)*3.2)); big=.5+.5*noise3(v3(h*50.,0.,z*1.4),109); am=.30+1.1*rnd2(k,7,8)**2.
                        C=(KL*v3(1.30,.74,.80)*(.035+.75*am*ti.exp(-t*.42))*(.55+.55*rb+.35*big)*.62+v3(1.06,.78,.48)*li*ti.exp(-t*.60)*(.16+.16*rb))*ss(.4,1.6,q.norm()*ss(1.2,3.5,w)+.0)
                    else: C=KM*.10
                    C=C*dp+KM*v3(.55,1.,1.05)*(1-dp)*.085*ss(1.2,4.,w)      # 视杆之间的基质：略微浑浊的一层水光
                    C*=gain
                    if lc<1.: C=C*lc+(1-lc)*s.bed(p0,px*s.G,w); z1*=lc
                else: C=s.bed(p0,px*s.G,w)
                C*=s.pool(p0,w,D)*(mix(1.,s.Ts.shadow(p0),.86*(1-.85*ss(1300.,5600.,w))) if w>32. else 1.)
                A+=v4(C[0],C[1],C[2],z1)
            out[y,x]=A/(n*n)
    # ---------- 合成 ----------
    @ti.kernel
    def sheen(s,w:ti.f32,a:ti.template(),V:ti.template(),pool:ti.f32,vg:ti.f32,ex:v3): # 神经纤维层：轴突细到看不见以后，合成一片丝绸般的光泽，朝视盘汇拢，盖在最上面薄薄一层
        O=v2(OD[0],OD[1])
        for i,j in a:
            px=w/s.W; p=v2((j+.5)*px-w*.5,(s.H*.5-i-.5)*px); o=p-O; ro=o.norm(); an=ti.atan2(o[1],-o[0]); an+=.10*ti.sin(an*2.2)*ss(16000.,9000.,ro)+.004*noise2(p/800.,165); f=fbm2l(v2(an*330.,ro/1500.),136,px*s.G/48.,5,.62); g=fbm2l(p/700.,166,px*s.G/700.,3); far=ss(260.,2400.,w); k=(.55+.35*g)*ss(.3,40.,p.norm())*far; c=v3(a[i,j][0],a[i,j][1],a[i,j][2]); y=sat(V[i,j][1]*1.2); k*=.45+.55*y
            c=c*(1-.20*k)+v3(.018,.036,.034)*k*(1.+.80*f*(.12+.88*y)*ss(20.,300.,p.norm())); u=p/w; c*=ex*(1.06-vg*u.dot(u)); a[i,j]=v4(c[0],c[1],c[2],0.)
    def nerve(s,T,u): # 神经和血管：近大远小的圆头圆柱。快要贴到镜头上的部分化没；细到不足一个像素的加宽、变淡，总量不变
        D=KAPPA*u; px=u/s.W; P=[]; Q=[]; h=u*.28125; v,F=beat(T)
        def put(a,rows,kind,k2): # rows：路程、路程、编号、深浅、芯
            zc=(a[:,2]+a[:,6])*.5; m0,m1=[1/(1-np.clip(a[:,c]/D,-4.,.70)) for c in (2,6)]; mg=.10*u; x=np.minimum(np.abs(a[:,0])*m0,np.abs(a[:,4])*m1); y=np.minimum(np.abs(a[:,1])*m0,np.abs(a[:,5])*m1); r=np.maximum(a[:,3],a[:,7]); R=np.maximum(a[:,3]*m0,a[:,7]*m1); ok=(x-R<u*.5+mg)&(y-R<h+mg)&(zc<.80*D)&(R>.22*px);      # 取舍的线与下面化没的线是同一条：到这里浓淡已经是零
            a=a[ok].astype(np.float64); rows=[x_[ok] if np.ndim(x_) else np.full(len(a),x_,float) for x_ in rows]; r0=r[ok]
            if not len(a): return
            for c in (0,4): z=a[:,c+2]; k=1/(1-np.clip(z/D,-4.,.70)); a[:,c]*=k; a[:,c+1]*=k; a[:,c+3]*=k
            r=np.maximum(a[:,3],a[:,7]); e=np.maximum(r,.62*px); fac=(r/e)**2*lens.sm(.80,.40,zc[ok]/D)*lens.sm(.22,.7,r/px)*(lens.sm(.00030,.0011,r0/u)*(1-.84*sm(lg(480.),lg(2100.),lg(u))) if kind<2 else 1-sm(lg(2600.),lg(5900.),lg(u))*(1-lens.sm(.0004,.0016,r0/u)))      # 接近瞳孔时细血管隐去、血色沉下来，与已定稿的鲸眼一致
            a[:,3]*=e/r; a[:,7]*=e/r; fac=fac*(np.where(r0>7.,.62,np.clip(7./r0,1.,9.)**.9)*away if kind<2 else 1.); fac=np.maximum(fac-.004,0.); g=fac>0.; P.append(a[g]); s0,s1,i,tn,co=rows; Q.append(np.stack([np.full(len(a),kind,float),tn,co,np.ones(len(a)),fac,s0,s1,i,k2[ok] if np.ndim(k2) else np.full(len(a),k2,float)],-1)[g])
        away=1-sm(lg(5200.),lg(9400.),lg(u))      # 神经细胞缩到两三个像素以后继续变淡，到零才不再画
        w3=lambda p,c:np.sin(p[:,c+1]*.021+T*.9)*.5+np.sin(p[:,c]*.017+T*.63+1.)*.7      # 活组织里极轻微的漂动
        if u<9500:
            for G,kind in ((s.den,0),(s.axo,1)):
                a=G[:,:8].copy()
                for c in (0,4): a[:,c]+=w3(G,c); a[:,c+1]+=.8*w3(G,c)
                put(a,(G[:,8],G[:,9],G[:,10],sm_(G[:,11],0.,1.),0.),kind,0.)
            O=s.som; a=np.c_[O[:,:4],O[:,:4]]; big=O[:,3]>7.; put(a,(0.,0.,O[:,5],.10,np.where(big,.9,0.)),0,0.); a=a[big].copy(); a[:,[2,6]]+=.12*a[:,3:4]; a[:,[0,4]]+=.10*a[:,3:4]; a[:,[3,7]]*=.13; put(a,(0.,0.,O[big,5],0.,2.4),3,0.)      # 胞体里隐约看得见细胞核和核仁
        G=s.ves; a=G[:,:8].copy(); sw=1+.045*min(v,2.)*(G[:,11]==1); a[:,3]*=sw; a[:,7]*=sw; put(a,(G[:,8],G[:,9],G[:,10],.5,0.),2,G[:,11])
        return (np.concatenate(P),np.concatenate(Q)) if P else (np.zeros((0,8)),np.zeros((0,9))),v,F
    def look(s,u): # 各尺度的布光。往后退到能看见整个眼底时，回到瞳孔里那团光原来的样子
        l=lg(u); far=sm(lg(1500.),lg(6000.),l); near=1-sm(lg(18.),lg(70.),l); mid=1-far
        K=np.array([1.,.74,.46])*(.90*mid+.30*far); B=np.array([.16,.60,.56])*(1.35*mid+.65*far); A=np.array([.010,.026,.030])*(1+far)
        return dict(mat=[(.12,0.,.0125,.45,9.,1.6),(.10,0.,.0042,.35,9.,1.5),(.5,0.,.0022,.9,12.,3.)],light=(K,B,A),cell=float(np.clip(u/40.,2.,60.)),fr=float(np.clip(60./u,.03,.5)),coc=mix_(.017,.046,sm(lg(30.),lg(130.),l))*mid+.010*far,cmax=.040,zf=mix_(0.,34.,sm(lg(45.),lg(110.),l))*mid,shade=.10,spark=.55,blood=1-.90*sm(lg(2600.),lg(5900.),l),dust=.10*mid*sm(lg(.40),lg(.75),l))      # 微粒从零慢慢显出来：接过来的那一格里已经有上一段的微粒
    def view(s,T,w,back=0.): # back: 眼睛退出焦外的程度，弥散圆半径占画面宽的比例
        s.wake(T,w); u=w*1e6; W=s.W; l=lg(u); k=s.look(u)
        if u>32: (P,Q),v,F=s.nerve(T,u)
        else: P=Q=np.zeros((0,8)); v,F=beat(T)
        ss_=2 if u>40 and s.W>=1600 else 1; cap=lambda m:((.86*KAPPA*u)**-8.+m**-8.)**-.125; hi=mix_(cap(6.),cap(150.),sm(lg(20.),lg(32.),l)); lo=mix_(-34.,-12.,sm(lg(500.),lg(1500.),l))      # 上下界只由画面宽决定，走到头时也是慢慢停下来的：跟着画面里有什么走的话，每进来一样东西光影和虚实都会跳一下
       
        def Fo(off): s.forest(off,s.Fl,T,u,72.5,ss_,1+.3*sm(lg(1.2),lg(6.),l)*(1-sm(lg(90.),lg(500.),l))); return s.Fl
        im=s.Ts.render(P,Q,u,(lo,hi),k,Fo,s.pulse,T,F,v,s.V)
        s.I4.from_numpy(np.concatenate([im,np.ones_like(im[...,:1])],-1).astype(np.float32)); s.sheen(u,s.I4,s.Ts.V,0.,.55*(1-sm(lg(60.),lg(4000.),l)),v3(*[mix_(1.,float(a)/b/1.06,sm(lg(420.),lg(6000.),l)) for a,b in zip(Glow.P0,KT)])); im=s.I4.to_numpy()[...,:3]
        if back>0: im=lens.blur(im,back*W*.5)
        return im/Glow.P0
    def finish(s,im,w,k=1.): # 光在组织里漫开，加上一点色差
        u=w*1e6; k*=sm(lg(.40),lg(1.1),lg(u))
        if k<=0: return im
        W=s.W; b=np.minimum(im,2.); im=im*(1-.14*k)+(lens.blur(b,.0045*W)*.12+lens.blur(b,.022*W)*.08)*k; ca=.0011*k*(1-sm(lg(5000.),lg(9000.),lg(u)))
        if ca>0:
            for q,sg in ((0,1+ca),(2,1-ca)): im[...,q]=cv2.warpAffine(im[...,q],np.float32([[sg,0,(1-sg)*(W-1)/2],[0,sg,(1-sg)*(s.H-1)/2]]),(W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        return im.astype(np.float32)
    def lamp(s,w): # 照明很平滑，用一半的画幅算
        h=max(s.W//2,240); return cv2.resize(s.gl(h,h*s.H//s.W,w).astype(np.float32),(s.W,s.H),interpolation=cv2.INTER_LINEAR)
    def draw(s,T,w):
        im=s.finish(s.view(T,w)*s.lamp(w),w); q=1-sm(lg(.40),lg(.62),lg(w*1e6)); e=1-sm(s.core.t0,s.core.t0+2.5,T)
        if e>0: im=im*(1+(s.core.even-1)*np.float32(e))
        return (im*(1+q*np.float32([-.015,0.,.02]))).astype(np.float32) if q>0 else im      # “信号级联”收尾时的银灰略微偏冷，一起带过来，再慢慢放开
def in_pupil(shot,im,t,w,T):
    """鲸眼那一段的开头：瞳孔里看到的仍是同一片眼底，由瞳孔里的那团光照亮，一直缩小。焦点从眼底慢慢退到虹膜和角膜，血管先细后虚；t 是 gaze.py 按画面宽换算的先后，到 5 就是定稿画面本身；T 为全片秒数"""
    s=getattr(shot,'fund',None)
    if t>=5.: shot.fund=None; return im
    if s is None: s=shot.fund=Fundus(shot.W,shot.H,shot.ctx.cache,shot.ctx.film.f)
    X,Y=lens.grid(shot.W,shot.H,w*100); q=np.hypot(X/shot.PUP[0],Y/shot.PUP[1]); a=sm(1.2,5.,t); k=(1-lens.sm(.80,.985,q))*(1-sm(2.6,5.,t)); h=lens.sm(.10,1.6,t+q*2.)[...,None]
    F=s.view(T,w,.0034*a**1.5); L=s.lamp(w); base=L*(1-h)+im*h; return s.finish(base*(1+(F-1)*k[...,None]),w,1-sm(3.,5.,t))
prog=lambda:ti.lang.impl.get_runtime().prog
class Retina(Shot):
    fund=None; key=None      # 四段共用同一个眼底
    def setup(s):
        if Retina.fund is None or Retina.key!=(s.W,s.H,prog()): Retina.fund=Fundus(s.W,s.H,s.ctx.cache,s.ctx.film.f); Retina.key=(s.W,s.H,prog())      # 中间渲过别的镜头时 Taichi 会重新初始化，旧的缓冲区就作废了
    def frame(s,t,w): return Retina.fund.draw(s.shot['t0']+t,w)
make=Retina