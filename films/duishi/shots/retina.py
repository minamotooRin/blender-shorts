"""眼底：从一根视杆的膜盘端面，一路退到眼底缩进瞳孔。单位微米，画面宽 0.4 微米到 2.6 厘米，全程是同一个世界、同一条代码路径，没有任何叠化。
由远到近三层：视杆拼图与反光膜（z=0）、神经网（z≈25）、血管（z≈60）。所有的形状、颜色和照明都钉在世界坐标里，只随画面放宽而缩小：
颜色从正中 0.2 微米以外才开始有（比可见光波长小的地方谈不上颜色），所以是从画面边缘包进来的；照明就是鲸眼那一段瞳孔里的那团光，从头到尾是同一团。
细到分辨不出的结构按面积平均并入下一级质感，不闪烁，也不靠虚焦收场。Fundus.draw(T,w) 也供鲸眼那一段使用。
依据：视杆端面与切迹、反光膜的多边形细胞和暗点（毛细血管穿过反光膜处）、中央无血管区、血红蛋白吸收光谱；光子命中与电信号的亮度是转译。"""
import os, numpy as np, cv2, taichi as ti
from shortkit import lumen, lens; from shortkit.noise import Tex, fbm as nfbm; from shortkit.stage import Shot, Ctx, Inner; from shortkit.relief import *
LOOK={'colour':[[0,{'ev':.9,'contrast':1.18,'sat':1.}],[2.5,{'ev':.9,'contrast':1.13,'sat':1.1}]],'rods':{'ev':.9,'contrast':1.13,'sat':1.1},'neurons':{'ev':.9,'contrast':1.13,'sat':1.1},'capillaries':{'ev':.9,'contrast':1.13,'sat':1.1}}      # 与鲸眼相同，接过去时调色不变；开头与“信号级联”的收尾相同
SIMS={'neurons':{'script':'sims/neurons.py','args':['{cache}/neurons.npz'],'makes':'neurons.npz'},'capillaries':{'script':'sims/capillaries.py','args':['{cache}/capillaries.npz'],'makes':'capillaries.npz'}}
OD=(13200.,-7000.)      # 视神经乳头：神经纤维和血管都朝它汇拢，它自己藏在瞳孔缘后面
def beat(T,P=1.5): # 心跳：流速与走过的路程
    x=np.linspace(50,100,25001); q=x%P; v=.16+2.9*(q/.10)*np.exp(1-q/.10)+.55*np.exp(-((q-.55)/.14)**2); F=np.cumsum(v)*(x[1]-x[0]); return float(np.interp(T,x,v)),float(np.interp(T,x,F))
def push(P,r0,r1): # 中央凹：前面几层往四周让开，正中留出一块不规则的空地。越远挤压越少
    for a in (0,4):
        r=np.hypot(P[:,a],P[:,a+1])+1e-6; th=np.arctan2(P[:,a+1],P[:,a]); q=r0*(1+.16*np.sin(2*th+.7)+.11*np.sin(3*th+2.1)+.06*np.sin(5*th+4.)); k=1+q*np.exp(-r/r1)/r; P[:,a]*=k; P[:,a+1]*=k
        if P.shape[1]<8: break
    return P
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
CW,CX=.470,1.30      # 正中这一小片（微米）沿用“信号级联”里那些分子的真实位置，所以从上一段过来，蛋白一颗都不换。CX：同一片膜往外接着铺，直到分不清单个分子
def spread(C): # 上一段只铺了 470×280 纳米，这里照同样的规矩（片区、双排、疏密）往外铺满，原有的分子留在原地
    class Wide(C):
        def setup(s):
            super().setup(); g=np.random.default_rng(77); X0,Y0=CX*560,CX*320; M=s.M; q0=10; d=lambda P:(np.abs(P[:,0])/235)**8+(np.abs(P[:,1])/140)**8+.16*np.sin(P[:,0]*.13+1.7*np.sin(P[:,1]*.09))+.12*np.sin(P[:,1]*.21+1.3*np.sin(P[:,0]*.07+2.)); seeds=[]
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
def core(cache,film): # 上一段最后一刻的画面，除掉暗角：[(正中一小片), (往外铺开的一片)]，都是灰度
    import hashlib,json,pathlib,inspect; d=pathlib.Path(__file__).parent; v=hashlib.sha1((d/'cascade.py').read_bytes()+(d/'retinal.py').read_bytes()+inspect.getsource(spread).encode()+json.dumps([CW,CX,film.key['cascade']],sort_keys=True,default=str,ensure_ascii=False).encode()).hexdigest()[:10]; f=cache/f'retina_core_{v}.npz'   # 上一段改过就重画
    if not f.exists():
        import cascade; g=Inner(film,'cascade'); o=[]; q=g.key['cascade']; W,H=2304,1296; S=spread(cascade.make)(Ctx(g,W,H,30),q); X,Y=lens.grid(W,H,1.)
        for c in (CW,CX): o.append((S.frame(q['seconds'],c*1e-6).mean(-1)/(1.06-.55*(X*X+Y*Y))).astype(np.float16))
        t=f.with_name(f'{f.stem}_{os.getpid()}.npz'); np.savez(t,a=o[0],b=o[1]); os.replace(t,f)
    z=np.load(f); return [np.stack([a]+[cv2.GaussianBlur(a,(0,0),.5*2**k) for k in range(1,8)]) for a in (z['a'].astype(np.float32),z['b'].astype(np.float32))]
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
        import cascade; A,B=core(cache,film); lumen.init(); fresh(); s.ca=ti.field(ti.f32,A.shape); s.ca.from_numpy(A); s.cb=ti.field(ti.f32,B.shape); s.cb.from_numpy(B); s.cg=2**(cascade.LOOK['cascade'][-1][1]['ev']-.9); s.gl=Glow()
        s.W,s.H,s.K=W,H,W/1920; s.R=Relief(W,H,2); R=s.R; f=lambda n,m:ti.Vector.field(n,ti.f32,m); s.X=f(3,(R.H,R.W)); s.M,s.NS,s.NT,s.VS,s.VT,s.SN,s.SV,s.t,s.I,s.S1,s.T1=[f(3,(H,W)) for _ in range(11)]
        d=np.load(cache/'neurons.npz'); G=d['seg'].astype(np.float32); g=np.random.default_rng(3); G0,O0=G,d['soma'].astype(np.float32); r=np.minimum(np.hypot(G[:,0],G[:,1]),np.hypot(G[:,4],G[:,5])); bad=np.unique(G[(G[:,11]==1)&(r<120),10]); k=(r>40)&~((G[:,11]==1)&np.isin(G[:,10],bad)); G=G[k]; G[:,3]*=pit(G[:,0],G[:,1]); G[:,7]*=pit(G[:,4],G[:,5]); G=fair(push(G,26.,140.),2,6,False); O=O0.copy(); O=O[(O[:,3]>4)|(np.hypot(O[:,0],O[:,1])>130)]; O[:,:4]=push(O[:,:4],26.,140.); n=int(max(G[:,10].max(),O[:,5].max()))+1; s.nn=n; t=np.full((n,2),999.,np.float32); r=np.hypot(G[:,0],G[:,1])
        for a,(T0,R0) in enumerate(((68.,95.),(70.,230.))): # 两次脉冲：第 68、70 秒时，波前正好扫过画面里看得最清楚的那一圈
            q=np.abs(r-R0*(1+.25*(G[:,10]%7)/7)); o=np.lexsort((q,G[:,10])); u,i=np.unique(G[o,10].astype(int),return_index=True); k=o[i]; t[u,a]=np.where(q[k]<R0*.9,T0-G[k,8]/s.V-.02+g.normal(0,.22,len(k)),999.); t[u[(g.random(len(u))<.35)],a]=999.
        s.t0=ti.field(ti.f32,(n,2)); s.t0.from_numpy(t); s.E=ti.field(ti.f32,(R.H,R.W)); s.Eo=ti.field(ti.f32,(H,W)); s.E1=ti.field(ti.f32,(H,W))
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
        G=np.concatenate([G]+gs).astype(np.float32); O=np.concatenate([O]+os_).astype(np.float32); s.so=O; z=(G[:,2]+G[:,6])/2; s.sl=[(G[z<-4],O[O[:,2]<-4],10.),(G[z>=-4],O[O[:,2]>=-4],32.)]     # 按深浅分两层
        s.ves=np.load(cache/'capillaries.npz')['seg'].astype(np.float32)
    V=380.      # 脉冲速度，微米每秒
    @ti.func
    def pick(s,f:ti.template(),p,c,px): # 在宽 c 微米的一片里取亮度；越小看得越粗
        h=f.shape[1]; w=f.shape[2]; x=(p[0]/c+.5)*w-.5; y=(.5*h/w-p[1]/c)*w-.5; l=ti.min(ti.max(ti.log(px*w/c)/ti.log(2.)-.8,0.),f.shape[0]-1.01); m=ti.cast(l,ti.i32); i=ti.max(ti.min(ti.cast(y,ti.i32),h-2),0); j=ti.max(ti.min(ti.cast(x,ti.i32),w-2),0); a=sat(x-j); b=sat(y-i); r=0.
        for e in ti.static(range(2)): g=m+e; r+=((f[g,i,j]*(1-a)+f[g,i,j+1]*a)*(1-b)+(f[g,i+1,j]*(1-a)+f[g,i+1,j+1]*a)*b)*((1-l+m) if e==0 else l-m)
        return r
    @ti.func
    def tex(s,p,px): # (亮度, 是否在上一段那片膜之内)
        q=ti.abs(v2(p[0]/.226,p[1]/.126)); d=ti.pow(q[0],8.)+ti.pow(q[1],8.)+.12*noise2(p/.030,171); g=v2(p[0]/(CX*.47),p[1]/(CX*.264)); k=1-ss(.60,.72,ti.pow(ti.abs(g[0]),3.)+ti.pow(ti.abs(g[1]),3.)+.42*noise2(p/.15,171)+.20*noise2(p/.06,172)); r=0.
        if k>0. and ti.abs(g[0])<1.03 and ti.abs(g[1])<1.03:
            a=1-ss(.70,.95,d) if ti.max(q[0],q[1])<1.02 else 0.
            if a<1.: r+=(1-a)*s.pick(s.cb,p,CX,px)
            if a>0.: r+=a*s.pick(s.ca,p,CW,px)
        else: k=0.
        return v2(r,k)
    # ---------- 第一层：视杆拼图与反光膜 ----------
    @ti.kernel
    def geo(s,T:ti.f32,lz:ti.f32):
        R=s.R
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); c=hexcell(p/2.,40,.30); d=v2(c[0],c[1])*2.; h=c[3]; r=d.norm(); ctr=p-d; k=ti.cast(h*9e4,ti.i32); fi=lod(px,.34)
            a=.975+.05*(rnd2(k,3,4)-.5)-r; b=c[2]*2.-.028-.02*rnd2(k,4,4); em=ti.min(a,b)-.25*ti.max(.12-ti.abs(a-b),0.)**2/.12      # 细胞膜：挤在一起，被邻居压成圆角多边形
            tl=v2(rnd2(k,5,4),rnd2(k,6,4))-.5; lv=lz*(((h-.5)*2.3+1.1*noise3(v3(ctr*.030,2.),101)+.4*noise3(v3(ctr*.11,5.),102))*ss(.4,2.2,ctr.norm())+.30*tl.dot(d)); e=em-.12; pr=.45; raft=.45; z=0.
            if fi>0.:
                e=ti.min(disc_sd(d,h,T),em-.045); und=.016*noise3(v3(p*1.7,T*.35),51)+.006*noise3(v3(p*6.,T*.5),52); l1=lod(px,.060); l2=lod(px,.026); rf=noise3(turn(v3(p*17.,h*9.),1),53)+.6*l2*noise3(turn(v3(p*41.,h*9.),2),54)+.13; raft=mix(.45,ss(.02,.28,rf),l1); pr=0.
                if e>0:
                    q=p+.0016*v2(noise3(v3(p*70.,T*1.5),55),noise3(v3(p*70.+5.,T*1.5),56)); l3=sat(1.6-px/.0040*2.4); w=worley2(rot2(q,.35)/v2(.0046,.0037),57,.80); id=w[2]; ra=.52+.16*((id*17.)%1.); bump=ti.sqrt(ti.max(1-(w[0]/ra)**2,0.)); keep=1. if id<.90 else 0.; raft=mix(raft,ti.max(ss(.10,.20,rf+.55*(id-.5)),1. if id<.11 else 0.),l1*l3)      # 片区的边是参差的，外面还散着零星几颗
                    on=raft*ss(.018,.045,e)*mix(.92,keep,l3); pr=on*mix(.62,ti.min(bump*1.3,1.)*(.75+.5*((id*31.)%1.)),l3); z=und+.0020*on*bump*l3+.0040*ti.exp(-((e-.016)/.014)**2)*(1-ss(.0,.0035,.0035-e))-.0045*ti.exp(-((e-.055)/.032)**2)
                elif em>.012: # 盘缘与细胞膜之间：下面一层层膜盘的边沿
                    g=-e+.0045*noise3(v3(p*9.,2.),58); l_=ti.floor(ti.max(g,0.)/.0062); fr=ti.max(g,0.)/.0062-l_; z=und-.012-.026*l_-.012*fr*fr; z=ti.max(z,-.30+.026*fbm3(v3(p*5.,1.),66,3))
                else: # 细胞膜的管壁，和外面软而半透明的基质
                    z=und-.110+.010*noise3(v3(p*11.,4.),59)-.50*ss(.012,-.10,em)+.030*noise3(v3(p*7.,8.),60)*ss(.0,-.06,em)
                z=ti.max(z,-.60)*fi; pr=mix(.45,pr,fi)
            z-=.45*lz*ss(.0,-.10,em)*lod(px,2.); R.S[i,j]=z; R.Z[i,j]=z+lv; R.A[i,j]=v4(e,em,pr,raft)      # R.S：相对这根视杆自己端面的高度
    @ti.kernel
    def shade(s,T:ti.f32,w:ti.f32,hit0:ti.f32):
        """视杆端面：侧光照出的膜盘和它的薄膜干涉色，加上反光膜的光沿着视杆透上来。两份光的比例从头到尾不变"""
        R=s.R; L=v3(-.78,.50,.62).normalized(); Hv=(L+v3(0.,0.,1.)).normalized(); lam=v3(.612,.549,.465); K=v3(KT[0],KT[1],KT[2]); KL=v3(KF[0],KF[1],KF[2])
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; n=R.N[i,j]; e=A[0]; em=A[1]; lc=lod(px,1.3); fi=lod(px,.34); C=v3(0.); rp=p.norm(); rp+=ss(.20,.45,rp)*(.10*noise3(v3(p*3.1,1.7),64)+.05*noise3(v3(p*8.,1.7),65))
            kc=.50*ss(.10,2.9,ti.log(w)); m=ti.max(ti.pow(ss(.185,1.08,rp),.85),kc); m2=ti.max(ss(.19,1.10,rp),kc)      # 颜色和透上来的光：正中没有，往外渐有，边缘像水痕一样不规则。画面放宽到远大于光的波长以后，正中也慢慢带上一点
            if lc>0.: # 正中那片真实分子一直留在原地，随画面放宽缩小，缩到不足一个像素自然归入平均；不能按画面宽度一刀切掉
                c=hexcell(p/2.,40,.30); d=v2(c[0],c[1])*2.; h=c[3]; k=ti.cast(h*9e4,ti.i32); ctr=p-d; r=d.norm(); inn=mix(ss(-.12,.12,.80-r),ss(-.001-.5*px,.002+.5*px,e),fi); co=s.tex(p,px) if ti.abs(p[0])<CX*.485 and ti.abs(p[1])<CX*.273 else v2(0.,0.); ck=co[1]*ss(.022,.055,e); sh=R.sh[i,j]; ao=R.ao[i,j]
                dif=sat((n.dot(L)+.30)/1.30); alb=mix(mix(.050,.085,m),.34,A[2])*mix(.45,1.,inn)*(.9+.2*h); irr=dif*(.05+.95*sh)*2.5+(.18+.12*n[1])*ao; deep=mix(mix(.16,.92,inn),ti.exp(ti.min(R.S[i,j],0.)/.16),fi); v=alb*irr*mix(.45,1.,deep)*.52*mix(1.22,1.,ss(.30,.85,rp)); v=mix(v,co[0]*s.cg*mix(1.,.80,m),ck); raft=mix(A[2],ss(.10,.42,co[0]),ck); n=mix(n,v3(0.,0.,1.),ck); v+=ck*.030*m*(1-raft)
                g2=v2(noise3(v3(p*1.15+2.,T*.10),71)+.45*noise3(v3(p*2.9,T*.15),73),noise3(v3(p*1.15+9.,T*.10),72)+.45*noise3(v3(p*2.9+4.,T*.15),74)); nm=(v3(n[0]*.55+g2[0]*.42,n[1]*.55+g2[1]*.42,1.)).normalized(); ch=ti.max(nm.dot(Hv),0.)
                t_=.232+.070*noise3(v3(p*.70+3.,T*.08),61)+.036*noise3(v3(p*1.9,T*.13),62)+.016*fbm3(v3(p*8.,T*.2),63,3)+.030*r+.24*(ch-.86)+.05*(h-.5)+.016*fi*ti.exp(-((e-.03)/.03)**2); f=v3(0.)
                for q in ti.static(range(3)): x=.5+.5*ti.cos(6.2831853*2.*t_/lam[q]); f[q]=x*x*(.35+.65*x)+.06
                lu=f.dot(v3(.3,.55,.15)); f=mix(v3(lu*.8+.08),f*.9+.05,.80)*v3(.74,1.04,1.02); sheen=(ti.pow(ch,7.)*.42+ti.pow(ch,46.)*1.2)*(.35+.65*sh)*inn*(1.-.45*raft)*.52
                C+=v*mix(1.,mix(.55,.74,raft),m)*mix(v3(.985,1.,1.02),v3(.50,.90,.90),m)*mix(v3(1.),.42+1.05*f,.72*m)+f*sheen*.30*m      # 膜盘本身：蛋白发白，膜上是一层层薄膜叠出来的干涉色
                sp=ti.pow(ti.max(n.dot(Hv),0.),26.)*sh*.34+ti.pow(1-n[2],2.5)*.30*ao; sp*=(1-ck)*.40; rim=(ti.exp(-((e-.012)/.016)**2)*.05+ti.exp(-((em-.010)/.016)**2)*.030)*fi*(.3+.7*sh)*dif*.6; C+=(sp+rim)*(.55+.9*f)*m
                C+=(v3(.022,.070,.066)*(1-inn)*(1-deep*.75)*(.62+.45*sat(fbm3l(v3(p*7.,3.),67,px*7.,4,.6)+.35))+v3(.010,.040,.045)*inn*(.6+.8*noise3(v3(p*1.3,5.),68)))*.30*m2        # 反光膜的蓝绿光从盘缝里透上来
                # 每根视杆是一根光导纤维，反光膜的光从里面透出来
                hue=rnd2(k,8,8)-.5; me=1. if ctr.norm()<.1 else 0.; amp=.30+1.30*rnd2(k,7,8)**2.; amp=mix(amp,.50,me)*(1+.05*ti.sin(T*1.3+h*60.)+.03*ti.sin(T*2.3+h*200.))
                th=hit0+.4+2.3*rnd2(k,2,31); on=1. if rnd2(k,1,31)<.045 else 0.
                if me>.5: th=hit0; on=1.
                dt=T-th; amp*=1-.62*on*ss(0.,1.3,dt)*(1-.80*ss(1.8,4.6,dt))       # 被光子击中：慢慢暗下去，再慢慢回来
                off=.10*v2(rnd2(k,11,8)-.5,rnd2(k,12,8)-.5); q2=(d-off).norm()/.93; spk=1+.30*noise3(v3(d*3.4,h*77.+T*.25),117)*lod(px,.30)+.14*noise3(v3(d*9.,h*40.),115)*lod(px,.11)
                w1=rnd2(k,13,8)**2.2*.9*(1-me); ax=rnd2(k,14,8)*3.1416+T*.05; x1=(d[0]*ti.cos(ax)+d[1]*ti.sin(ax))/.93; sg=.50+.22*rnd2(k,15,8); g0=ti.exp(-(q2/sg)**2)*(.36/(sg*sg)); g1=(x1*x1*3.6+.10)*ti.exp(-(q2/.52)**2)*1.9; mode=(mix(g0,g1,w1)*.98+.26*ti.exp(-((q2-.72)/.24)**2)*(.6+.8*rnd2(k,9,8)))*spk; ins=ss(-.02-.6*px,.10+.6*px,em)        # 光导模式：多数是中心一团，有的分成两瓣，有的带一圈弱环
                det=1-.30*(1-inn)+fi*.55*(raft-.45)*inn; x=(mode*ins*amp+.07)*det*m2; tc=tapetum(p-d*lc,px)*mix(v3(1.),v3(1+.8*hue,1+.10*hue,1-.5*hue),.55*ins)
                C+=KL*tc*x+v3(.26,.52,.47)*mode*mode*amp*ins*.030*m2; C=C*lc
            if lc<1.: C+=(1-lc)*K*tapetum(p,px)
            R.C[i,j]=C
    # ---------- 第二层：神经网 ----------
    @ti.func
    def spikes(s,l,t): # l: 路程，t: 波前到达胞体之后的时间；前沿柔和，后面拖着长尾
        x=l-s.V*t; return ti.exp(-(x/(110. if x>0 else 300.))**2)
    @ti.kernel
    def bend(s,T:ti.f32,P:ti.types.ndarray(dtype=ti.f32,ndim=2),n:ti.i32,m:ti.i32): # 活组织里极轻微的漂动
        for i in range(n):
            for k in range(m): q=v3(P[i,4*k],P[i,4*k+1],0.)/140.; P[i,4*k]+=1.6*noise3(q+v3(0.,0.,T*.16),121); P[i,4*k+1]+=1.6*noise3(q+v3(5.,3.,T*.16),122)
    @ti.kernel
    def nshade(s,T:ti.f32,w:ti.f32):
        R=s.R; L=v3(-.68,.55,.70).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; z=R.Z[i,j]; c=v3(0.); t=v3(1.); e=0.
            if z>-1e8:
                n=R.N[i,j]; q=v3(p,z)/5.; n=(n+.10*v3(noise3(q,124),noise3(q+7.,125),0.)*lod(px,5.)).normalized(); r=A[2]; soma=ss(6.,10.,r); fd=sat(r/(1.4*px)); fd*=fd*(3-2*fd); fd*=ss(mix(.0004,.0018,soma),mix(.0016,.0090,soma),r/w); th=1-ti.exp(-(r*n[2]*.30+.10)); dp=ss(-26.,24.,z)
                tn=v2(n[0],n[1]).norm()/(.8*n[2]+1e-3); sn=tn/ti.sqrt(1+tn*tn); nu=ss(.62,.50,sn+.05*noise3(q,128)); no=ti.exp(-(sn/.13)**2)       # 胞体：透明的小囊，隐约看得见细胞核和核仁
                gr=1+.22*noise3(v3(A[0]*.09,A[1]*3.,p.dot(v2(.10,.07))),129)+.14*noise3(q*1.7,126)*lod(px,3.); irr=mix(sat((n.dot(L)+.45)/1.45)*(.30+.70*R.sh[i,j]),.62,.55*soma); gran=1+soma*((.55*noise3(q*3.1,126)+.45*noise3(q*6.3,127))*(1-.6*nu)-.80*nu+1.5*no)*lod(px,1.5)
                t=v3(1.)-th*fd*mix(v3(.26,.36,.37),v3(.26,.32,.32),soma)*mix(1.,gran,soma); t*=1+fd*mix(1.60,1.05,soma)*(.60*(n[0]*L[0]+n[1]*L[1])-.26*ti.pow(1-n[2],2.))       # 像玻璃丝：一侧把底光折亮，另一侧折暗
                c=v3(.048,.070,.066)*irr*th*fd*gr*gran*(.50+.70*dp)*(1-.20*soma)+ti.pow(ti.max(n.dot(Hv),0.),30.)*R.sh[i,j]*.060*fd*(1-.6*soma)*v3(1.,.97,.90)
                id=ti.cast(ti.round(A[1]),ti.i32)
                if id>=0 and id<s.nn:
                    for a in ti.static(range(2)): t0=s.t0[id,a]; e+=(s.spikes(A[0],T-t0) if ti.abs(A[1]-id)<.2 else 0.)*(1-soma)+soma*.40*ti.exp(-((T-t0-.1)/.80)**2)
                    e*=(.45+.55*n[2])*fd; c+=e*v3(1.1,1.00,.82)*.016
            R.C[i,j]=c; s.X[i,j]=t; s.E[i,j]=e
    # ---------- 第三层：血管 ----------
    @ti.kernel
    def vshade(s,T:ti.f32,w:ti.f32,F:ti.f32):
        R=s.R; L=v3(-.68,.55,.70).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; c=v3(0.); t=v3(1.)
            if R.Z[i,j]>-1e8:
                n=R.N[i,j]; lat=A[1]; kind=ti.floor(A[3]/1000.); r=A[3]-kind*1000.; r2=r*(1+.10*noise2(v2(A[0]/70.,A[2]*.37),161)); ch=ti.sqrt(ti.max(1-lat*lat,0.)); th=2*r2*ch*ti.sqrt(ch); den=1.; art=1. if kind<1.5 else 0.; thin=sat(r/(.62*px))
                if kind<.5: # 毛细血管：单列红细胞
                    x=(A[0]-F*95.)/12.5; f0=ti.floor(x); I=ti.cast(f0,ti.i32); id=ti.cast(A[2],ti.i32); f=x-f0-.5-.25*(rnd2(I,id,141)-.5); on=.25+.75*rnd2(I,id,142); on=on if rnd2(I,id,143)>.14 else .0; e2=(f/.44)**2+(lat*(.80+.25*f))**2; cell=on*ss(1.5,.25,e2); l=lod(px,9.); den=mix(.54,.34+.52*cell,l)
                else: # 小动脉、小静脉：轴心流得快，红细胞挤成一缕缕
                    dr=1. if kind<1.5 else -.62; tx=0.; gr=0.      # 管心快、管壁慢：两份流动的纹理轮流归位，纹理不会越拉越斜
                    for a in ti.static(range(2)): ph=F*1.8+.5*a; I=ti.floor(ph); ph-=I; x=A[0]-300.*dr*(F-(ph-.5)*.42*lat*lat)+I*517.; g=1-ti.abs(2*ph-1); tx+=g*fbm2l(v2(x/46.,lat*2.2+A[2]*.37),143,px/30.,4,.6); gr+=g*noise2(v2(x/7.5,lat*r/3.2),146)*lod(px,8.)
                    den=(1+.20*tx+.30*gr)*(1-.25*ss(.70,1.,ti.abs(lat)))
                ab=mix(v3(.0125,.058,.056),v3(.0078,.044,.041),art)*(3.4 if kind<.5 else mix(1.05,.66,ss(8.,60.,r))); t=ti.exp(-ab*th*den*thin); dif=.25+.95*sat((n.dot(L)+.35)/1.35)*(.4+.6*R.sh[i,j]); op=1-t[1]
                c=mix(v3(.040,.0085,.0095),v3(.078,.0165,.0110),art)*op*op*dif*thin*1.35
                gl=ti.exp(-((lat+.14)/.24)**2)*ss(7.,26.,r)*(.35+.9*sat(.5+.9*noise2(v2(A[0]/130.,A[2]),139)))*mix(.35,1.,art); c+=gl*v3(.060,.044,.034)*.95      # 管壁中央一线柔和的反光，时断时续
            R.C[i,j]=c; s.X[i,j]=t
    # ---------- 镜头 ----------
    @ti.kernel
    def down(s,a:ti.template(),b:ti.template()):
        for i,j in b: b[i,j]=.25*(a[2*i,2*j]+a[2*i+1,2*j]+a[2*i,2*j+1]+a[2*i+1,2*j+1])
    @ti.kernel
    def down1(s,a:ti.template(),b:ti.template()):
        for i,j in b: b[i,j]=.25*(a[2*i,2*j]+a[2*i+1,2*j]+a[2*i,2*j+1]+a[2*i+1,2*j+1])
    @ti.kernel
    def over(s):
        for I in ti.grouped(s.NS): s.NS[I]=s.NS[I]*s.T1[I]+s.S1[I]; s.NT[I]*=s.T1[I]; s.Eo[I]+=s.E1[I]
    @ti.kernel
    def veil(s): # 脉冲的光也被前面的血管挡住
        for I in ti.grouped(s.Eo): s.Eo[I]*=s.VT[I][1]
    @ti.kernel
    def spill(s,w:ti.f32,a:ti.f32): # 光在细胞之间漫开，缝隙不会是死黑；正中没有颜色的那一小片除外
        for i,j in s.M: k=a*ss(.3,1.2,v2((j+.5-.5*s.W)*w/s.W,(i+.5-.5*s.H)*w/s.W).norm()); s.M[i,j]=s.M[i,j]*(1-.74*k)+s.SN[i,j]*k
    @ti.kernel
    def copyD(s):
        for I in ti.grouped(s.M): q=s.R.D[I]; s.M[I]=v3(q[0],q[1],q[2])
    @ti.kernel
    def copyO(s):
        for I in ti.grouped(s.M): q=s.R.O[I]; s.M[I]=v3(q[0],q[1],q[2])
    @ti.kernel
    def _g(s,a:ti.template(),b:ti.template(),dx:ti.i32,dy:ti.i32,sg:ti.f32,st:ti.i32):
        n=ti.cast(ti.ceil(3.*sg/st),ti.i32)
        for i,j in a:
            r=v3(0.); w=0.
            for q in range(-n,n+1): g=ti.exp(-.5*(q*st/sg)**2); r+=g*a[ti.max(ti.min(i+dy*q*st,s.H-1),0),ti.max(ti.min(j+dx*q*st,s.W-1),0)]; w+=g
            b[i,j]=r/w
    @ti.kernel
    def _b(s,a:ti.template(),b:ti.template(),c:ti.f32,n:ti.i32,ox:ti.f32,oy:ti.f32): # 圆形光圈的虚化，半径 c 像素；(ox,oy) 平移（投影用）
        for i,j in a:
            r=v3(0.)
            for q in range(n): d=c*ti.sqrt((q+.5)/n); th=q*2.399963; r+=a[ti.max(ti.min(int(ti.round(i+oy+d*ti.sin(th))),s.H-1),0),ti.max(ti.min(int(ti.round(j+ox+d*ti.cos(th))),s.W-1),0)]
            b[i,j]=r/n
    def soft(s,a,c,n=72): # 虚化：先用小高斯抹平采样点之间的空隙，再按圆形光圈取平均
        if c<.2: return
        g=max(.5,.99*c/np.sqrt(n)) if c>2.2 else .5*c; s._g(a,s.t,1,0,g,1); s._g(s.t,a,0,1,g,1)
        if c>2.2: s._b(a,s.t,float(np.sqrt(c*c-4*g*g)),n,0.,0.); a.copy_from(s.t)      # 两步合起来的方差与半径 c 的圆斑相同，两种写法之间没有跳变
    @ti.kernel
    def comp(s,w:ti.f32,kn:ti.f32,kv:ti.f32,vg:ti.f32,ex:v3):
        O=v2(OD[0],OD[1])
        for i,j in s.M:
            px=w/s.W; p=v2((j+.5)*px-w*.5,(s.H*.5-i-.5)*px); c=s.M[i,j]
            if kn>0: c=c*mix(v3(1.),s.SN[i,j],.75)
            if kv>0: c=c*mix(v3(1.),s.SV[i,j],.36)
            if kn>0: c=c*s.NT[i,j]+s.NS[i,j]
            # 神经纤维层：轴突细到看不见以后，合成一片丝绸般的光泽，朝视盘汇拢。盖在血管上面薄薄一层
            o=p-O; ro=o.norm(); an=ti.atan2(o[1],-o[0]); an+=.10*ti.sin(an*2.2)*ss(16000.,9000.,ro)+.004*noise2(p/800.,165); f=fbm2l(v2(an*330.,ro/1500.),136,px/48.,5,.62); g=fbm2l(p/700.,166,px/700.,3); k=(.55+.35*g)*ss(.3,40.,p.norm())
            if kv>0: c=c*s.VT[i,j]+s.VS[i,j]
            y=s.VT[i,j][1] if kv>0 else 1.; k*=.45+.55*y; c=c*(1-.20*k)+v3(.018,.036,.034)*k*(1.+.80*f*(.12+.88*y)*ss(20.,300.,p.norm()))
            u=p/w; s.I[i,j]=c*ex*(1.06-vg*u.dot(u))
    def cull(s,G,u,m): h=u*.28125; return G[(np.minimum(G[:,0],G[:,4])<u/2+m)&(np.maximum(G[:,0],G[:,4])>-u/2-m)&(np.minimum(G[:,1],G[:,5])<h+m)&(np.maximum(G[:,1],G[:,5])>-h-m)]
    def view(s,T,w,back=0.): # back: 眼睛退出焦外的程度，弥散圆半径占画面宽的比例
        u=w*1e6; R=s.R; W=s.W; K=s.K; l=lg(u)
        # 第一层：视杆端面和反光膜。浮雕、高低、照明都是固定的；离端面越远的视杆越虚，虚化的圆在世界里大小不变
        R.begin(u); s.geo(T,.95); R.normals(1.); k=sm(lg(30.),lg(120.),l)
        if k<1: R.shadow(-.842,.540,.335,min(.09,u*.12),.006,24); R.occlude(max(.004,2.2*u/1920),min(.14,u*.12),5,1.25); s.ease(k)
        else: s.ease(1.)
        s.shade(T,u,61.2); R._down(); a=.030*W/u; cm=min(a*1.5,.012*W)
        if cm>.3: R._dof(.0,cm/a,cm,.04,int(np.clip(cm*cm*.3,40,130))); s.copyD()
        else: s.copyO()
        a=.24*sm(lg(.8),lg(6.),l)
        if a>0: g=min(1.25/u,.03)*W; q=max(int(g/4),1); s._g(s.M,s.t,1,0,g,q); s._g(s.t,s.SN,0,1,g,q); s.spill(u,a)
        a=.0011*W*sm(lg(110.),lg(430.),l); s.soft(s.M,a)      # 焦点在前面的神经上，身后的视杆极轻微地柔开；它们是缩细了才分不清的，不是虚掉的
        # 第二层：神经。只从画面边缘进来，越缩越细，直到一根根分辨不出
        kn=1. if 40<u<8200 else 0.
        if kn>0:
            k=.55; zr=24.; m=30+.05*u; s.NS.fill(0.); s.NT.fill(1.); s.Eo.fill(0.); rm=.00038*u
            for g,o,zl in s.sl:
                R.begin(u); g=s.cull(g,u,m); g=g[np.maximum(g[:,3],g[:,7])>rm]; P=np.ascontiguousarray(g[:,:8]); br=(g[:,10]%7)/7
                if len(P): s.bend(T,P,len(P),2); R.soft_caps(P,np.stack([g[:,8],g[:,10],g[:,3],br,g[:,9],g[:,10],g[:,7],br],-1).astype(np.float32),k,zr,1.5,.7,1)
                o=o[(np.abs(o[:,0])<u/2+m)&(np.abs(o[:,1])<u*.2813+m)&(o[:,3]>rm)]; P=np.ascontiguousarray(o[:,:4])
                if len(P): s.bend(T,P,len(P),1); R.soft_spheres(P,np.stack([o[:,4],o[:,5],o[:,3],(o[:,5]%7)/7],-1).astype(np.float32),k,zr)
                R.resolve(k,zr); R.normals(.8); R.shadow(-.777,.629,.80,min(46.,u*.1),1.5,20); s.nshade(T,u); s.down(R.C,s.S1); s.down(s.X,s.T1); s.down1(s.E,s.E1); a=min(.02*abs(zl-32.)/u,.0014)*W; s.soft(s.S1,a); s.soft(s.T1,a); s.over()
            s._b(s.NT,s.SN,max(6./u*W,1.),40,-14./u*W*.777,-14./u*W*.629)
        # 第三层：血管
        kv=1. if u>40 else 0.      # 第一根毛细血管在画面宽一百多微米时就从角上进来
        if kv>0:
            v,F=beat(T); g=s.cull(s.ves,u,90+.05*u); R.begin(u); P=np.ascontiguousarray(g[:,:8]); sw=1+.045*min(v,2.)*(g[:,11]==1); P[:,3]*=sw; P[:,7]*=sw; Q=np.stack([g[:,8],g[:,9],g[:,10],g[:,11]*1000+g[:,3]],-1).astype(np.float32)
            if len(P): R.hard_caps(P,Q,.62,0); R.hard_caps(P,Q,.62,1)
            R.normals(.8); R.shadow(-.777,.629,.95,min(150.,u*.12),14.,16); s.vshade(T,u,F); s.down(R.C,s.VS); s.down(s.X,s.VT); a=2.4/u*W; s.soft(s.VS,a); s.soft(s.VT,a); s._b(s.VT,s.SV,max(16./u*W,1.),48,-26./u*W*.777,-26./u*W*.629); s.veil()
        s.comp(u,kn,kv,.55*(1-sm(lg(60.),lg(4000.),l)),v3(*[mix_(1.,float(a)/b/1.06,sm(lg(420.),lg(6000.),l)) for a,b in zip(Glow.P0,KT)])); s.soft(s.I,back*W,110); im=s.I.to_numpy()
        if kn>0 and u<9000: E=s.Eo.to_numpy(); im=im+((lens.blur(E,.0035*W)*.018+lens.blur(E,.014*W)*.018)[...,None]*np.float32([1.2,.94,.68]))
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
    def draw(s,T,w): return s.finish(s.view(T,w)*s.lamp(w),w)
    @ti.kernel
    def ease(s,k:ti.f32):
        for I in ti.grouped(s.R.sh): s.R.sh[I]+=(.77-s.R.sh[I])*k; s.R.ao[I]+=(.76-s.R.ao[I])*k      # 影子细到看不清时归到平均值，亮度不变
def in_pupil(shot,im,t,w):
    """鲸眼那一段的开头：瞳孔里看到的仍是同一片眼底，由瞳孔里的那团光照亮，一直缩小。焦点从眼底慢慢退到虹膜和角膜，血管先细后虚；第 5 秒起就是定稿画面本身"""
    s=getattr(shot,'fund',None)
    if t>=5.: shot.fund=None; return im
    if s is None: s=shot.fund=Fundus(shot.W,shot.H,shot.ctx.cache,shot.ctx.film.f)
    X,Y=lens.grid(shot.W,shot.H,w*100); q=np.hypot(X/shot.PUP[0],Y/shot.PUP[1]); a=sm(1.2,5.,t); k=(1-lens.sm(.80,.985,q))*(1-sm(2.6,5.,t)); h=lens.sm(.10,1.6,t+q*2.)[...,None]
    F=s.view(shot.ctx.film.real(shot.shot['t0']+t),w,.0034*a**1.5); L=s.lamp(w); base=L*(1-h)+im*h; return s.finish(base*(1+(F-1)*k[...,None]),w,1-sm(3.,5.,t))
prog=lambda:ti.lang.impl.get_runtime().prog
class Retina(Shot):
    fund=None; key=None      # 四段共用同一个眼底
    def setup(s):
        if Retina.fund is None or Retina.key!=(s.W,s.H,prog()): Retina.fund=Fundus(s.W,s.H,s.ctx.cache,s.ctx.film.f); Retina.key=(s.W,s.H,prog())      # 中间渲过别的镜头时 Taichi 会重新初始化，旧的缓冲区就作废了
    def frame(s,t,w): return Retina.fund.draw(s.shot['t0']+t,w)
make=Retina
