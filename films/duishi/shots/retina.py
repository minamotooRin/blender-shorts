"""眼底：从一根视杆的膜盘端面，一路退到一厘米见方的眼底。单位微米，画面宽 0.4 微米到 1 厘米，全程是同一个世界、同一条代码路径，没有任何叠化。
由远到近三层：视杆拼图与反光膜（z=0）、神经网（z≈25）、血管（z≈60）。每层都钉在世界坐标里，只随画面放宽而缩小；焦点从视杆慢慢前移到神经、再到血管，层与层之间只有景深和投影。
细到不足两个像素的结构按面积平均淡进下一级质感，不闪烁。Fundus.draw(T,w) 也供鲸眼那一段使用：一厘米以后，这片眼底就在瞳孔里。
依据：视杆端面与切迹、反光膜的多边形细胞和暗点（毛细血管穿过反光膜处）、中央无血管区、血红蛋白吸收光谱；光子命中与电信号的亮度是转译。"""
import os, numpy as np, cv2, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot, Ctx, Inner; from shortkit.relief import *
LOOK={'colour':{'ev':.9,'contrast':1.13,'sat':1.1},'rods':{'ev':.9,'contrast':1.13,'sat':1.1},'neurons':{'ev':.9,'contrast':1.13,'sat':1.1},'capillaries':{'ev':.9,'contrast':1.13,'sat':1.1}}      # 与鲸眼相同，接过去时调色不变
SIMS={'neurons':{'script':'sims/neurons.py','args':['{cache}/neurons.npz'],'makes':'neurons.npz'},'capillaries':{'script':'sims/capillaries.py','args':['{cache}/capillaries.npz'],'makes':'capillaries.npz'}}
S=2.3; OD=(2600.*S,-1250.*S)      # 血管骨架放大的倍数（管径不变）与视盘位置：一厘米的画面里，视盘刚好还在右下角外面
def beat(T,P=1.5): # 心跳：流速与走过的路程
    x=np.linspace(50,100,25001); q=x%P; v=.16+2.9*(q/.10)*np.exp(1-q/.10)+.55*np.exp(-((q-.55)/.14)**2); F=np.cumsum(v)*(x[1]-x[0]); return float(np.interp(T,x,v)),float(np.interp(T,x,F))
def push(P,r0,r1): # 中央凹：前面几层往四周让开，正中留出一块不规则的空地。越远挤压越少
    for a in (0,4):
        r=np.hypot(P[:,a],P[:,a+1])+1e-6; th=np.arctan2(P[:,a+1],P[:,a]); q=r0*(1+.16*np.sin(2*th+.7)+.11*np.sin(3*th+2.1)+.06*np.sin(5*th+4.)); k=1+q*np.exp(-r/r1)/r; P[:,a]*=k; P[:,a+1]*=k
        if P.shape[1]<8: break
    return P
def warp(P,l,a,seed): # 走向上叠加几列缓弯，去掉过于圆顺的弧
    g=np.random.default_rng(seed)
    for i in range(7):
        t=g.uniform(0,6.28); k=6.2832/(l*g.uniform(.6,1.8)); f=g.uniform(0,6.28); u=g.uniform(0,6.28); m=a*g.uniform(.4,1.)
        for c in (0,4): h=m*np.sin(k*(P[:,c]*np.cos(t)+P[:,c+1]*np.sin(t))+f); P[:,c]+=h*np.cos(u); P[:,c+1]+=h*np.sin(u)
    return P
def fair(G,m=3,n=14,sort=True): # 每条血管先按路程排好、逐段等分，再把折点磨圆；分叉处的端点不动
    G=G[np.lexsort((G[:,8],G[:,10]))] if sort else G; f=(np.arange(m)/m)[None,:,None]; a,b=G[:,None,:4],G[:,None,4:8]; P=(a+(b-a)*f).reshape(-1,4); Q=(a+(b-a)*(f+1/m)).reshape(-1,4); o=np.repeat(G,m,0); o[:,:4],o[:,4:8]=P,Q; l,h=np.repeat(G[:,8],m),np.repeat(G[:,9],m); k=np.tile(np.arange(m),len(G))/m; o[:,8]=l+(h-l)*k; o[:,9]=l+(h-l)*(k+1/m)
    j=(o[1:,10]==o[:-1,10])&(np.abs(o[1:,0]-o[:-1,4])+np.abs(o[1:,1]-o[:-1,5])<1.)       # 第 i 段末端与第 i+1 段起点相接
    for _ in range(n): x=o[:-1,4:6][j]; y=.25*o[:-1,0:2][j]+.5*x+.25*o[1:,4:6][j]; t=o[:-1,4:6].copy(); t[j]=y; o[:-1,4:6]=t; t=o[1:,0:2].copy(); t[j]=y; o[1:,0:2]=t
    return o.astype(np.float32)
def arc(G): # 形状改过以后，沿每条血管重新量一遍路程，红细胞才不会被拉长
    o=np.lexsort((G[:,8],G[:,10])); L=np.hypot(G[o,4]-G[o,0],G[o,5]-G[o,1]).astype(np.float64); e=np.cumsum(L); i=G[o,10]; f=np.r_[True,i[1:]!=i[:-1]]; b=np.maximum.accumulate(np.where(f,e-L,0.)); G[o,8]=e-L-b; G[o,9]=e-b; return G
sm=lambda a,b,x:float(lens.sm(a,b,x)); lg=np.log; mix_=lambda a,b,t:a+(b-a)*t
CW=.470      # 正中这一小片（微米）沿用“信号级联”里那些分子的真实位置，所以从上一段过来，蛋白一颗都不换
def core(cache,film=None):
    import hashlib,json,pathlib; d=pathlib.Path(__file__).parent; v=hashlib.sha1((d/'cascade.py').read_bytes()+(d/'retinal.py').read_bytes()+json.dumps(film.key['cascade'],sort_keys=True,default=str,ensure_ascii=False).encode()).hexdigest()[:10] if film else ''; f=cache/f'retina_core_{v}.npy'   # 上一段改过就重画
    if not f.exists():
        import cascade; g=Inner(film,'cascade'); im=cascade.make(Ctx(g,1920,1080,30),g.key['cascade']).frame(10.,CW*1e-6).mean(-1); X,Y=lens.grid(1920,1080,1.); im=im/(1.06-.55*(X*X+Y*Y)); t=f.with_name(f'{f.stem}_{os.getpid()}.npy'); np.save(t,im.astype(np.float16)); os.replace(t,f)
    a=np.load(f).astype(np.float32); return np.stack([a]+[cv2.GaussianBlur(a,(0,0),.5*2**k) for k in range(1,5)])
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
@ti.func
def tapetum(p,px):
    """反光膜在世界坐标 p（微米）处的颜色。从几微米到几厘米都用这一个函数，所以拉远时底色从不跳变"""
    b1=fbm3l(v3(p/2600.,1.),134,px/2600.,8,.44); b2=fbm3l(v3(p/9000.,4.),135,px/9000.,3,.5); b3=fbm3l(v3(p/420.,7.),138,px/420.,7,.60)
    q=p+9.*v2(noise2(p*.021,131),noise2(p*.021+9.,132))+3.2*v2(noise2(p*.11,141),noise2(p*.11+9.,142)); tl=worley2(q/34.,133,.9); lt=lod(px,34.); te=ss(.0,.42,tl[0][1]-tl[0][0]); ti_=(tl[0][2]-.5)*te       # 多边形的反光细胞，每块薄膜厚度略有不同
    th=.47+.38*b1+.46*b2+.13*b3+lt*.10*ti_; c=mix(v3(.012,.105,.190),v3(.018,.190,.200),ss(.12,.46,th)); c=mix(c,v3(.050,.205,.135),ss(.50,.80,th)*.85); c=mix(c,v3(.130,.190,.075),ss(.80,1.10,th)*.7)
    c*=(1.+.34*b3+.12*b1)*(1.+.30*fbm3l(v3(p/52.,9.),143,px/52.,4,.55))*(1.+lt*(.26*ti_-.05*(1-te))); c=mix(v3(c.dot(v3(.3,.55,.15))),c,.82)
    s1=worley2(p/265.+.2*v2(noise2(p/190.,151),noise2(p/190.+5.,152)),153,1.); r=s1[0][0]*265.; a=8.+13.*s1[0][2]; dot=ti.exp(-(r/a)**2*.8)*(.35+.65*s1[0][2])*lod(px,26.)+ti.exp(-(r/(a*2.6))**2)*.10    # 毛细血管穿过反光膜留下的小暗点
    return c*(1-dot*v3(.44,.54,.56))
@ti.data_oriented
class Fundus:
    """眼底。draw(T,w)：T 为全片秒数，w 为画面宽（米），返回 (H,W,3) 线性光"""
    def __init__(s,W,H,cache,film=None):
        c=core(cache,film); lumen.init(); s.core=ti.field(ti.f32,c.shape); s.core.from_numpy(c); s.W,s.H,s.K=W,H,W/1920; s.R=Relief(W,H,2); R=s.R; f=lambda n,m:ti.Vector.field(n,ti.f32,m); s.X=f(3,(R.H,R.W)); s.M,s.NS,s.NT,s.VS,s.VT,s.SN,s.SV,s.t,s.I,s.S1,s.T1=[f(3,(H,W)) for _ in range(11)]
        d=np.load(cache/'neurons.npz'); G=d['seg'].astype(np.float32); g=np.random.default_rng(3); G=G[np.minimum(np.hypot(G[:,0],G[:,1]),np.hypot(G[:,4],G[:,5]))>9]; G=fair(push(G,58.,112.),2,6,False); O=d['soma'].astype(np.float32); O[:,:4]=push(O[:,:4],58.,112.); s.so=O; z=(G[:,2]+G[:,6])/2; s.sl=[(G[z<-4],O[O[:,2]<-4],10.),(G[z>=-4],O[O[:,2]>=-4],32.)]     # 按深浅分两层，各有各的景深
        n=int(max(G[:,10].max(),O[:,5].max()))+1; s.nn=n; t=np.full((n,2),999.,np.float32); r=np.hypot(G[:,0],G[:,1])
        for a,(T0,R0) in enumerate(((68.,95.),(70.,230.))): # 两次脉冲：第 68、70 秒时，波前正好扫过画面里看得最清楚的那一圈
            q=np.abs(r-R0*(1+.25*(G[:,10]%7)/7)); o=np.lexsort((q,G[:,10])); u,i=np.unique(G[o,10].astype(int),return_index=True); k=o[i]; t[u,a]=np.where(q[k]<R0*.9,T0-G[k,8]/s.V-.02+g.normal(0,.10,len(k)),999.); t[u[(g.random(len(u))<.35)],a]=999.
        s.t0=ti.field(ti.f32,(n,2)); s.t0.from_numpy(t); s.E=ti.field(ti.f32,(R.H,R.W)); s.Eo=ti.field(ti.f32,(H,W)); s.E1=ti.field(ti.f32,(H,W))
        G=np.load(cache/'capillaries.npz')['seg'].astype(np.float32); G[:,[0,1,4,5,8,9]]*=S; s.ves=arc(fair(warp(warp(push(G,250.,900.),620.,26.,5),230.,9.,6)))
    V=620.      # 脉冲速度，微米每秒
    @ti.func
    def tex(s,p,px): # (亮度, 是否在这一小片之内)；越小看得越粗
        x=(p[0]/CW+.5)*1920.-.5; y=(.5-p[1]*1920./1080./CW)*1080.-.5; q=v2(p[0]/.226,p[1]/.126); k=0.; r=0.; d=ti.pow(ti.abs(q[0]),3.)+ti.pow(ti.abs(q[1]),3.)+.42*noise2(p/.052,171)+.20*noise2(p/.021,172)
        if ti.abs(q[0])<1.02 and ti.abs(q[1])<1.02:
            k=1-ss(.62,.72,d); l=ti.min(ti.max(ti.log(px*1920./CW)/ti.log(2.),0.),3.99); m=ti.cast(l,ti.i32); i=ti.max(ti.min(ti.cast(y,ti.i32),1078),0); j=ti.max(ti.min(ti.cast(x,ti.i32),1918),0); a=sat(x-j); b=sat(y-i)
            for e in ti.static(range(2)): g=m+e; r+=((s.core[g,i,j]*(1-a)+s.core[g,i,j+1]*a)*(1-b)+(s.core[g,i+1,j]*(1-a)+s.core[g,i+1,j+1]*a)*b)*((1-l+m) if e==0 else l-m)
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
                e=ti.min(disc_sd(d,h,T),em-.045); und=.016*noise3(v3(p*1.7,T*.35),51)+.006*noise3(v3(p*6.,T*.5),52); l1=lod(px,.060); l2=lod(px,.026); rf=noise3(turn(v3(p*17.,h*9.),1),53)+.6*l2*noise3(turn(v3(p*41.,h*9.),2),54)+.08; raft=mix(.45,ss(.02,.28,rf),l1); pr=0.
                if e>0:
                    q=p+.0016*v2(noise3(v3(p*70.,T*1.5),55),noise3(v3(p*70.+5.,T*1.5),56)); l3=sat(1.6-px/.0040*2.4); w=worley2(rot2(q,.35)/v2(.0046,.0037),57,.80); id=w[0][2]; ra=.52+.16*((id*17.)%1.); bump=ti.sqrt(ti.max(1-(w[0][0]/ra)**2,0.)); keep=1. if id<.90 else 0.; raft=mix(raft,ti.max(ss(.10,.20,rf+.55*(id-.5)),1. if id<.075 else 0.),l1*l3)      # 片区的边是参差的，外面还散着零星几颗
                    on=raft*ss(.018,.045,e)*mix(.92,keep,l3); pr=on*mix(.62,ti.min(bump*1.3,1.)*(.75+.5*((id*31.)%1.)),l3); z=und+.0020*on*bump*l3+.0040*ti.exp(-((e-.016)/.014)**2)*(1-ss(.0,.0035,.0035-e))-.0045*ti.exp(-((e-.055)/.032)**2)
                elif em>.012: # 盘缘与细胞膜之间：下面一层层膜盘的边沿
                    g=-e+.0045*noise3(v3(p*9.,2.),58); l_=ti.floor(ti.max(g,0.)/.0062); fr=ti.max(g,0.)/.0062-l_; z=und-.012-.026*l_-.012*fr*fr; z=ti.max(z,-.30+.026*fbm3(v3(p*5.,1.),66,3))
                else: # 细胞膜的管壁，和外面软而半透明的基质
                    z=und-.110+.010*noise3(v3(p*11.,4.),59)-.50*ss(.012,-.10,em)+.030*noise3(v3(p*7.,8.),60)*ss(.0,-.06,em)
                z=ti.max(z,-.60)*fi
            R.Z[i,j]=z+lv-.45*lz*ss(.0,-.10,em)*lod(px,2.); R.A[i,j]=v4(e,em,pr,raft)
    @ti.kernel
    def near(s,T:ti.f32,w:ti.f32,col:ti.f32,G:ti.f32,exA:ti.f32):
        R=s.R; L=v3(-.78,.50,.62).normalized(); Hv=(L+v3(0.,0.,1.)).normalized(); lam=v3(.612,.549,.465)
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; n=R.N[i,j]; e=A[0]; em=A[1]; C=v3(0.); lc=lod(px,2.); fi=lod(px,.34); c=v4(0.); d=v2(0.,0.)
            if lc>0.: c=hexcell(p/2.,40,.30); d=v2(c[0],c[1])*2.
            h=c[3]; k=ti.cast(h*9e4,ti.i32); ctr=p-d; r=d.norm(); inn=mix(ss(-.12,.12,.80-r),ss(-.001-.5*px,.002+.5*px,e),fi)
            if True: # 近看：侧光下的膜盘，叠层薄膜的干涉色；m 是颜色像水痕一样渗开的程度
                m=ss(-.18,.22,col*1.36-.22+.30*fbm3(v3(p*2.4,1.7),64,4)-.18*p.norm()/w); dif=sat((n.dot(L)+.30)/1.30); alb=mix(mix(.050,.13,m),.34,A[2])*mix(.45,1.,inn)*(.9+.2*h); irr=dif*(.05+.95*R.sh[i,j])*2.5+(.18+.12*n[1])*R.ao[i,j]; deep=ti.exp(ti.min(R.Z[i,j],0.)/.16) if w<4. else 1.; v=alb*irr*mix(.45,1.,deep); co=s.tex(p,px); ck=co[1]; v=mix(v,co[0]*1.70,ck); A[2]=mix(A[2],ss(.10,.42,co[0]),ck); n=mix(n,v3(0.,0.,1.),ck); v+=ck*.146*m*(1-A[2])
                g2=v2(noise3(v3(p*1.15+2.,T*.10),71)+.45*noise3(v3(p*2.9,T*.15),73),noise3(v3(p*1.15+9.,T*.10),72)+.45*noise3(v3(p*2.9+4.,T*.15),74)); nm=(v3(n[0]*.55+g2[0]*.42,n[1]*.55+g2[1]*.42,1.)).normalized(); ch=ti.max(nm.dot(Hv),0.)
                t_=.262+.105*noise3(v3(p*.70+3.,T*.08),61)+.050*noise3(v3(p*1.9,T*.13),62)+.020*fbm3(v3(p*8.,T*.2),63,3)+.050*r+.28*(ch-.86)+.05*(h-.5)+.020*ti.exp(-((e-.03)/.03)**2); f=v3(0.)
                for m in ti.static(range(3)): x=.5+.5*ti.cos(6.2831853*2.*t_/lam[m]); f[m]=x*x*(.35+.65*x)+.06
                lu=f.dot(v3(.3,.55,.15)); f=mix(v3(lu*.8+.08),f*.9+.05,.86); sheen=(ti.pow(ch,7.)*.42+ti.pow(ch,46.)*1.55)*(.35+.65*R.sh[i,j])*inn*(1.-.45*A[2]); film=mix(v3(lu),f,m); base=v*mix(1.,mix(.52,.86,A[2]),m)*mix(v3(1.),v3(.86,.93,1.02),m)*mix(v3(1.),.42+1.05*f,.72*m)+film*sheen*mix(.07,1.15,m)
                sp=ti.pow(ti.max(n.dot(Hv),0.),26.)*R.sh[i,j]*.34+ti.pow(1-n[2],2.5)*.30*R.ao[i,j]; sp*=1-ck; rim=(ti.exp(-((e-.012)/.016)**2)*.05+ti.exp(-((em-.010)/.016)**2)*.030*fi)*(.3+.7*R.sh[i,j])*dif
                tap=v3(.022,.070,.066)*(1-inn)*(1-deep*.75)*m*(.62+.45*sat(fbm3(v3(p*7.,3.),67,4,.6)+.35))+v3(.010,.040,.045)*inn*m*(.6+.8*noise3(v3(p*1.3,5.),68))       # 反光膜的蓝绿光从盘缝里透上来
                C+=((base+(sp*(.35+.65*(1-m))+rim)*mix(v3(1.),.55+.9*f,.8*m)+tap)*mix(v3(.985,1.,1.02),v3(1.03,1.,.98),m))*exA*(1-G)
            R.C[i,j]=C
    @ti.kernel
    def far(s,T:ti.f32,w:ti.f32,G:ti.f32,exB:ti.f32,hit0:ti.f32,add:ti.i32):
        R=s.R; L=v3(-.78,.50,.62).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; n=R.N[i,j]; e=A[0]; em=A[1]; C=R.C[i,j] if add>0 else v3(0.); lc=lod(px,2.); fi=lod(px,.34); c=v4(0.); d=v2(0.,0.)
            if lc>0.: c=hexcell(p/2.,40,.30); d=v2(c[0],c[1])*2.
            h=c[3]; k=ti.cast(h*9e4,ti.i32); ctr=p-d; r=d.norm(); inn=mix(ss(-.12,.12,.80-r),ss(-.001-.5*px,.002+.5*px,e),fi)
            if G>0.: # 退开：每根视杆是一根光导纤维，反光膜的光从里面透出来
                tc=tapetum(ctr if px<.8 else p,px); amp=1.; x=.46
                if lc>0.:
                    q=r/(.93*(1.+.07*(rnd2(k,3,9)-.5))); hue=rnd2(k,8,8)-.5; me=1. if ctr.norm()<.1 else 0.; amp=.32+1.25*rnd2(k,7,8)**2.; amp=mix(amp,1.15,me)*(1+.07*ti.sin(T*1.7+h*60.)+.04*ti.sin(T*4.1+h*200.))
                    th=hit0+.4+2.3*rnd2(k,2,31); on=1. if rnd2(k,1,31)<.045 else 0.
                    if me>.5: th=hit0; on=1.
                    dt=T-th; amp*=1-.86*on*ss(0.,.45,dt)*(1-.80*ss(1.3,3.6,dt))       # 被光子击中：先暗下去，再慢慢回来
                    off=.10*v2(rnd2(k,11,8)-.5,rnd2(k,12,8)-.5); q2=(d-off).norm()/.93; spk=1+.30*noise3(v3(d*3.4,h*77.+T*.25),117)*lod(px,.30)+.14*noise3(v3(d*9.,h*40.),115)*lod(px,.11)
                    w1=rnd2(k,13,8)**2.2*.9*(1-me); ax=rnd2(k,14,8)*3.1416+T*.05; x1=(d[0]*ti.cos(ax)+d[1]*ti.sin(ax))/.93; sg=.50+.22*rnd2(k,15,8); g0=ti.exp(-(q2/sg)**2)*(.36/(sg*sg)); g1=(x1*x1*3.6+.10)*ti.exp(-(q2/.52)**2)*1.9; mode=(mix(g0,g1,w1)*.98+.26*ti.exp(-((q-.72)/.24)**2)*(.6+.8*rnd2(k,9,8)))*spk; ins=ss(-.02-.6*px,.10+.6*px,em); body=mode*ins        # 光导模式：多数是中心一团，有的分成两瓣，有的带一圈弱环
                    x=mix(.46,body*amp+.07,lc); tc*=mix(v3(1.),v3(1+.8*hue,1+.10*hue,1-.5*hue),lc*.55*ins)
                    det=1+fi*(.55*(A[3]-.45)*inn-.30*(1-inn)); x*=det
                    fl=v3(.150,.105,.100)*sat((n.dot(L)+.25)/1.25)*(.35+.65*R.sh[i,j])*ss(.0,.05,em)*(.7+.6*rnd2(k,5,8)); C+=(fl*.36+v3(.40,.52,.46)*mode*mode*amp*.055)*lc*G*exB       # 端面自己的一点肉色反光和中心的亮斑
                C+=tc*x*3.05*G*exB
            R.C[i,j]=C
    # ---------- 第二层：神经网 ----------
    @ti.func
    def spikes(s,l,t): # l: 路程，t: 该细胞启动后的时间；一次脉冲后面跟一个弱的
        r=0.
        for k in range(2): x=l-s.V*(t-.34*k); r+=ti.exp(-(x/(24. if x>0 else 88.))**2)*(1.-.5*k)*(1. if t-.34*k>0 else 0.)
        return r
    @ti.kernel
    def bend(s,T:ti.f32,P:ti.types.ndarray(dtype=ti.f32,ndim=2),n:ti.i32,m:ti.i32): # 活组织里极轻微的漂动
        for i in range(n):
            for k in range(m): q=v3(P[i,4*k],P[i,4*k+1],0.)/140.; P[i,4*k]+=1.6*noise3(q+v3(0.,0.,T*.16),121); P[i,4*k+1]+=1.6*noise3(q+v3(5.,3.,T*.16),122)
    @ti.kernel
    def nshade(s,T:ti.f32,w:ti.f32,k:ti.f32):
        R=s.R; L=v3(-.68,.55,.70).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; z=R.Z[i,j]; c=v3(0.); t=v3(1.); e=0.
            if z>-1e8:
                n=R.N[i,j]; q=v3(p,z)/5.; n=(n+.10*v3(noise3(q,124),noise3(q+7.,125),0.)*lod(px,5.)).normalized(); r=A[2]; soma=ss(6.,10.,r); fd=sat(r/(1.4*px)); fd*=fd*(3-2*fd); th=1-ti.exp(-(r*n[2]*.30+.10)); dp=ss(-26.,24.,z)
                tn=v2(n[0],n[1]).norm()/(.8*n[2]+1e-3); sn=tn/ti.sqrt(1+tn*tn); nu=ss(.62,.50,sn+.05*noise3(q,128)); no=ti.exp(-(sn/.13)**2)       # 胞体：透明的小囊，隐约看得见细胞核和核仁
                gr=1+.22*noise3(v3(A[0]*.09,A[1]*3.,p.dot(v2(.10,.07))),129)+.14*noise3(q*1.7,126)*lod(px,3.); irr=mix(sat((n.dot(L)+.45)/1.45)*(.30+.70*R.sh[i,j]),.62,.55*soma); gran=1+soma*((.55*noise3(q*3.1,126)+.45*noise3(q*6.3,127))*(1-.6*nu)-.60*nu+1.1*no)*lod(px,1.5)
                t=v3(1.)-th*fd*mix(v3(.20,.26,.27),v3(.17,.21,.22),soma)*mix(1.,gran,soma); t*=1+fd*mix(1.,.55,soma)*(.60*(n[0]*L[0]+n[1]*L[1])-.20*ti.pow(1-n[2],2.))       # 像玻璃丝：一侧把底光折亮，另一侧折暗
                c=v3(.150,.158,.136)*irr*th*fd*gr*gran*(.50+.70*dp)*(1-.20*soma)+ti.pow(ti.max(n.dot(Hv),0.),30.)*R.sh[i,j]*.045*fd*(1-.6*soma)*v3(1.,.97,.90)
                id=ti.cast(ti.round(A[1]),ti.i32)
                if id>=0 and id<s.nn:
                    for a in ti.static(range(2)): t0=s.t0[id,a]; e+=(s.spikes(A[0],T-t0) if ti.abs(A[1]-id)<.2 else 0.)*(1-soma)+soma*.35*ti.exp(-((T-t0-.05)/.16)**2)
                    e*=(.45+.55*n[2])*fd; c+=e*v3(1.22,1.00,.76)*.125
            R.C[i,j]=c*k; s.X[i,j]=mix(v3(1.),t,k); s.E[i,j]=e*k
    # ---------- 第三层：血管 ----------
    @ti.kernel
    def vshade(s,T:ti.f32,w:ti.f32,F:ti.f32):
        R=s.R; L=v3(-.68,.55,.70).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; c=v3(0.); t=v3(1.)
            if R.Z[i,j]>-1e8:
                n=R.N[i,j]; lat=A[1]; kind=ti.floor(A[3]/1000.); r=A[3]-kind*1000.; r2=r*(1+.10*noise2(v2(A[0]/70.,A[2]*.37),161)); ch=ti.sqrt(ti.max(1-lat*lat,0.)); th=2*r2*ch*ti.sqrt(ch); den=1.; art=1. if kind<1.5 else 0.; thin=sat(r/(.62*px))*(1.-.45*ss(2600.,8000.,w) if kind<.5 else 1.)
                if kind<.5: # 毛细血管：单列红细胞
                    x=(A[0]-F*95.)/12.5; f0=ti.floor(x); I=ti.cast(f0,ti.i32); id=ti.cast(A[2],ti.i32); f=x-f0-.5-.25*(rnd2(I,id,141)-.5); on=.25+.75*rnd2(I,id,142); on=on if rnd2(I,id,143)>.14 else .0; e2=(f/.44)**2+(lat*(.80+.25*f))**2; cell=on*ss(1.5,.25,e2); l=lod(px,9.); den=mix(.54,.34+.52*cell,l)
                else: # 小动脉、小静脉：轴心流得快，红细胞挤成一缕缕
                    dr=1. if kind<1.5 else -.62; tx=0.; gr=0.      # 管心快、管壁慢：两份流动的纹理轮流归位，纹理不会越拉越斜
                    for a in ti.static(range(2)): ph=F*1.8+.5*a; I=ti.floor(ph); ph-=I; x=A[0]-300.*dr*(F-(ph-.5)*.42*lat*lat)+I*517.; g=1-ti.abs(2*ph-1); tx+=g*fbm2l(v2(x/46.,lat*2.2+A[2]*.37),143,px/30.,4,.6); gr+=g*noise2(v2(x/7.5,lat*r/3.2),146)*lod(px,8.)
                    den=(1+.20*tx+.30*gr)*(1-.25*ss(.70,1.,ti.abs(lat)))
                ab=mix(v3(.0125,.058,.056),v3(.0078,.044,.041),art)*(3.6 if kind<.5 else mix(1.25,.62,ss(8.,90.,r))); t=ti.exp(-ab*th*den*thin); dif=.25+.95*sat((n.dot(L)+.35)/1.35)*(.4+.6*R.sh[i,j]); op=1-t[1]
                c=mix(v3(.040,.0085,.0095),v3(.078,.0165,.0110),art)*op*op*dif*thin*1.35
                gl=ti.exp(-((lat+.14)/.24)**2)*ss(7.,26.,r)*(.35+.9*sat(.5+.9*noise2(v2(A[0]/130.,A[2]),139)))*mix(.35,1.,art); c+=gl*v3(.060,.044,.034)*.95; fo=ss(260.,980.,(p-v2(OD[0],OD[1])).norm()+60.*noise2(p/160.,167)); t=mix(v3(1.),t,fo); c*=fo      # 管壁中央一线柔和的反光，时断时续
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
    def spill(s,k:ti.f32):
        for I in ti.grouped(s.M): s.M[I]=s.M[I]*(1-.74*k)+s.SN[I]*k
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
    def comp(s,w:ti.f32,kn:ti.f32,kv:ti.f32,nf:ti.f32,vg:ti.f32,T:ti.f32,ex:ti.f32):
        O=v2(OD[0],OD[1])
        for i,j in s.M:
            px=w/s.W; p=v2((j+.5)*px-w*.5,(s.H*.5-i-.5)*px); c=s.M[i,j]
            if kn>0: c=c*mix(v3(1.),s.SN[i,j],.75*kn)
            if kv>0: c=c*mix(v3(1.),s.SV[i,j],.42)
            if kn>0: c=c*s.NT[i,j]+s.NS[i,j]
            o=p-O; ro=o.norm(); f=0.; k=0.
            if nf>0: # 神经纤维层：一根根轴突细到看不见以后，合成一片丝绸般的光泽，朝视盘汇拢
                an=ti.atan2(o[1],-o[0]); an+=.10*ti.sin(an*2.2)*ss(9000.,2500.,ro)+.012*noise2(p/800.,165); f=fbm2l(v2(an*ro/ti.max(ro,900.)*70.,ro/1500.),136,px/85.,5,.62); g=fbm2l(p/900.,166,px/900.,3); c*=1+.26*nf*fbm2l(p/3600.,168,px/3600.,3)
                od=ss(860.,680.,ro+40.*noise2(o/300.,137)); cup=ss(420.,120.,ro); k=nf*(.55+.45*g)*(.40+ti.exp(-ro/5200.))*(1-.7*od); c=mix(c,v3(.225,.235,.185)*(.72+.20*f+.35*cup),od*.85)
            if kv>0: c=c*s.VT[i,j]+s.VS[i,j]
            y=s.VT[i,j][1] if kv>0 else 1.; k*=.45+.55*y; c=c*(1-.20*k)+v3(.034,.043,.040)*k*(1.+1.45*f*(.12+.88*y))      # 盖在血管上面一层薄薄的白光
            u=p/w; s.I[i,j]=c*ex*(1.07-vg*u.dot(u))
    def cull(s,G,u,m): h=u*.28125; return G[(np.minimum(G[:,0],G[:,4])<u/2+m)&(np.maximum(G[:,0],G[:,4])>-u/2-m)&(np.minimum(G[:,1],G[:,5])<h+m)&(np.maximum(G[:,1],G[:,5])>-h-m)]
    def draw(s,T,w):
        u=w*1e6; R=s.R; W=s.W; K=s.K; l=lg(u); t=T-56.
        # 焦点：先在视杆上，神经从四周进来时慢慢抬起，再抬到血管。弥散圆 = 口径 × 离焦距离 ÷ 画面宽
        zf=25.*sm(lg(92.),lg(235.),l)+35.*sm(lg(850.),lg(1700.),l); c=lambda z:min(.10*abs(z-zf)/u,.035)*W
        # 第一层
        lz=.95*sm(lg(2.6),lg(13.),l); G=sm(lg(2.3),lg(13.),l); R.begin(u); s.geo(T,lz); R.normals(mix_(1.,.35,sm(lg(4.),lg(30.),l)))
        if u<420: R.shadow(-.842,.540,mix_(.335,1.,sm(lg(3.),lg(14.),l)),min(mix_(.09,1.6,sm(lg(3.),lg(14.),l)),u*.12),mix_(.006,.5,sm(lg(3.),lg(14.),l)),24); s.lit(sm(lg(150.),lg(410.),l))
        else: s.lit(1.)
        if u<60: R.occlude(max(.004,2.2*u/1920),min(.14,u*.12),5,1.25)
        ev=float(np.interp(t,[0.,1.2,2.4,4.],[-.15,.2,.25,.12])); col=float(np.interp(t,[-.034,0.,.12,.5,1.2,3.,5.],[-.6,.07,.24,.36,.54,.88,1.1])); G<1 and s.near(T,u,col,G,2**(ev-.9)); s.far(T,u,G,1.,61.2,int(G<1)) if G>0 else None
        R._down(); cm=(5.+15.*sm(lg(.9),lg(2.4),l)-2.*sm(lg(3.),lg(12.),l))*K*min(1.,(14./u)**.6)
        if cm>.5 and u<700: R._dof(.0,mix_(.40,1.9,sm(lg(3.),lg(12.),l)),cm,mix_(.05,.30,sm(lg(3.),lg(12.),l)),int(np.clip(cm*cm*.3,40,130))); s.copyD()
        else: s.copyO()
        if G>0: g=min(1.25/u,.03)*W; q=max(int(g/4),1); s._g(s.M,s.t,1,0,g,q); s._g(s.t,s.SN,0,1,g,q); s.spill(.40*G)      # 光在细胞之间漫开，缝隙不会是死黑
        s.soft(s.M,c(0.))
        # 第二层
        kn=1-sm(lg(1250.),lg(2700.),l); kn=kn if u>55 else 0.
        if kn>0:
            k=.55; zr=24.; m=30+.05*u; s.NS.fill(0.); s.NT.fill(1.); s.Eo.fill(0.)
            for g,o,zl in s.sl:
                R.begin(u); g=s.cull(g,u,m); P=np.ascontiguousarray(g[:,:8]); br=(g[:,10]%7)/7
                if len(P): s.bend(T,P,len(P),2); R.soft_caps(P,np.stack([g[:,8],g[:,10],g[:,3],br,g[:,9],g[:,10],g[:,7],br],-1).astype(np.float32),k,zr,1.5,.7,1)
                o=o[(np.abs(o[:,0])<u/2+m)&(np.abs(o[:,1])<u*.2813+m)]; P=np.ascontiguousarray(o[:,:4])
                if len(P): s.bend(T,P,len(P),1); R.soft_spheres(P,np.stack([o[:,4],o[:,5],o[:,3],(o[:,5]%7)/7],-1).astype(np.float32),k,zr)
                R.resolve(k,zr); R.normals(.8); R.shadow(-.777,.629,.80,min(46.,u*.1),1.5,20); s.nshade(T,u,kn); s.down(R.C,s.S1); s.down(s.X,s.T1); s.down1(s.E,s.E1); a=c(zl); s.soft(s.S1,a); s.soft(s.T1,a); s.over()
            s._b(s.NT,s.SN,max(6./u*W,c(24.),1.),40,-14./u*W*.777,-14./u*W*.629)
        # 第三层
        kv=1. if u>330 else 0.
        if kv>0:
            v,F=beat(T); g=s.cull(s.ves,u,90+.05*u); R.begin(u); P=np.ascontiguousarray(g[:,:8]); sw=1+.045*min(v,2.)*(g[:,11]==1); P[:,3]*=sw; P[:,7]*=sw; Q=np.stack([g[:,8],g[:,9],g[:,10],g[:,11]*1000+g[:,3]],-1).astype(np.float32)
            if len(P): R.hard_caps(P,Q,.62,0); R.hard_caps(P,Q,.62,1)
            R.normals(.8); R.shadow(-.777,.629,.95,min(150.,u*.12),14.,16); s.vshade(T,u,F); s.down(R.C,s.VS); s.down(s.X,s.VT); a=max(c(60.),3.2/u*W); s.soft(s.VS,a); s.soft(s.VT,a); s._b(s.VT,s.SV,max(26./u*W,a,1.),48,-46./u*W*.777,-46./u*W*.629); s.veil()
        s.comp(u,kn,kv,sm(lg(500.),lg(2600.),l),.45+.40*sm(lg(60.),lg(1500.),l),T,1-.38*sm(lg(70.),lg(700.),l))
        # 一厘米以后焦点离开视网膜，朝虹膜退去，眼底化成一团光
        fo=sm(lg(9800.),lg(30000.),l); s.soft(s.I,.075*fo**1.8*W,110); im=s.I.to_numpy()
        if kn>0: E=s.Eo.to_numpy(); im=im+((lens.blur(E,max(.0035*W,c(24.)*.6))*.11+lens.blur(E,.014*W)*.11)[...,None]*np.float32([1.2,.94,.68]))
        b=np.minimum(im,2.); im=im*.86+lens.blur(b,.0045*W)*.12+lens.blur(b,.022*W)*.08       # 光在组织里漫开
        ca=.0011*(1-sm(lg(5000.),lg(9000.),l))
        if ca>0:
            for q,sg in ((0,1+ca),(2,1-ca)): im[...,q]=cv2.warpAffine(im[...,q],np.float32([[sg,0,(1-sg)*(W-1)/2],[0,sg,(1-sg)*(s.H-1)/2]]),(W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        return im.astype(np.float32)
    @ti.kernel
    def lit(s,k:ti.f32):
        for I in ti.grouped(s.R.sh): s.R.sh[I]+=(1-s.R.sh[I])*k
def in_pupil(shot,im,t,w):
    """鲸眼那一段的开头：瞳孔里看到的仍是同一片眼底。画面宽 1 厘米时整幅都是它，到 3 厘米时已完全失焦，只剩反光膜深处的蓝绿光"""
    g=sm(1.02e-2,3.0e-2,w); s=getattr(shot,'fund',None)
    if g>=1: shot.fund=None; return im
    if s is None: s=shot.fund=Fundus(shot.W,shot.H,shot.ctx.cache,shot.ctx.film.f)
    X,Y=lens.grid(shot.W,shot.H,w*100); m=(1-lens.sm(.70,1.0,np.sqrt((X/1.36)**2+(Y/1.02)**2)))*(1-g); F=s.draw(shot.ctx.film.real(shot.shot['t0']+t),w); q=sm(1.05e-2,1.7e-2,w); F[...,0]=F[...,0]*(1-q)+np.minimum(F[...,0],F[...,1]*.60)*q      # 焦外的光团归到蓝绿，视盘不会化成一个红点
    return lens.blur(im,.016*(1-g)*shot.W)*(1-m)[...,None]+F*m[...,None]      # 虹膜和反光膜此时也还在焦外
prog=lambda:ti.lang.impl.get_runtime().prog
class Retina(Shot):
    fund=None; key=None      # 四段共用同一个眼底
    def setup(s):
        if Retina.fund is None or Retina.key!=(s.W,s.H,prog()): Retina.fund=Fundus(s.W,s.H,s.ctx.cache,s.ctx.film.f); Retina.key=(s.W,s.H,prog())      # 中间渲过别的镜头时 Taichi 会重新初始化，旧的缓冲区就作废了
    def frame(s,t,w): return Retina.fund.draw(s.shot['t0']+t,w)
make=Retina
