"""雷暴、气辉、地球三段共用的地球渲染器（Taichi，处理器和显卡通用）。画面宽 2 万米到 1 亿米都能拍，海的纹理一段也用它。
样张 s22_earth.py 是定稿：画面宽 2.37e7 米时与它一致。贴近时云、海、陆补上更细的倍频（以地面为锚，推拉时不滑动、不闪烁）。
陆地颜色 NASA Blue Marble，城市灯光 NASA Black Marble 2016，岛屿轮廓取自真实地形；云、雷暴和气辉波纹由程序生成。"""
import os, sys, importlib.util, numpy as np, cv2, taichi as ti
from shortkit import tix, lens, lumen; from shortkit.stage import Shot, fine; from shortkit.noise import band2
from island import Isles, KL, town, swell_clock; from thunder import Thunder; from shortkit.tix import v2, v3, v4, sat, ss, mix, noise2, noise3, fbm2, fbm2l, fbm3, ridge2, tex2c, worley2, rot2, rnd2
LOOK={'storm':[[0,{'ev':1.05,'contrast':1.13,'sat':1.}],[6.2,{'ev':.95,'contrast':1.13,'sat':1.}]],'airglow':[[0,{'ev':.95,'contrast':1.13,'sat':1.}],[3.8,{'ev':.75,'contrast':1.12,'sat':1.}]],'earth':{'ev':.7,'contrast':1.12,'sat':1.}}
SIMS={'ocean_flow':{'script':'sims/ocean_flow.py','args':['{cache}/ocean_flow.npz'],'makes':'ocean_flow.npz'},'isles':{'script':'sims/isles.py','args':['{cache}/chichijima_dem.npz','{cache}/island_raw.npz','{cache}/isles.npz'],'makes':'isles.npz','needs':['chichijima_dem','island_raw']},'chichijima_dem':{'script':'tools/fetch_terrain.py','args':[],'makes':'chichijima_dem.npz'},'island_raw':{'script':'tools/fetch_island.py','args':[],'makes':'island_raw.npz','needs':['chichijima_dem']}}
RE=6.371e6; rad=np.radians; PREF=2*1.86/3840          # 定稿样张里一个超采样像素对应的长度（地球半径为 1）
CLEAR=[float(np.log(x)) for x in (2.4e4,1.5e5)]      # 海的纹理一段：画面窄于前者（米）时海上没有云，宽到后者云就齐了。取对数
WIDE=16./6371      # 画外多算多宽一圈云：影子最长 12 公里
v3t=ti.types.vector(3,ti.f32)
def vec(lat,lon): lat,lon=rad(lat),rad(lon); return np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
c0=vec(27.05,142.15); east=vec(0,232.15); north=np.cross(c0,east)
def toward(az,alt): return np.cos(rad(alt))*(np.sin(rad(az))*east+np.cos(rad(az))*north)+np.sin(rad(alt))*c0
sun=vec(9.45,180-15*(13+54/60)); moon=toward(280,27); mpole=vec(80.7,-72.7)
E_,N_,C0_,S_,M_,B_=[v3(*[float(x) for x in q]) for q in (east,north,c0,sun,moon,mpole)]
CYC=[(44,160,.13,1.05),(52,118,.12,.75),(38,190,.15,.95),(57,178,.10,.8),(33,129,.07,.55),(9,137,.085,1.15),(-38,120,.13,-1.),(-45,165,.14,-1.),(-12,150,.06,-.7),(63,140,.10,.7),(24,170,.16,-.45)]
CLR=[(35.6,137.6,.060,1.5),(39.8,141.0,.050,1.1),(33.,131.,.05,.8)]
# 雷暴：定稿样张里的 6 处 (纬度, 经度, 半径 公里)
_r=np.random.default_rng(6); FAR=[]
for a,o in ((8,136),(5,148),(-4,141),(24,114),(3,118),(-9,128)): FAR.append((a+_r.normal(0,1.2),o+_r.normal(0,1.2),70.,_r.uniform(.3,.8)))
_q=np.random.default_rng(61)
for a,o in ((1,103),(-3,112),(11,96),(17,107),(-7,146),(9,158),(2,166),(-12,136),(-17,124),(13,87),(5,125),(-2,90),(-10,163),(12,154)): FAR.append((a+_q.normal(0,1.5),o+_q.normal(0,1.5),_q.uniform(40.,80.),_q.uniform(.16,.55)))   # 赤道一带夜里的其余雷暴：月光收掉以后，夜半球靠它们、灯火、气辉和极光活着
LOCAL=[]   # 近景的积雨云另在 thunder.py 里画
MOON=.12   # 当天是上弦月，月光只有满月的一成。贴着海面时曝光长，月光照得见云；拉到看见整个地球，曝光由晨昏线那边的日光定，月光只剩极淡的一层
DUSK=-.146083   # sin(-8.4°)：太阳落到地平线下 8.4 度，曙暮光到此为零；灯火从 9 度才开始亮，到 18 度（天文昏影终）全亮。两者不重叠，中间还空着一线
def flashes(n,T0,T1,seed): # 每处雷暴的闪光时刻：一次先导加几次回击
    r=np.random.default_rng(seed); o=[]
    for i in range(n):
        t=T0+r.uniform(0,1.2)
        while t<T1: k=r.integers(2,6); a=r.uniform(.35,1.)**1.5; o+=[(i,t+j*r.uniform(.035,.085),a*r.uniform(.45,1.),r.uniform(-.55,.55),r.uniform(-.55,.55)) for j in range(k)]; t+=r.exponential(1.35 if i%3 else .8)+.12
    return np.array(o,np.float32)
@ti.func
def tex2(f,u,v): # 双线性；经度方向循环
    h,w=f.shape[0],f.shape[1]; x=u*w-.5; y=v*h-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); i0=I%w; i1=(I+1)%w; j0=ti.max(ti.min(J,h-1),0); j1=ti.max(ti.min(J+1,h-1),0)
    return (f[j0,i0]*(1-a)+f[j0,i1]*a)*(1-b)+(f[j1,i0]*(1-a)+f[j1,i1]*a)*b
@ti.data_oriented
class Mip: # 逐级减半的贴图
    def __init__(s,a,n): s.f=[]; s.n=n; [s.f.append(tix.field(a if i==0 else cv2.resize(a,(a.shape[1]>>i,a.shape[0]>>i),interpolation=cv2.INTER_AREA),a.ndim==3)) for i in range(n)]; s.w=a.shape[1]
    @ti.func
    def at(s,u,v,px): # px: 一个像素占整张图宽度的几分之一
        l=ti.max(ti.min(ti.log(ti.max(px*s.w,1e-6))/ti.log(2.)+.2,s.n-1.),0.); r=s.f[0][0,0]*0.
        for i in ti.static(range(s.n)):
            w=1-ti.abs(l-i)
            if w>0: r+=w*tex2(s.f[i],u,v)
        return r
@ti.data_oriented
class Earth(Shot,Isles):
    THIN=0.
    CHECK=False      # 自检用（tools/check_night.py）：另记下每个像素的灯火、亮灯那几个采样点上的日光、整个像素的日光（地表、大气、曙暮光合计）、亮灯处最高的太阳高度
    def setup(s):
        lumen.init(); c=s.ctx; W,H=s.W,s.H; f=c.film
        q=f.key['earth']; a,b=q['t0'],q['t1']
        for _ in range(50): m=(a+b)/2; a,b=(m,b) if f.width(m)<1.86*2*RE else (a,m)
        s.Tref=a; s.T3=f.key['storm']['t0']
        s.TX=tix.field(np.stack([band2(1024,8,100+i) for i in range(8)]))
        base=list(importlib.util.find_spec('mpl_toolkits.basemap_data').submodule_search_locations)[0]
        bm=(cv2.imread(base+'/bmng.jpg')[...,::-1].astype(np.float32)/255)**2.2; tp=cv2.resize(cv2.imread(base+'/shadedrelief.jpg',0),(5400,2700),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        se=(((bm[...,2]>bm[...,0]*1.35)&(bm.sum(-1)<.16))|((bm[...,2]>bm[...,0]*1.6)&(bm[...,2]>bm[...,1]*.92))).astype(np.float32); se=cv2.GaussianBlur(se,(0,0),.7)
        s.bm=Mip(bm,5); s.aux=Mip(np.stack([se,cv2.GaussianBlur(tp,(0,0),.9),0*tp],-1),5)
        for nm in ('BlackMarble_2016_3km_gray_geo.tif','BlackMarble_2016_3km_gray.jpg','BlackMarble_2016_01deg_gray_geo.tif','BlackMarble_2016_01deg_gray.jpg'):
            p=os.path.join(c.data,nm)
            if os.path.exists(p): break
        else: sys.exit('缺少夜景数据：请把 NASA 的 BlackMarble_2016_3km_gray.jpg 放进 '+str(c.data)+'，见 data/README.md')
        l=cv2.imread(p,cv2.IMREAD_UNCHANGED); l=l[...,:3].max(-1) if l.ndim==3 else l; l=l.astype(np.float32)/np.iinfo(l.dtype).max; s.li=Mip(np.clip((l-.016)/.984,0,1)**1.5,6)
        s.isles_setup(c.cache,1); s.ti0=f.key['storm']['t0']-f.key['island']['t0']; z=np.load(c.cache/'ocean_flow.npz'); s.of=tix.field(np.stack([z['d'][0],z['d'][1],z['w'].astype(np.float32)],-1),True)
        s.clo=ti.field(ti.f32,(H,W)); s.cg=ti.field(ti.f32,(H,W)); s.cw=ti.field(ti.f32,(W//2,W//2)); s.aux1=ti.Vector.field(3,ti.f32,(H,W)); s.hz=ti.field(ti.f32,(H,W)); s.img=ti.Vector.field(3,ti.f32,(H,W)); s.chk=ti.Vector.field(4,ti.f32,(H,W) if s.CHECK else (1,1))
        cy=[(*vec(a_,o_),s_,g_) for a_,o_,s_,g_ in CYC]; s.nc=len(cy); s.cy=tix.field(np.array(cy),True); s.cl=tix.field(np.array([(*vec(a_,o_),s_,g_) for a_,o_,s_,g_ in CLR]),True)
        cells=[(*vec(a_,o_),k/6371.,1.) for a_,o_,k,_ in FAR]+[(*vec(a_,o_),k/6371.,0.) for a_,o_,k in LOCAL]; s.nf=len(FAR); s.ncell=len(cells); s.cell=tix.field(np.array(cells),True)
        s.famp=np.array([x[3] for x in FAR]+[1.]*len(LOCAL),np.float32); s.fl=flashes(s.ncell,s.T3-3,s.T3+30,77); s.flash=ti.Vector.field(4,ti.f32,s.ncell)
        s.SS=2 if c.q>=1 and fine(s.W,2560) else 1; s.th=Thunder(W,H,s.T3)
        r=np.random.default_rng(9); s.stars=[]
        for k in range(9): n=9000; u=r.random(n)[:,None]; s.stars.append((r.uniform(-.5,.5,(n,2)).astype(np.float32),((lens.C(1.15,.85,.60)*(1-u)+lens.C(.70,.88,1.25)*u)*np.minimum(r.pareto(1.25,n)*.16+.05,14)[:,None]).astype(np.float32)))
    # ---------- 与样张相同的噪声 ----------
    @ti.func
    def T(s,u,v,f,i):
        x=(u*f/8+.137*i)*1024; y=(v*f/8+.311*i)*1024; a=ti.floor(x); b=ti.floor(y); fx=x-a; fy=y-b; A=ti.cast(a,ti.i32); B=ti.cast(b,ti.i32); I=i%8
        wx=v4(-.5*fx+fx*fx-.5*fx**3,1-2.5*fx*fx+1.5*fx**3,.5*fx+2*fx*fx-1.5*fx**3,-.5*fx*fx+.5*fx**3); wy=v4(-.5*fy+fy*fy-.5*fy**3,1-2.5*fy*fy+1.5*fy**3,.5*fy+2*fy*fy-1.5*fy**3,-.5*fy*fy+.5*fy**3); o=0.
        for q,p in ti.static(ti.ndrange(4,4)): o+=wy[q]*wx[p]*s.TX[I,(B+q-1)&1023,(A+p-1)&1023]
        return o
    @ti.func
    def fbmT(s,u,v,f,n,g,i0,px): # px：一个像素的大小；细于两个像素的倍频淡出
        o=0.; a=1.
        for k in range(n):
            w=sat(1.7-px*f*3.)
            if w<=0.: break
            o+=a*w*s.T(u,v,f,i0+k); a*=g; f*=2.03
        return o
    @ti.func
    def ridT(s,u,v,f,n,g,i0):
        o=0.; w=1.; a=1.; t=0.
        for k in range(n): r=sat(1-ti.abs(s.T(u,v,f,i0+k))*.9)**2; o+=a*w*r; w=sat(r*1.6); t+=a; a*=g; f*=2.07
        return o/t
    @ti.func
    def n3(s,Q,f,n,i,g,px):
        w=ti.abs(Q)**3; w/=w.sum()+1e-9; return s.fbmT(Q[1],Q[2],f,n,g,i,px)*w[0]+s.fbmT(Q[0]+3,Q[2],f,n,g,i+1,px)*w[1]+s.fbmT(Q[0],Q[1]+5,f,n,g,i+2,px)*w[2]
    @ti.func
    def flow(s,Q):
        d=ti.asin(ti.max(ti.min(Q[2],1.),-1.))*57.29578; u=.55*ti.exp(-((ti.abs(d)-42)/13)**2)-.22*ti.exp(-(d/14)**2); V=v3(-Q[1],Q[0],0.)*u
        for i in range(s.nc): c=s.cy[i]; k=c[3]; e=v3(c[0],c[1],c[2]); w=ti.min(Q.dot(e),1.); V+=e.cross(Q)*(c[4]*ti.exp(-(1-w)/(k*k))/k)
        return V
    @ti.func
    def geo(s,G): return ti.asin(ti.max(ti.min(G[2],1.),-1.)),ti.atan2(G[1],G[0])
    @ti.func
    def arc(s,G,i): # 到第 i 处雷暴的球面距离（弦长近似）与方向（东、北）
        c=s.cell[i]; d=G-v3(c[0],c[1],c[2]); return d.norm()
    # ---------- 云 ----------
    @ti.kernel
    def clouds(s,F:ti.template(),px:ti.f32,rim:ti.f32,th:ti.f32,tau:ti.f32,near:ti.f32,thin:ti.f32,tm:ti.f32): # F：写进哪张云图；rim>0 时只算画外一圈，画外的云要先把影子投进来
        E=E_; N=N_; C0=C0_
        for y,x in F:
            X=(x+.5-F.shape[1]/2)*px; Y=(F.shape[0]/2-y-.5)*px; r2=X*X+Y*Y; o=0.
            if rim>0. and (ti.abs(Y)>rim*s.H/s.W+WIDE or (ti.abs(X)<rim*.98 and ti.abs(Y)<rim*.98*s.H/s.W)): continue
            if r2<1.:
                P=X*E+Y*N+ti.sqrt(1-r2)*C0; G=v3(ti.cos(th)*P[0]+ti.sin(th)*P[1],-ti.sin(th)*P[0]+ti.cos(th)*P[1],P[2]); Q0=G
                for k in range(3): Q0=Q0-s.flow(Q0)*(tau/3); Q0/=Q0.norm()
                tn=thin
                if thin>0.: tn=ti.min(thin,1-ss(CLEAR[0],CLEAR[1],ti.log(ti.sqrt(X*X+(Y*s.W/s.H)**2)*2*RE*1.9+1.)))   # 越靠外的云越早成形：进画面时已经在那里，跟着变焦从边上进来，不在画面里凭空长出来
                Q=Q0
                for k in range(16): Q=Q-s.flow(Q)*.036; Q/=Q.norm()
                d0=ti.asin(G[2])*57.29578; cov=.62*ti.exp(-((d0-6)/7)**2)+.80*ti.exp(-((ti.abs(d0)-50)/15)**2)-.55*ti.exp(-((ti.abs(d0)-23)/9)**2)+.10
                w1=v3(s.n3(Q,1.6,3,0,.55,0.),s.n3(Q,1.6,3,3,.55,0.),s.n3(Q,1.6,3,5,.55,0.)); big=s.n3(Q+.10*w1,1.7,5,1,.6,0.)
                w2=v3(s.n3(Q0,7.,3,1,.55,0.),s.n3(Q0,7.,3,4,.55,0.),s.n3(Q0,7.,3,6,.55,0.)); fin=s.n3(Q+.03*w2,7.,7,2,.68,0.); cu=s.n3(Q0+.02*s.n3(Q0,8.,2,1,.55,0.),26.,5,4,.6,0.); den=cov+.75*big+.55*fin
                for i in range(s.nc): c=s.cy[i]; a_=ti.acos(ti.min(G.dot(v3(c[0],c[1],c[2])),1.))/c[3]; den+=.75*ti.exp(-(a_/1.1)**2)-(1.3*ti.exp(-(a_/.10)**2) if c[3]<.1 else 0.)
                for i in range(3): c=s.cl[i]; den-=c[4]*ti.exp(-(ti.acos(ti.min(G.dot(v3(c[0],c[1],c[2])),1.))/c[3])**2)
                ci=s.n3(Q+.05*v3(big,fin,big),13.,5,1,.62,0.)
                # 近景补细节：13 公里以下的倍频，积云的菜花状凸起
                lod=0.; bil=0.; u=v2(0.,0.)
                if px<PREF*1.4:
                    lod=s.n3(Q0*1.+.0006*w2,430.,10,3,.60,px); u=v2((G-C0).dot(E),(G-C0).dot(N)); q2=u*520.+.35*v2(noise2(u*900.+tm*.03,5),noise2(u*900.-tm*.03,9)); f_=1.; a_=.5
                    for k in range(6): bil+=a_*(1-ti.abs(noise2(q2*f_+k*3.1+tm*.02*f_,30+k))*2.)*sat(1.7-px*520*f_*3); f_*=2.13; a_*=.56
                den+=.16*lod-tn*1.6; cu+=.55*lod
                o=sat((den-.30)/2.)**.85*ti.max(ti.min(.80+.13*cu+.17*ci+.10*lod,1.25),.12)+.40*ss(0.,1.,(cu-.35-.6*tn+.5*cov+.2*big)/1.3)*ss(0.,1.,(den+.75)/1.1)+.16*ss(0.,1.,(den+.25)/1.2)*sat(.5+.6*ci+.5*lod)
                if near>0.: # 近景的低云：成片的积云有清楚的花菜状边缘，云隙露出海面
                    k_=near*(1-ss(PREF*.30,PREF*1.0,px)); st=.5+.9*noise2(rot2(u,.55)*v2(120.,900.),41)*sat(1.6-px*2700.); o=mix(o,sat((o*1.18+(bil-.40)*1.05*ss(.03,.34,o)+(st-.5)*.22*ss(.03,.4,o)-.20)/.50)*(.62+.55*bil),k_)
            F[y,x]=ti.max(ti.min(o,1.),0.)
    # ---------- 城市灯光与被云挡住的部分 ----------
    @ti.kernel
    def lights(s,fw:ti.f32,th:ti.f32):
        px=fw/s.W; E=E_; N=N_; C0=C0_; S=S_
        for y,x in s.clo:
            X=(x+.5)*px-fw/2; Y=s.H*px/2-(y+.5)*px; r2=X*X+Y*Y; o=v3(0.,0.,0.)
            if r2<1.: P=X*E+Y*N+ti.sqrt(1-r2)*C0; L=s.lamp(P,th,px); Td=ti.exp(-(ti.max(s.clo[y,x],0.)/.20)**1.35); o=v3(L*(1-Td),L*Td,0.)
            s.aux1[y,x]=o
    @ti.func
    def lamp(s,P,th,px):
        G=v3(ti.cos(th)*P[0]+ti.sin(th)*P[1],-ti.sin(th)*P[0]+ti.cos(th)*P[1],P[2]); la,lo=s.geo(G); sa=ti.asin(ti.max(ti.min(P.dot(S_),1.),-1.))*57.29578; dl=(G-C0_).norm()*6371.; return sat(s.li.at(lo/6.2831853+.5,.5-la/3.1415927,px/6.2831853))*ss(0.,1.,(-9-sa)/9)*(1-(1-ss(150.,260.,dl))*(1-ss(.5,1.6,px*6371.)))
    @ti.func
    def cs(s,f,X,Y,px): return tex2c(f,X/(px*s.W)+.5,.5-Y/(px*s.H))
    @ti.func
    def far(s,X,Y,px,out): # 投影子用的云量：出了画面就查画外那一圈（out 为 1 时），不把边上一行一直往外抄
        r=s.cs(s.cg,X,Y,px)
        if out>0. and (ti.abs(X)>px*(s.W*.5-.5) or ti.abs(Y)>px*(s.H*.5-.5)): f=1./(px*s.W+2*WIDE); r=mix(r,tex2c(s.cw,X*f+.5,.5-Y*f),out)
        return r
    @ti.func
    def top(s,c): return ti.max(c-.12,0.)*.00052    # 近景低云的云顶高度（地球半径为 1），最高约 3 公里
    @ti.func
    def sea_extra(s,x,y,px,tm,wid):
        """贴近时海面自己的颜色：中尺度涡旋把浮游植物拉成螺线。x、y、px 单位米。返回 (rgb, 亮度起伏)"""
        n=640; u=(x/460e3+.5)*n-.5; v=(.5-y/460e3)*n-.5; i=ti.floor(u); j=ti.floor(v); a=u-i; b=v-j; I0=ti.cast(i,ti.i32)%n; J0=ti.cast(j,ti.i32)%n; I1=(I0+1)%n; J1=(J0+1)%n; d=(s.of[J0,I0]*(1-a)+s.of[J0,I1]*a)*(1-b)+(s.of[J1,I0]*(1-a)+s.of[J1,I1]*a)*b
        q=v2(x*.001+d[0],y*.001+d[1]); pk=px*.001; c1=fbm2l(q/88.,121,pk/88.*2.5,9,.60); c2=ridge2(q/61.+.4*v2(c1,noise2(q/40.,125)),123,4,.55); c3=fbm2l(v2(x,y)*.00022+.35*v2(noise2(v2(x,y)*.000374,42),noise2(v2(x,y)*.000374+5.,43))+v2(0.,(64+tm*18.)*.0003),44,px*.00022,10,.66)*.95; ch=ss(-.30,.62,c1+.20*d[2]*.5); mk=ch*ss(.42,.95,c2)
        g=ti.exp(.50*c3*ss(1.1e5,2.6e4,wid)+.12*c1+.10*noise2(q/9.,127)*ss(5e5,1.2e5,wid)); base=v3(.0205,.0815,.157)*.445*g; col=base*(1-.30*ch)+v3(.0035,.052,.047)*ch*(.55+.6*sat(.5+c1))+v3(.020,.105,.098)*mk*.75
        return v4(col[0],col[1],col[2],.35*c3*ss(1.1e5,2.6e4,wid))
    # ---------- 着色 ----------
    @ti.kernel
    def shade(s,fw:ti.f32,th:ti.f32,near:ti.f32,agw:ti.f32,tm:ti.f32,K1:ti.i32,seaw:ti.f32,out:ti.f32,mg:ti.f32,wt:ti.f32,nm:v3t,lk:v3t):
        E=E_; N=N_; C0=C0_; Su=S_; Mo=M_; Mp=B_; hv=(Mo+C0).normalized(); hs=(Su+C0).normalized(); sl=v2(Su.dot(E),Su.dot(N)); ml=v2(Mo.dot(E),Mo.dot(N)); sn=sl.normalized(); mn=ml.normalized(); mt=Mo.dot(C0)/ml.norm()
        px=fw/s.W; ps=px/K1; g=mix(ti.max(px*.5,PREF*.5),ti.max(px*.8,PREF*.02),near)
        for y,x in s.img:
            acc=v3(0.,0.,0.); ck=v4(0.,0.,0.,-90.)
            for sy in range(K1):
                for sx in range(K1):
                    X=(x+(sx+.5)/K1)*px-fw/2; Y=s.H*px/2-(y+(sy+.5)/K1)*px; r2=X*X+Y*Y; rr=ti.sqrt(r2); on=r2<1.; zc=ti.sqrt(ti.max(1-r2,0.)); P=X*E+Y*N+zc*C0; rgb=v3(0.,0.,0.); clo=0.; lp=0.; dy=0.
                    muS=P.dot(Su); muM=P.dot(Mo)
                    if on:
                        G=v3(ti.cos(th)*P[0]+ti.sin(th)*P[1],-ti.sin(th)*P[0]+ti.cos(th)*P[1],P[2]); la,lo=s.geo(G); U=lo/6.2831853+.5; V=.5-la/3.1415927; pu=ps/6.2831853; S=s.bm.at(U,V,pu); au=s.aux.at(U,V,pu); sea=sat(au[0]); ld=la*57.29578
                        icy=1. if (ti.min(ti.min(S[0],S[1]),S[2])>.30 and ld>64) else 0.; wat=ti.max(sea,icy)*ss(61.,63.,ld)
                        if wat>0.: q_=ld-(71.5+2.6*s.fbmT(G[0],G[1],2.2,5,.6,2,0.)); ice=ss(0.,1.,q_/1.6+.5)*(1-.75*sat(s.ridT(G[0],G[1],9.,4,.6,5)-.62)*2.2*ss(0.,1.,(78-q_-71)/4)); S=S*(1-wat)+wat*(ice*v3(.62,.68,.74)+(1-ice)*v3(.004,.012,.030)); sea=sat(sea*(1-wat)+wat*(1-ice))
                        # 小笠原诸岛：真实地形给出的轮廓与起伏
                        dx=(G-C0).dot(E)*RE; dy=(G-C0).dot(N)*RE; Ld=v4(0.,0.,0.,0.); Gd=v3(0.,0.,0.); Sd=v4(0.,0.,0.,0.); f_=0.
                        if ps*RE<2600. and dx*dx+dy*dy<1.1e11: Ld,Gd,Sd=s.isle(dx,dy,ps*RE,wt,tm+s.ti0); f_=1-ss(900.,2550.,ps*RE); Ld*=f_; Gd*=f_; Sd*=f_; S=S*(1-Ld[3])+Ld[3]*v3(.004,.004,.004); sea*=1-Ld[3]
                        clo=sat(s.cs(s.clo,X,Y,px)); gx=(s.cs(s.cg,X+g,Y,px)-s.cs(s.cg,X-g,Y,px))/(2*g)*.9*PREF; gy=(s.cs(s.cg,X,Y+g,px)-s.cs(s.cg,X,Y-g,px))/(2*g)*.9*PREF
                        dr=ti.max(ps,PREF); ae=s.aux.at((lo+dr/ti.max(ti.cos(la),.1))/6.2831853+.5,V,pu)[1]-s.aux.at((lo-dr/ti.max(ti.cos(la),.1))/6.2831853+.5,V,pu)[1]; an=s.aux.at(U,V-dr/3.1415927,pu)[1]-s.aux.at(U,V+dr/3.1415927,pu)[1]; rl=v2(ae,an)*(PREF/(2*dr)); gg=v2(gx,gy)
                        csS=ti.max(ti.min(-gg.dot(sn)*2.6,1.),-1.); csM=ti.max(ti.min(-gg.dot(mn)*2.6,1.),-1.); cc=s.cs(s.cg,X,Y,px)
                        nl=near*(1-ss(PREF*.35,PREF*1.1,px))
                        if nl>0.: sg_=gg*(.00052/PREF/.9)*ss(.05,.35,cc); sg_*=1/(1+sg_.norm()*.8); lam=(ti.sin(.4712389)-ti.cos(.4712389)*sg_.dot(mn))/ti.sqrt(1+sg_.dot(sg_))/ti.sin(.4712389); csM=mix(csM,ti.max(ti.min((lam-1)*.95,1.35),-1.02),nl)
                        lsS=ti.max(ti.min(-rl.dot(sn)*4,1.),-1.); lsM=ti.max(ti.min(-rl.dot(mn)*4,1.),-1.)
                        c1=ti.max(muS,0.); red=ti.exp(-v3(.045,.115,.27)*(1/(c1+.055))*.62); land=S*v3(1.15,1.10,1.0)*1.9+v3(.004,.005,.006); oce=v3(.012,.050,.105)+S*v3(.55,.55,.22)/(1+5*S.sum()); sx_=v4(0.,0.,0.,0.)
                        if seaw>0. and dx*dx+dy*dy<1.4e13: sx_=s.sea_extra(dx,dy,ps*RE,tm,fw*RE); oce=oce*(1+sx_[3]*seaw)
                        alb=land*(1-sea)+oce*sea; ca=v3(.92,.94,.98); off=PREF*3; cshS=sat(s.far(X+sl[0]*off,Y+sl[1]*off,px,out)); op=sat(clo*1.05)
                        # 近景：云的高度投下月影（云顶约 13 公里，月亮高 27 度）
                        shM=0.
                        if near>0.:
                            h0=s.top(cc)
                            for k in range(1,13): q=k*.00007*(1+.10*k); shM=ti.max(shM,sat((s.top(s.far(X+mn[0]*q,Y+mn[1]*q,px,out))-h0-q*mt)/.00008)*(1-.05*k))
                            shM*=near
                        hi=.055*ss(-.056,.0,muS)*(1-ss(.0,.12,muS)); a=alb*(1+.9*lsS*(1-sea))*c1*(1-.55*cshS); b=ca*(ti.pow(c1,.75)*(.82+.80*csS)+hi*(1+.9*csS)); day=(a*(1-op)+b*op)*red*v3(1.25,1.16,1.05)*(1.35*(1-.22*(1-mg)))
                        gy_=alb.dot(v3(.30,.55,.15)); alb+=(v3(gy_)-alb)*(.85*(1-mg)*(1-sea));      # 夜里的陆地没有颜色；海留着一点蓝
                        cm=ti.max(muM,0.); a=alb*(1+.9*lsM*(1-sea))*cm*(1-.55*cshS)*(1-.75*shM*(1-op)); b=ca*ti.pow(cm,.75)*(.82+.80*csM)*(1-.62*shM)*(1+1.7*seaw); night=(a*(1-op)+b*op)*v3(.60,.80,1.10)*(.155*mg)
                        amb=(alb*.9*(1-clo)+ca*clo*.5)*v3(.10,.17,.30)*(.08*(1+1.5*(1-mg)))      # 星光与气辉照亮的底：没有方向，整个夜半球都有
                        sp=sat(P.dot(hv)); sw=1.
                        if seaw>0.: sw=1+sx_[3]*1.2*seaw
                        night+=ti.exp((sp-1)/.22)*.010*sea*ti.pow(1-clo,1.5)*v3(.55,.76,1.)*(sw*mg);   # 月光照在有风浪的海面上只留一层极淡的泛光，不成亮斑 
                        if muS>0.: day+=ti.exp((sat(P.dot(hs))-1)/.03)*sea*(1-clo)*v3(1.,.8,.55)*.5
                        rgb=day+night+amb
                        cv=1-op*(.55+.45*near)
                        if seaw>0.: rgb+=v3(sx_[0],sx_[1],sx_[2])*(seaw*sea*cv*(1-.45*shM))
                        rgb*=mix(v3(1.,1.,1.),nm,sea*(1-op))
                        gn=mix(.20,.52,seaw); rgb*=1-.38*Sd[2]*(1-Ld[3])*seaw; rgb+=(v3(Ld[0],Ld[1],Ld[2])+v3(.40,.52,.60)*(Sd[0]*KL*.62*(1-Ld[3]))+v3(.010,.088,.104)*(Sd[1]*.34*(1-Ld[3])*seaw))*lk*(gn*cv)+Gd*lk*(.55*cv)
                        L=s.lamp(P,th,ps); Td=ti.exp(-(clo/.20)**1.35); hz=s.cs(s.hz,X,Y,px)*1.; hc=s.cs2(X,Y,px,clo); warm=sat(L*3.); sa=ti.asin(ti.max(ti.min(muS,1.),-1.))*57.29578; nt=ss(0.,1.,(-9-sa)/9)
                        ct=6*(1-ti.exp(-L*Td*9.7/6))*(v3(1.,.62,.30)*(1-warm)+v3(1.,.80,.56)*warm)+1.6*(1-ti.exp(-hc*9/1.6))*v3(1.,.56,.26); rgb+=ct*nt*(.30*(1+.35*(1-mg)))
                        if ti.static(s.CHECK): lp=ct.sum()*nt; dy=day.sum(); ck[0]+=lp; ck[3]=ti.max(ck[3],sa if lp>0. else -90.)
                        # 闪电：光从云里透出来，朝向闪光处的云面更亮
                        for i in range(s.ncell):
                            f=s.flash[i]
                            if f[0]>1e-4:
                                c=s.cell[i]; d=G-v3(c[0],c[1],c[2]); R=c[3]
                                u=d.norm(); rgb+=(ti.exp(-(u/.011)**2)*1.1+ti.exp(-u/.018)*.30)*v3(.62,.74,1.)*(clo*.9+.1)*f[0]
                    # ---------- 大气 ----------
                    h_=(rr-1)*6371; slant=(sat(1/(zc+.045)/22) if on else 0.); hz_=ti.pow(slant,1.05) if on else ti.exp(-ti.max(ti.min(h_,900.),0.)/11.); Pn=P/ti.max(P.norm(),1e-6); mS=Pn.dot(Su); mM=Pn.dot(Mo); dayl=ss(0.,1.,(mS+.13)/.36); mo_=ss(0.,1.,(mM+.1)/.5)
                    blue=v3(.20,.46,1.05)*dayl*1.15; tw=ss(DUSK,-.055,mS); dusk=(ti.exp(-((mS+.030)/.050)**2)*v3(1.15,.46,.18)*.60+ti.exp(-((mS+.085)/.045)**2)*v3(.24,.24,.62)*.40)*tw      # 曙暮光：贴着晨昏线是橙，往夜里退成紫蓝，到 -8.4 度为零
                    rgb+=hz_*(blue+dusk*((.10+.16*(1-mg)+(.90-.16*(1-mg))*ss(0.,1.,(rr-.93)/.07)) if on else 1.))+hz_*v3(.055,.13,.28)*(.25+.12*(1-mg)+mo_*mg)*.8
                    if ti.static(s.CHECK): dy+=(blue+dusk).sum(); ck[2]+=dy if on else 0.; ck[1]+=dy if lp>0. else 0.
                    if on: rgb+=(.040+.16*slant)*(blue*.9+dusk*(.18+.62*(1-mg)))
                    nig=1-ss(0.,1.,(mS+.18)/.25); wav=.80+.35*s.T(ti.atan2(Y,X)*3.2,1.,1.4,3)
                    ag=ti.exp(-ti.abs(h_-92)/9.)*.85+((.16*ti.exp(-ti.min(92-h_,2000.)/260.) if rr>.93 else 0.) if h_<92 else 0.); rgb+=ag*nig*wav*v3(.34,.86,.42)*.15+ti.exp(-((h_-255)/70)**2)*.16*nig*v3(.80,.20,.16)*.16
                    ml_=ti.asin(ti.max(ti.min(Pn.dot(Mp),1.),-1.))*57.29578; lo2=ti.atan2(P[1],P[0])-2.4783675; lo2-=6.2831853*ti.floor(lo2/6.2831853+.5); la2=ti.asin(ti.max(ti.min(P[2]/ti.max(P.norm(),1e-6),1.),-1.))
                    if on and ml_>62 and ml_<78: rgb+=s.aurora(ml_,lo2,tm,ps)*(nig*nig)
                    acc+=rgb
            s.img[y,x]=acc/(K1*K1)
            if ti.static(s.CHECK): s.chk[y,x]=ck
    @ti.func
    def aurora(s,ml_,lo,tm,px):
        """极光卵：几道并行的光幕，下缘在约 100 公里高处收得较齐，往上（画面里朝极点一侧）渐渐散掉；幕上有竖直的射线和折皱，整段明暗不匀"""
        o=v3(0.,0.,0.); d=px*57.29578
        for k in ti.static(range(3)):
            q=lo+.37*k; b=66.3+1.35*k+.95*s.T(q*2.1,.3*k+tm*.004,1.,2)+.42*s.T(q*7.,.7*k+tm*.010,1.,4)+.17*s.T(q*21.,1.1*k+tm*.02,1.,6); x=ml_-b
            ray=.8*s.T(q*30.+.4*x,.5*k+tm*.05,1.,3)+.55*s.T(q*74.+.6*x,.9*k+tm*.08,1.,5)*sat(1.7-px*2.6*74.*3.); H=(1.25+.40*k)*(1+.30*ray)
            en=ss(-.75,1.1,s.T(q*1.25,2.3*k+tm*.006,1.,1)+.55*s.T(q*4.3,1.7*k,1.,7))*(1.-.27*k); w=ti.max(.30,d*1.2); up=ti.exp(-ti.max(x,0.)/ti.max(H,.3))*ss(-w,w,x); hh=sat(x/2.2)
            o+=en*(.68+.32*ti.max(ti.min(ray,1.6),-1.3))*up*(v3(.11,.88,.42)*(1-.55*hh)+v3(.34,.10,.36)*hh*.8)
        return o*.150+v3(.05,.60,.27)*ti.exp(-((ml_-68.2)/2.6)**2)*.016
    @ti.func
    def cs2(s,X,Y,px,clo): q=s.cs(s.aux1,X,Y,px); return (q[0])*sat(clo*1.5)*.42+q[1]*.045
    # ---------- 一格 ----------
    def clock(s,T): # 现场时钟：以定稿样张那一刻为零点（小时），以及地球自转角
        d=T-s.Tref; f=lambda x:np.where(x<0,0.,np.where(x<3,x*x*x/9-x*x*x*x/54,x-1.5)); return (5/60)*d+(1-5/60)*float(f(d)),rad(12.)*float(f(d))
    def frame(s,t,w):
        T=s.shot['t0']+t; mg=1-(1-MOON)*float(lens.sm(np.log(3.0e6),np.log(2.2e7),np.log(s.ctx.film.width(T)))); hr,th=s.clock(T); fw=w/RE; W,H=s.W,s.H; px=fw/W; tm=T-s.T3
        near=float(1-lens.sm(np.log(3.2e6),np.log(9e6),np.log(w)))*s.near(T); agw=float(lens.sm(np.log(1.3e6),np.log(3.2e6),np.log(w))*(1-lens.sm(np.log(5.8e6),np.log(1.25e7),np.log(w))))*.085
        fx=np.zeros((s.ncell,4),np.float32); d=T-s.fl[:,1]; a=np.where(d>=-1/60,np.exp(-np.maximum(d,0)/.055)+.25*np.exp(-np.maximum(d,0)/.22),0)*s.fl[:,2]
        for i in range(s.ncell):
            m=(s.fl[:,0]==i)&(a>1e-4)
            if m.any(): j=np.argmax(np.where(m,a,0)); fx[i]=[a[m].sum(),s.fl[j,3],s.fl[j,4],0]
        fx[:s.nf,0]=s.famp[:s.nf]*(.55+1.1*np.minimum(fx[:s.nf,0],1.2)); s.flash.from_numpy(fx)
        q=(th,hr/24,near,s.THIN*s.thin(w),tm); s.clouds(s.clo,px,0.,*q); wide=near*float(1-lens.sm(np.log(1.5e6),np.log(3e6),np.log(w))); wide>0 and s.clouds(s.cw,(fw+2*WIDE)/s.cw.shape[1],fw/2,*q); c=s.clo.to_numpy(); sg=PREF/px; s.cg.from_numpy(lens.blur(c,float(sg*(1-near)+max(sg*.03,.6)*near) if near>0 else sg)); s.lights(fw,th); q=s.aux1.to_numpy(); u=lens.blur(q[...,0],3.2*sg)*.55+lens.blur(q[...,0],8*sg)*.35; q[...,0]=u; q[...,1]=lens.blur(q[...,1],5*sg); s.aux1.from_numpy(q)
        s.shade(fw,th,near,agw,tm,s.SS,s.seaw(w),wide,mg,swell_clock(s.ctx.film,tm+s.ti0),*s.dusk(w)); out=s.img.to_numpy(); ml=np.array([moon@east,moon@north]); mt=float(moon@c0/np.linalg.norm(ml)); out=s.th.draw(out,w,T,ml/np.linalg.norm(ml),mt,(1+1.7*s.seaw(w))*mg,near*float(1-lens.sm(np.log(2.6e6),np.log(6.5e6),np.log(w)))); s.sky(out,fw); s.town(out,w,tm+s.ti0); b=np.minimum(out,4); k=min(1.,(w/2.37e7)**0); return (out+lens.blur(b,W*.008)*.07*k+lens.blur(b,W*.04)*.05*k).astype(np.float32)
    def town(s,out,w,t): # 父岛的灯，只在近景逐盏画出；再远就并进夜景卫星图的光里
        town(out,s.lm,w/s.W,s.K,t,float(1-lens.sm(np.log(2.5e5),np.log(9e5),np.log(w))))
    def dusk(s,w): return [1.,1.,1.],[1.,1.,1.]      # 海面压暗到几成、岛提亮几倍：只有海的纹理一段用，接住父岛的月夜
    def near(s,T): return 1.
    def thin(s,w): return 0.
    def seaw(s,w): return float((1-.62*lens.sm(np.log(4e4),np.log(3.2e5),np.log(w)))*(1-lens.sm(np.log(3e5),np.log(2.6e6),np.log(w))))
    def sky(s,out,fw): # 背景恒星：成对数分布的若干层，拉远时向中心收拢，新的一层从外面进来
        if np.hypot(fw,fw*s.H/s.W)/2<1+30/6371.: return      # 四角还没露出太空；角上一露出来就要有星，等到左右边缘也露出来才画，四角的星会一齐冒出来
        W,H=s.W,s.H; r=np.hypot(*lens.grid(W,H,fw)); m=(r>1+30/6371.); im=np.zeros_like(out)
        for k,(p,c) in enumerate(s.stars):
            S=2.**(k*.8-1); e=np.log2(S*2/fw); a=float(lens.sm(0.,.45,e)*(1-lens.sm(1.0,1.9,e)))
            if a<=0: continue
            q=p*S*2; x=q[:,0]/fw*W+W/2; y=H/2-q[:,1]/fw*W; g=(np.abs(x-W/2)<W/2+4)&(np.abs(y-H/2)<H/2+4); lens.stars(im,x[g],y[g],c[g]*a*.9*1.5*s.K**2,.62*max(s.K,.8))
        im+=lens.blur(im,1.3*s.K)*.35; out+=(im+lens.C(.0016,.0021,.0040))*m[...,None]
make=Earth
