"""太阳系区间（146 秒起）的公共部分：真实位置、主时钟、星空、太阳与黄道尘、小天体带、行星光点。
画面中心从头到尾都是地球（鲸眼所在的地方），镜头只拉远。屏幕位置 = 真实投影位置 / 画面宽，屏幕大小与画面宽成反比。没有轨道线，没有标签。"""
import numpy as np, cv2; from numba import njit,prange; from shortkit import lens; from shortkit.lens import C
AU=1.495978707e11; RE=6.371e6; sm=lambda a,b,x:float(lens.sm(a,b,np.float32(x)))
lsm=lambda a,b,w:sm(np.log(a),np.log(b),np.log(w))   # 按画面宽的对数过渡
RATE=[(140,.04),(149.5,.04),(150.6,.12),(151.8,.45),(152.9,.8),(154.9,1.),(160.2,1.4),(162.3,2.8),(164,5.5),(166,12.),(168,24.),(172,42.),(173.6,65.),(176,365.)]   # 银幕 1 秒 = 多少天。开头与地球段的自转同速；画面宽还不够大时不能太快，否则太阳会绕着地球打转
COL={'mercury':(1.,.9,.8),'venus':(1.,.93,.76),'earth':(.50,.76,1.28),'moon':(.9,.88,.84),'mars':(1.25,.62,.36),'jupiter':(1.05,.90,.72),'saturn':(1.08,.92,.66),'uranus':(.62,.98,1.08),'neptune':(.42,.66,1.35),'pluto':(1.,.88,.78)}
# 行星一律按真实大小：在这样的画面宽度下都不到一个像素，所以只画光点。亮度 = 反照率 × 半径² ÷ 到太阳距离² × 相位，逐日由星历算出
PHOT={'mercury':(.142,2440.),'venus':(.689,6052.),'earth':(.434,6371.),'moon':(.136,1737.),'mars':(.170,3390.),'jupiter':(.538,71492.),'saturn':(.95,60268.),'uranus':(.488,25559.),'neptune':(.442,24764.),'pluto':(.52,1188.)}   # 几何反照率、半径（公里）；土星连同光环
FAR={'earth':(2e9,.33),'moon':(2e9,.30),'mercury':(2.3e11,.30),'venus':(4.3e11,.22),'mars':(9.1e11,.40),'jupiter':(3.1e12,1.),'saturn':(5.7e12,1.),'uranus':(1.15e13,1.),'neptune':(1.8e13,1.),'pluto':(2.4e13,1.)}   # 收成光点、或从边上进画面以后，从这个画面宽（米）起越退越暗：按画面宽的 -0.3 次方，一直减下去，不停在一个亮度上。第二个数是起点的亮度：地球和月球接着圆面缩小时的总光量往下走，缩小途中不会反而亮起来
@njit(parallel=True,fastmath=True,cache=True)
def kepler(a,ec,inc,Om,om,M0,day,B,ox,oy,sc,W,H,X,Y):
    for i in prange(len(a)):
        M=M0[i]+6.2831853*day/(365.25*a[i]**1.5); E=M+ec[i]*np.sin(M)*(1+ec[i]*np.cos(M))
        for _ in range(3): E-=(E-ec[i]*np.sin(E)-M)/(1-ec[i]*np.cos(E))
        x=a[i]*(np.cos(E)-ec[i]); y=a[i]*np.sqrt(1-ec[i]*ec[i])*np.sin(E); co,so=np.cos(om[i]),np.sin(om[i]); u=x*co-y*so; v=x*so+y*co; ci,si=np.cos(inc[i]),np.sin(inc[i]); cO,sO=np.cos(Om[i]),np.sin(Om[i]); p=u*cO-v*ci*sO; q=u*sO+v*ci*cO; r=v*si
        X[i]=(p*B[0,0]+q*B[1,0]+r*B[2,0]+ox)*sc+W/2; Y[i]=H/2-(p*B[0,1]+q*B[1,1]+r*B[2,1]+oy)*sc
class Sky:
    """背景恒星。开头与地球段（earth.py 的 sky）逐颗相同：成对数分布的若干层，拉远时向中心收拢；
    随后恒星的收拢慢慢停下来（它们实在太远），只剩地球在缩小；太阳退成一颗星以后，它们用七秒慢慢重新跟上变焦，到近邻恒星入画时已与它们完全同速：满天的星是同一片、同一个速度往中心收，前后没有错动。曝光渐渐放开，更细更密的银河系星点和它们连成的淡淡星云浮出来"""
    N=3072; SPAN=3.2      # 星云底图覆盖的范围，以 160 秒时的星空宽度为 1
    def __init__(s,W,H,K,film,top=24): # top：只画前几层（离开太阳系以后，更稀的那几层由 starsea.py 接着铺）
        s.W,s.H,s.K,s.top=W,H,K,top; F=film; T=np.arange(140,210,.01); l=np.log([F.width(t) for t in T]); g_=.040+.960*(1-lens.sm(146.,150.6,T))+.960*lens.sm(171.,176.2,T); s.T,s.g=T,g_; d=np.r_[0,np.diff(l)*g_[1:]]; s.l=np.cumsum(d); s.l+=np.log(F.width(146.))-np.interp(146.,T,s.l); s.f0=s.width(157.)/RE; s.fr=s.width(171.)/RE; s.per=s.width(190.)/F.width(190.)/RE      # fr：重新跟上变焦的那一刻，星空有多宽
        r=np.random.default_rng(9); s.a=[]; g=np.random.default_rng(82); s.b=[]; s.cloud(g)
        for k in range(24): n=9000; u=r.random(n)[:,None]; s.a.append((r.uniform(-.5,.5,(n,2)).astype(np.float32),((C(1.15,.85,.60)*(1-u)+C(.70,.88,1.25)*u)*np.minimum(r.pareto(1.25,n)*.16+.05,14)[:,None]).astype(np.float32)))
        s.f=[(np.maximum(c.max(1),1e-3)/.45)[:,None] for _,c in s.a]
        for k in range(24): # 细星：跟着星云的疏密走
            n=90000; p=g.uniform(-.5,.5,(n,2)); q=p*2.**(k*.8)/s.f0/s.SPAN; m=g.random(n)<.12+.88*s.den(q[:,0],q[:,1]); p=p[m]; n=len(p); f=np.minimum(g.pareto(1.12,n)*.050+.012,26.); s.b.append((p.astype(np.float32),(lens.bbody(np.clip(g.lognormal(np.log(5600),.34,n),3000,15000))*f[:,None]).astype(np.float32)))
    def cloud(s,g):
        """未分辨的恒星连成的星云，夹着暗尘带：几层噪声互相扭曲，只作极淡的底光"""
        N=s.N
        def ns(b,o,p,ax=1.): # 分形噪声：b 为最大一级的格数
            z=np.zeros((N,N),np.float32)
            for i in range(o): m=int(b*2**i)+3; z+=cv2.resize(g.standard_normal((m,max(int(m*ax),3))).astype(np.float32),(N,N),interpolation=cv2.INTER_CUBIC)*p**i
            return z/z.std()
        yy,xx=np.mgrid[0:N,0:N].astype(np.float32); u,v=ns(4,5,.55)*N*.030,ns(4,5,.55)*N*.030; wp=lambda q:cv2.remap(q,xx+u,yy+v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        big=wp(ns(3,8,.62)); lane=1-np.abs(wp(ns(5,8,.60))); t=(yy-xx*.55-N*.30)/N; band=np.exp(-(t/.30)**2)      # 一片斜斜的、较密的区域，不是一条规整的带
        q=np.clip(.40+.30*big,0,2)*(.40+.85*band); fz=ns(40,6,.62); lane=lane+.10*fz; q=q*(1+.10*fz); dust=lens.sm(.10,1.05,lane)*np.clip(.35+.8*band,0,1); den=np.clip(q*(1-.80*dust),0,1.6); warm=lens.sm(.25,1.1,q)[...,None]; s.dn=np.clip(den,0,1); s.cl=(den[...,None]**1.75*(C(.62,.78,1.10)*(1-warm)+C(.92,.77,.63)*warm)*(1-.35*dust[...,None]*C(.3,.8,1.2))).astype(np.float32)
    def den(s,x,y): N=s.N; i=np.floor((x+.5)*N).astype(int); j=np.floor((.5-y)*N).astype(int); ok=(i>=0)&(i<N)&(j>=0)&(j<N); return np.where(ok,s.dn[np.clip(j,0,N-1),np.clip(i,0,N-1)],.35)
    def rate(s,T): return float(np.interp(T,s.T,s.g))      # 星空跟随变焦的比例：1 为完全跟随
    def width(s,T): return float(np.exp(np.interp(T,s.T,s.l)))
    def layers(s,im,S_,fw,gain,sg,wide=0.):
        """wide：把亮暗差距再拉开多少。开头为零，与地球段逐颗相同；曝光放开以后，暗的更暗，亮的几颗带上细细的星芒"""
        W,H=s.W,s.H; fr=min(fw,s.fr)
        for k,(p,c) in enumerate(S_[:s.top]):
            S=2.**(k*.8-1); e=np.log2(S*2/fr); a=sm(0.,.45,e)*(1-sm(1.0,1.9,e))
            if a<=0 and (fw<=fr or e<1): continue
            q=p*S*2; x=q[:,0]/fw*W+W/2; y=H/2-q[:,1]/fw*W; g=(np.abs(x-W/2)<W/2+4)&(np.abs(y-H/2)<H/2+4)
            if fw>fr: # 重新跟上变焦以后，每颗星都钉在原处：旧的随画面缩小慢慢变暗，新的只从画面边上进来；越稀疏的一层越亮，密的一层缩小以后暗得更快，所以满天的疏密和亮度始终一样，中间不会聚成一团，没有一颗在原地冒出或消失
                if not g.any(): continue
                z=np.abs(q[g]); m=lambda v:(v/2)**(2.6 if v<2 else 1.2); b=lens.sm(1.,1.35,np.maximum(z[:,0]/(fr*.5),z[:,1]/(fr*.5*H/W))); a=((a+(max(a,float(e>.45))-a)*b)*(1-lens.sm(.78,1.,z.max(1)/S)))[:,None]*m(S*2/fw)/m(min(S*2/fr,2.))
            x,y,c=x[g],y[g],c[g]*(a*gain); f=c.max(1)/gain if wide else 0
            if wide: c=c*s.f[k][g]**wide if S_ is s.a else c
            lens.stars(im,x,y,c,sg)
            if wide: # 亮星的光晕与星芒随亮度连续变化
                f=c.max(1)/(s.K*s.K); b=np.where(f>26.)[0]; h=lens.sm(26.,95.,f[b])
                if len(b): lens.stars(im,x[b],y[b],c[b]*(.42*h)[:,None],np.full(len(b),2.6*s.K)); lens.stars(im,x[b],y[b],c[b]*(.30*h)[:,None],np.full(len(b),9.*s.K)); lens.spikes(im,x[b],y[b],c[b]*(.045*h)[:,None]/max(s.K,s.K**2,.3),(3.+13.*h)*s.K*np.minimum(f[b]/50,3.)**.4,.62*max(s.K,.6))
    def rest(s,w): # 画面宽 w 米、星空早已完全跟上变焦以后：只剩这些星还在往中间收、越来越暗（星海 starsea.py 从它最稀的一层以外接着铺）
        K=s.K; im=np.zeros((s.H,s.W,3),np.float32); fw=w*s.per; s.layers(im,s.a,fw,1.35*K**2*1.35,.62*max(K,.8),.42); im+=lens.blur(im,1.3*K)*.35; s.layers(im,s.b,fw,K*K*2.3,.56*max(K,.62),.42); return im
    def draw(s,T,dim=1.):
        K=s.K; W,H=s.W,s.H; im=np.zeros((H,W,3),np.float32); fw=s.width(T)/RE; e=sm(146.,151.,T); cl=1-sm(.32,1.5,np.log(fw/s.f0)) if fw>s.f0 else 1.; s.layers(im,s.a,fw,1.35*K**2*(1+.35*e)*dim,.62*max(K,.8),.42*e); im+=lens.blur(im,1.3*K)*.35
        if e>0:
            s.layers(im,s.b,fw,K*K*2.3*e*dim,.56*max(K,.62),.42*e); z=fw/s.f0/s.SPAN*s.N/W; A=np.float32([[z,0,s.N/2-W/2*z+.5*z-.5],[0,z,s.N/2-H/2*z+.5*z-.5]]); im+=cv2.warpAffine(s.cl,A,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)*(.040*cl*(1+.65*sm(147.2,149.8,T)*(1-sm(153.3,157.1,T)))*e*dim)      # cl：星云底图只有几个画面宽那么大，收拢以前就淡成没有
        return im+C(.0016,.0021,.0040)*(1+.2*e)
class SolarMain:
    def __init__(s,ctx):
        s.W,s.H,s.K=ctx.W,ctx.H,ctx.K; s.tab=dict(np.load(ctx.cache/'solar_table.npz')); s.film=ctx.film
        T=np.arange(140,210,.01); r=np.interp(T,[x[0] for x in RATE],[x[1] for x in RATE]); s.T=T; d=np.cumsum(r)*.01; s.D=d-np.interp(146,T,d)+.33
        eN=s.tab['pole_ecl']; a=np.cross(eN,[1.,0,0]); a/=np.linalg.norm(a); s.B=np.stack([a,np.cross(eN,a),eN]); s.belts(); s.sky=Sky(s.W,s.H,s.K,ctx.film)
        from sunlight import Sunlight; s.lt=Sunlight(s.W,s.H,s.tab)
    def day(s,T): return float(np.interp(T,s.T,s.D))
    def helio(s,n,d): t=s.tab; return np.array([np.interp(d,t['day'],t[n][:,k]) for k in range(3)]) if n!='sun' else np.zeros(3)
    def centre(s,T): return s.helio('earth',s.day(T))     # 画面中心永远是地球
    def xy(s,n,T): d=s.day(T); return (s.helio(n,d) if n!='pluto' else s.pluto(d))[:2]-s.centre(T)[:2]
    def at(s,n,T,w): h=s.xy(n,T); px=w/s.W; return h[0]/px+s.W/2,s.H/2-h[1]/px
    def pluto(s,d): a=6.2831853*d/90560.; p=np.array([29.6,6.1,-20.])*AU; k=s.tab['pole_ecl']; return p*np.cos(a)+np.cross(k,p)*np.sin(a)+k*(k@p)*(1-np.cos(a))
    def belts(s):
        r=np.random.default_rng(5); q=[]
        def add(n,a,e,i,f,col,M=None,Om=None,om=None,lump=0.):
            k=r.random(n)[:,None]; Om=r.uniform(0,6.283,n) if Om is None else Om; om=r.uniform(0,6.283,n) if om is None else om; M=r.uniform(0,6.283,n) if M is None else M
            if lump: # 带并不均匀：碰撞碎片聚成大小不一的团和疏处，被较差自转拖成斜的
                L=Om+om+M; g=0.
                for m in range(1,10): g=g+r.normal(0,1)*m**-.55*np.cos(m*L+r.uniform(0,6.283)+r.normal(0,.9)*m*(a/np.median(a)-1)*9)
                f=f*np.clip(1+lump*g,.04,3.6)
            q.append((a,np.clip(np.abs(e),0,.8),np.radians(np.abs(i)),Om,om,M,(np.array(col[0])*(1-k)+np.array(col[1])*k)*f[:,None]))
        def forced(n,e,e0,w0): # 受行星摄动的偏心率：整条带的中心略偏离太阳
            p=r.uniform(0,6.283,n); x=e*np.cos(p)+e0*np.cos(w0); y=e*np.sin(p)+e0*np.sin(w0); Om=r.uniform(0,6.283,n); return np.hypot(x,y),Om,np.arctan2(y,x)-Om
        P=lambda n,s_=1.:np.minimum(r.pareto(1.35,n)*.75+.10,26)*s_; n=230000; a=r.choice(np.concatenate([r.normal(2.36,.10,34000),r.normal(2.64,.12,40000),r.uniform(2.5,2.85,30000),r.normal(3.08,.11,42000),r.uniform(2.05,3.45,52000)]),n)
        for g,wd in ((2.50,.022),(2.825,.016),(2.958,.012),(3.279,.03),(2.065,.05)): a=np.where(np.abs(a-g)<wd*1.6,a+np.sign(a-g)*wd*1.6*r.random(n),a)
        lj=s.lon('jupiter'); e,Om,om=forced(n,r.rayleigh(.125,n),.060,.257); add(n,np.clip(a,1.95,3.6),e,r.rayleigh(7.5,n),P(n),((1.05,.86,.62),(.95,.92,.88)),None,Om,om,lump=.72); s.n1=n
        n=15000; l=r.uniform(0,6.283,n); w_=3*lj-2*l+.55*np.sin(r.uniform(0,6.283,n)); Om=r.uniform(0,6.283,n); add(n,r.normal(3.97,.03,n),r.normal(.19,.05,n),r.rayleigh(7.,n),P(n),((.9,.72,.55),(1,.85,.7)),l-w_,Om,w_-Om)   # 希尔达群：与木星 3 比 2 共振，挤在三个角上
        m=26000
        for sgn,k in ((1,m),(-1,int(m*.65))): d=np.radians(sgn*(60+r.gamma(2.2,5.,k)*r.choice([-.45,1.],k))); L=lj+d; Om=r.uniform(0,6.283,k); om=r.uniform(0,6.283,k); add(k,r.normal(5.203,.04,k),r.rayleigh(.05,k),r.rayleigh(8.,k),P(k),((.92,.70,.52),(.95,.82,.7)),L-Om-om,Om,om)
        s.n2=sum(len(x[0]) for x in q); n=95000; hot=r.random(n)<.78; e,Om,om=forced(n,np.where(hot,r.rayleigh(.15,n),r.rayleigh(.055,n)),.03,2.1); add(n,np.where(hot,37.+17.*r.beta(1.5,2.3,n),r.normal(44.,2.0,n)),e,np.where(hot,r.rayleigh(15,n),r.rayleigh(3.5,n)),P(n),((1.,.84,.72),(.72,.86,1.12)),None,Om,om,lump=.62)
        lN=s.lon('neptune')
        for n,a0,p,q_,cen,e0 in ((26000,39.45,3,2,(np.pi,),.22),(16000,47.75,2,1,(1.2,-1.2,np.pi),.24),(9000,43.7,7,4,(np.pi,),.14)): # 与海王星共振：近日点避开海王星，粒子在带里聚成疏密不同的几团
            l=r.uniform(0,6.283,n); w_=(p*l-q_*lN-(r.choice(cen,n)+1.1*np.sin(r.uniform(0,6.283,n))))/(p-q_); Om=r.uniform(0,6.283,n); add(n,r.normal(a0,.12,n),r.normal(e0,.06,n),r.rayleigh(9.,n),P(n),((.95,.86,.8),(.75,.88,1.1)),l-w_,Om,w_-Om)
        n=60000; a=44+r.pareto(1.5,n)*24; a=np.minimum(a,300); pe=r.normal(36.5,2.6,n); add(n,a,np.clip(1-pe/a,0,.9),r.rayleigh(14,n),P(n),((.85,.85,.9),(.7,.85,1.1)),lump=.60)
        s.b=[np.concatenate([x[k] for x in q]).astype(np.float64 if k<6 else np.float32) for k in range(7)]; s.bx=np.zeros(len(s.b[0])); s.by=np.zeros(len(s.b[0]))
    def lon(s,n): h=s.helio(n,0.); return np.arctan2(h@s.B[1],h@s.B[0])
    def sun(s,o,c,w,T,on=1.):
        """太阳与黄道尘（sunlight.py）。圆面按真实大小；日冕贴着圆面，跟它一起缩小；镜头里的柔光在太阳还没入画时就从那一侧漫进来"""
        d=s.day(T); h=s.helio('earth',d); q=s.lt.draw(o,c,w,on,d,float(np.arctan2(h@s.B[1],h@s.B[0])),lsm)
        if q: X,Y,A,far=q; lens.spikes(o,[X],[Y],[C(1.,.93,.82)*(.7+6.5*lsm(4.5e11,1.3e12,w)*(1-.45*far))*A],s.W*(.016+.012*lsm(4.5e11,1.3e12,w))*(1-.45*far),.75*max(s.K,.6))      # 与别的亮星同一支镜头的细芒；太阳还是圆面时很弱，收成一点以后才看得出
    def bands(s,o,d,c,w): # 小行星带、特洛伊群、柯伊伯带：几十万粒，各走各的轨道
        W,H,K=s.W,s.H,s.K; px=w/W; g1=lsm(2.2e11,4.5e11,w); g2=lsm(2.6e12,6.5e12,w)
        if g1<=0: return
        a,e,i,Om,om,M0,col=s.b; n2=s.n2; n=len(a) if g2>0 else n2; kepler(a[:n],e[:n],i[:n],Om[:n],om[:n],M0[:n],d,s.B*AU,-c[0],-c[1],1/px,W,H,s.bx,s.by); b=np.zeros_like(o); q=(1.1e12/max(w,7e11))**1.62*K*K*.034*g1*(1-.55*lsm(1.4e12,4.5e12,w))*(1-.72*sm(4e12,3e13,w)); lens.stars(b,s.bx[:n2],s.by[:n2],col[:n2]*q,.60*max(K,.7)); o+=b*.16+lens.blur(b,2.4*K)*.20+lens.blur(b,9*K)*.52      # 大半收成一层弥散的光，只留零星几粒看得见，免得像撒了一地的沙
        if g2>0: # 越缩越暗：面亮度不升高，免得变成像画出来的一圈线
            q=(3e13/w)**(.9 if w<3e13 else 2.35)*K*K*.030*g2*(1-.30*sm(2.5e13,9e13,w))*(1-.88*sm(4.5e13,1.4e14,w))*(1-sm(3e14,2e15,w)); b=np.zeros_like(o); lens.stars(b,s.bx[n2:n],s.by[n2:n],col[n2:n]*q,.60*max(K,.7)); o+=b*.40+lens.blur(b,2.4*K)*.30+lens.blur(b,9*K)*.30
    def flux(s,n,T): # 从镜头方向看的相对亮度，以满相的木星为 1；胶片把悬殊的亮度压近，先后次序不变
        p,R=PHOT[n]; h=s.helio('earth' if n=='moon' else n,s.day(T)) if n!='pluto' else s.pluto(s.day(T)); d=np.linalg.norm(h); a=np.arccos(np.clip(-h[2]/d,-1,1)); f=(np.sin(a)+(np.pi-a)*np.cos(a))/np.pi
        return (p*(R/71492.)**2/(d/AU)**2*max(f,.02)*27.1/.538)**.32
    def points(s,o,T,w): # 行星的光点
        W,H,K=s.W,s.H,s.K; px=w/W; ex=1+5.*sm(147.3,150.6,T)*(1-sm(154.3,158.5,T))      # 太阳入画以前没有更亮的东西，曝光放开一些
        for n in PHOT:
            X,Y=s.at(n,T,w); f=2.6*s.flux(n,T)*ex*K*K*17; k=1.
            if X<-60*K or X>W+60*K or Y<-60*K or Y>H+60*K: continue
            if n=='earth': R=RE/w*1920; f*=1-lsm(2.2,16.,R); k=1-lsm(1.3,3.4,R); f*=2.95/(1.95+k)      # 地球从圆面收成一粒蓝点：先有柔光，圆面看不清了才有亮核；总光量不随亮核增减
            if n=='moon': R=1.7374e6/w*1920; f*=1-lsm(.6,7.,R); k=1-lsm(1.1,3.2,R); f*=2.05/(1.05+k)
            f*=FAR[n][1]*(1+(w/FAR[n][0])**2)**-.15
            if f>0:
                q=np.array(COL[n],np.float32)*f; lens.stars(o,[X],[Y],[q*k],.8*max(K,.55)); lens.stars(o,[X],[Y],[q*.60],3.0*K); lens.stars(o,[X],[Y],[q*.45],8.*K)
                if n=='earth': lens.stars(o,[X],[Y],[q*.9],19.*K); lens.spikes(o,[X],[Y],[q*k*.022/max(K*K,.05)],7*K,.8*max(K,.6))
    def draw(s,T,w,sun=1.,pts=True):
        o=np.zeros((s.H,s.W,3),np.float32); c=s.centre(T)
        if w>5e9: s.sun(o,c,w,T,sun)
        s.bands(o,s.day(T),c,w)
        if pts: s.points(o,T,w)
        return o
