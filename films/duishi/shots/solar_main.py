"""太阳系区间的主曝光：真实比例、真实位置，按时间表的主时钟运行。太阳、归位后的行星、小行星带、特洛伊群、柯伊伯带、黄道尘、彗星与日冕物质抛射。没有轨道线。"""
import numpy as np, cv2; from numba import njit,prange; from shortkit import lens; from shortkit.lens import C
AU=1.495978707e11; sm=lambda a,b,x:float(lens.sm(a,b,np.float32(x)))
RATE=[(170,.04),(177,.10),(178.5,.5),(182,.8),(187,1.),(192,1.),(200,1.6),(203,2.),(210,3.5),(213,5.),(230,7.),(234,10.),(241,10.),(244.5,40.),(248,300.),(250,365.),(270,365.)]   # 银幕 1 秒 = 多少天
COL={'mercury':(1.,.9,.8),'venus':(1.,.93,.76),'earth':(.62,.80,1.2),'moon':(.9,.88,.84),'mars':(1.25,.66,.40),'jupiter':(1.05,.90,.72),'saturn':(1.08,.92,.66),'uranus':(.62,.98,1.08),'neptune':(.42,.66,1.35),'pluto':(1.,.88,.78)}
FLX={'mercury':.5,'venus':1.,'earth':.9,'moon':.35,'mars':.7,'jupiter':1.7,'saturn':1.4,'uranus':1.0,'neptune':1.0,'pluto':.5}
HOME={'moon':181.3,'venus':190.9,'mercury':191.3,'mars':206.4,'jupiter':219.4,'saturn':229.1,'uranus':239.8,'neptune':240.3,'pluto':247.3}   # 归位完成的全片时刻，此前不在主曝光里出现
@njit(parallel=True,fastmath=True,cache=True)
def kepler(a,ec,inc,Om,om,M0,day,B,ox,oy,sc,W,H,X,Y):
    for i in prange(len(a)):
        M=M0[i]+6.2831853*day/(365.25*a[i]**1.5); E=M+ec[i]*np.sin(M)*(1+ec[i]*np.cos(M))
        for _ in range(3): E-=(E-ec[i]*np.sin(E)-M)/(1-ec[i]*np.cos(E))
        x=a[i]*(np.cos(E)-ec[i]); y=a[i]*np.sqrt(1-ec[i]*ec[i])*np.sin(E); co,so=np.cos(om[i]),np.sin(om[i]); u=x*co-y*so; v=x*so+y*co; ci,si=np.cos(inc[i]),np.sin(inc[i]); cO,sO=np.cos(Om[i]),np.sin(Om[i]); p=u*cO-v*ci*sO; q=u*sO+v*ci*cO; r=v*si
        X[i]=(p*B[0,0]+q*B[1,0]+r*B[2,0]+ox)*sc+W/2; Y[i]=H/2-(p*B[0,1]+q*B[1,1]+r*B[2,1]+oy)*sc
class SolarMain:
    def __init__(s,ctx):
        s.W,s.H,s.K=ctx.W,ctx.H,ctx.K; s.tab=dict(np.load(ctx.cache/'solar_table.npz')); e=np.load(ctx.cache/'earth_sprite.npz'); s.es=np.dstack([e['rgb'],e['cov']]).astype(np.float32); s.eR=float(e['R'])
        T=np.arange(170,271,.01); r=np.interp(T,[x[0] for x in RATE],[x[1] for x in RATE]); s.T=T; d=np.cumsum(r)*.01; s.D=d-np.interp(177,T,d)+.33
        eN=s.tab['pole_ecl']; a=np.cross(eN,[1.,0,0]); a/=np.linalg.norm(a); s.B=np.stack([a,np.cross(eN,a),eN]); s.belts(); s.sky()
    def day(s,T): return float(np.interp(T,s.T,s.D))
    def helio(s,n,d): t=s.tab; return np.array([np.interp(d,t['day'],t[n][:,k]) for k in range(3)]) if n!='sun' else np.zeros(3)
    def centre(s,T): k=sm(190,212,T); return s.helio('earth',s.day(T))*(1-k)   # 画面中心：先跟着地球，太阳入画后慢慢交给太阳
    def xy(s,n,T): d=s.day(T); return (s.helio(n,d) if n!='pluto' else s.pluto(d))[:2]-s.centre(T)[:2]
    def pluto(s,d): a=6.2831853*d/90560.; p=np.array([29.6,6.1,-20.])*AU; k=s.tab['pole_ecl']; return p*np.cos(a)+np.cross(k,p)*np.sin(a)+k*(k@p)*(1-np.cos(a))
    def sky(s): # 最远处的星点：随拉远极慢地收拢
        r=np.random.default_rng(81); n=11000; s.sx=r.uniform(-1.5,1.5,n); s.sy=r.uniform(-1.0,1.0,n); f=np.minimum(r.pareto(1.25,n)*.36+.15,20.); t=r.random(n)[:,None]; s.sc=(C(1.12,.86,.64)*(1-t)+C(.72,.88,1.22)*t)*f[:,None]
    def belts(s):
        r=np.random.default_rng(5); q=[]
        def add(n,a,e,i,f,col,M=None,Om=None,om=None):
            k=r.random(n)[:,None]; q.append((a,np.clip(np.abs(e),0,.8),np.radians(np.abs(i)),r.uniform(0,6.283,n) if Om is None else Om,r.uniform(0,6.283,n) if om is None else om,r.uniform(0,6.283,n) if M is None else M,(np.array(col[0])*(1-k)+np.array(col[1])*k)*f[:,None]))
        P=lambda n,s_=1.:np.minimum(r.pareto(1.7,n)+.25,18)*s_; n=230000; a=r.choice(np.concatenate([r.normal(2.36,.09,40000),r.normal(2.64,.10,45000),r.uniform(2.55,2.82,30000),r.normal(3.06,.09,45000),r.uniform(2.1,3.3,30000)]),n)
        for g,wd in ((2.50,.022),(2.825,.016),(2.958,.012),(3.279,.03),(2.065,.05)): a=np.where(np.abs(a-g)<wd*1.6,a+np.sign(a-g)*wd*1.6*r.random(n),a)
        add(n,np.clip(a,2.0,3.45),r.rayleigh(.085,n),r.rayleigh(6.,n),P(n),((1.05,.86,.62),(.95,.92,.88))); s.n1=n
        n=6000; add(n,r.normal(3.96,.03,n),r.normal(.17,.05,n),r.rayleigh(6.,n),P(n),((.9,.72,.55),(1,.85,.7)))
        lj=s.lon('jupiter'); m=26000
        for sgn,k in ((1,m),(-1,int(m*.65))): d=np.radians(sgn*(60+r.gamma(2.2,5.,k)*r.choice([-.45,1.],k))); L=lj+d; Om=r.uniform(0,6.283,k); om=r.uniform(0,6.283,k); add(k,r.normal(5.203,.04,k),r.rayleigh(.05,k),r.rayleigh(8.,k),P(k),((.92,.70,.52),(.95,.82,.7)),L-Om-om,Om,om)
        s.n2=sum(len(x[0]) for x in q); n=95000; hot=r.random(n)<.62; add(n,np.where(hot,38.+13.*r.beta(1.6,2.0,n),r.normal(44.,1.7,n)),np.where(hot,r.rayleigh(.13,n),r.rayleigh(.055,n)),np.where(hot,r.rayleigh(13,n),r.rayleigh(3.0,n)),P(n),((1.,.84,.72),(.72,.86,1.12)))
        lN=s.lon('neptune')
        for n,a0,p,q_,cen,e0 in ((26000,39.45,3,2,(np.pi,),.22),(16000,47.75,2,1,(1.2,-1.2,np.pi),.24),(9000,43.7,7,4,(np.pi,),.14)): # 与海王星共振：近日点避开海王星，粒子在带里聚成疏密不同的几团
            l=r.uniform(0,6.283,n); w_=(p*l-q_*lN-(r.choice(cen,n)+1.1*np.sin(r.uniform(0,6.283,n))))/(p-q_); Om=r.uniform(0,6.283,n); add(n,r.normal(a0,.12,n),r.normal(e0,.06,n),r.rayleigh(9.,n),P(n),((.95,.86,.8),(.75,.88,1.1)),l-w_,Om,w_-Om)
        n=32000; a=50+r.pareto(1.4,n)*22; a=np.minimum(a,300); pe=r.normal(37,2.2,n); add(n,a,np.clip(1-pe/a,0,.9),r.rayleigh(12,n),P(n),((.85,.85,.9),(.7,.85,1.1)))
        s.b=[np.concatenate([x[k] for x in q]).astype(np.float64 if k<6 else np.float32) for k in range(7)]; s.bx=np.zeros(len(s.b[0])); s.by=np.zeros(len(s.b[0]))
    def lon(s,n): h=s.helio(n,0.); return np.arctan2(h@s.B[1],h@s.B[0])
    def backdrop(s,w,dim=1.): # 最远处的星点：几乎不随变焦移动，所以不参与主曝光的变焦模糊
        W,H,K=s.W,s.H,s.K; o=np.zeros((H,W,3),np.float32); k=(w/1e8)**-.045; lens.stars(o,s.sx*k*W+W/2,s.sy*k*W+H/2,s.sc*(K*K*dim),.66*max(K,.6)); y,x=np.mgrid[0:H,0:W].astype(np.float32); return o+C(.0030,.0036,.0056)*(1.25-.7*np.hypot((x-W/2)/W,(y-H/2)/W))[...,None]
    def draw(s,T,w,show=None,sun=1.):
        W,H,K=s.W,s.H,s.K; o=np.zeros((H,W,3),np.float32); d=s.day(T); c=s.centre(T); px=w/W; y,x=np.mgrid[0:H,0:W].astype(np.float32)
        # 太阳与黄道尘
        sx,sy=-c[0]/px+W/2,H/2+c[1]/px; dx,dy=(x+.5-sx),(y+.5-sy); r=np.hypot(dx,dy); vis=sm(196.2,198.2,T); on=sun; vd=max(vis,sm(187.5,191.5,T)*(1-sm(193,195,T)))   # 太阳还在画面外时，先从上方透进一点黄道光
        if vd>0:
            n=s.tab['pole_ecl']; X_=dx*px/AU; Y_=-dy*px/AU; z=-(X_*n[0]+Y_*n[1])/n[2]; R=np.sqrt(X_*X_+Y_*Y_+z*z)+.01; far=sm(3e11,2e13,w); dust=np.minimum(.030*(R+.18)**-1.25,.20)*np.exp(-(R/7.)**1.5); o+=(dust*vd*(1-.35*far))[...,None]*C(1.,.82,.60)
            Rs=6.957e8/px; A=on*vis; core=2.0*K+Rs; f=22./(1+far*1.2); o+=(A*f*np.exp(-.5*(r/(core*.72))**2))[...,None]*C(1.,.965,.90); g=A*(1.05/(1+(r/(5.*K+Rs))**2)**1.15+.16/(1+(r/(34*K+Rs*2))**2)**1.1*(1-.55*far)); o+=g[...,None]*C(1.,.86,.66)
            lens.spikes(o,[sx],[sy],[C(1.,.9,.75)*2.6*A],min(.020*W*(1-.3*far),.04*W),.9*max(K,.6))
        # 小天体带
        g1=sm(3.2e11,8e11,w); g2=sm(4e12,1.1e13,w); a,e,i,Om,om,M0,col=s.b; n1,n2=(s.n1,s.n2)
        if g1>0:
            n=len(a) if g2>0 else n2; kepler(a[:n],e[:n],i[:n],Om[:n],om[:n],M0[:n],d,s.B*AU,-c[0],-c[1],1/px,W,H,s.bx,s.by); q=(1.1e12/w)**1.55*K*K*.095*g1*(1-.5*sm(1e13,4e13,w)); lens.stars(o,s.bx[:n2],s.by[:n2],col[:n2]*q,.62*max(K,.7))
            if g2>0: # 越缩越暗：面亮度不升高，免得变成像画出来的一圈线
                q=(3e13/w)**(.9 if w<3e13 else 2.35)*K*K*.080*g2*(1-.30*sm(2.5e13,9e13,w))*(1-.88*sm(4.5e13,1.4e14,w))*(1-sm(3e14,2e15,w)); lens.stars(o,s.bx[n2:n],s.by[n2:n],col[n2:n]*q,.62*max(K,.7))
        # 地球与已归位的天体
        P={}; er=6.371e6/px
        for n in ('earth','moon','venus','mercury','mars','jupiter','saturn','uranus','neptune','pluto'):
            th=HOME.get(n,0.); 
            if T<th: continue
            h=s.xy(n,T); X=h[0]/px+W/2; Y=H/2-h[1]/px; f=FLX[n]*K*K*17; inner=n in('mercury','venus','earth','moon','mars'); f*=(1-sm(2.2e12,7e12,w)) if inner else 1-.35*sm(1.5e13,6e13,w); P[n]=(X,Y)
            if n=='moon' : f*=1-sm(3e9,3e10,w)
            if n=='earth' and er>.6: s.earth(o,X,Y,er); f*=1-sm(.5,1.6,1/max(er,.01)) if False else sm(.8,3.,1/er*1.6)
            if f>0: c_=np.array(COL[n],np.float32)*f*(1+1.8*np.exp(-((T-th)/.22)**2)); lens.stars(o,[X],[Y],[c_],.8*max(K,.55)); lens.stars(o,[X],[Y],[c_*.55],3.2*K)
        s.P=P; return o
    def earth(s,o,X,Y,er):
        H,W=o.shape[:2]; n=s.es.shape[0]; k=er/s.eR; im=s.es
        while k<.5: im=cv2.resize(im,(im.shape[1]//2,im.shape[0]//2),interpolation=cv2.INTER_AREA); k*=2
        m=im.shape[0]; A=np.float32([[1/k,0,m/2-X/k-.5+.5/k],[0,1/k,m/2-Y/k-.5+.5/k]]); q=cv2.warpAffine(im,A,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); o*=1-q[...,3:]; o+=q[...,:3]*1.62
