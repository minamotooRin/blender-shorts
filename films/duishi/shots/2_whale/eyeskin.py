"""鲸头左侧、眼睛四周的皮肤：起伏、肤色、水膜，只有这一套。单位厘米，原点在瞳孔中心，x 朝吻端，y 朝喉腹（画面上方）。
鲸眼（s14_eye.py、eye.py）用它建网格，鲸皮和母子（whales.py）用它展开成的贴图，所以从 1 厘米退到 3 米，看到的一直是同一块皮肤。
解剖上参照座头鲸的水下实拍：上睑厚而松，褶子从眼后垂下来，绕过眼睛上方，到眼前散掉；下睑薄，下面一只软袋；眼眶上缘的肌肉缓缓隆起，眼后、眼前各有浅沟；
皮肤本身紧致，近看有顺着眼睑走向的细纹、极细的平行皮嵴、刮痕、藤壶留下的圆疤，和正在脱落的薄皮。"""
import numpy as np; from types import SimpleNamespace
from scipy.interpolate import PchipInterpolator; from scipy.ndimage import distance_transform_edt, gaussian_filter
from shortkit.noise import Tex, fbm
C=lambda *a:np.array(a,np.float32); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); G=lambda x,w:np.exp(-(x/w)**2)
# ---------- 眼球表面：角膜的弧度到虹膜边缘平缓收住，外面接着更平的巩膜 ----------
RI=2.42; q=np.linspace(0,9,9001); slope=np.where(q<1.78,.415*q,.739-.52*sm((q-1.78)/.85)); slope=gaussian_filter(slope,90,mode='nearest'); prof=2.-np.concatenate([[0],np.cumsum((slope[1:]+slope[:-1])/2*(q[1]-q[0]))]); ze=lambda r_:np.interp(r_,q,prof).astype(np.float32)
def ramp(t,st): f=PchipInterpolator([p for p,_ in st],[c for _,c in st]); g=np.linspace(0,1,1025); return np.stack([np.interp(t,g,f(g)[:,i]) for i in range(3)],-1).astype(np.float32)
RAMP=[(0,(.0165,.0245,.036)),(.2,(.0235,.034,.049)),(.4,(.0325,.046,.065)),(.6,(.0465,.0635,.086)),(.8,(.072,.093,.118)),(1,(.112,.136,.162))]
_T={}
def tex():
    if not _T: _T['a']=Tex(1024,8,8); _T['b']=Tex(1024,4,8)
    return _T['a'],_T['b']
# 褶与沟：都是一条 y(x) 曲线。pts 走向；w 半宽；dep 沟深；hi、lo 两侧皮肤的鼓起（曲线上方、下方）；e 两端渐隐的比例
UPPER=[dict(pts=[(-5.1,-2.35),(-4.35,-1.10),(-3.55,.30),(-2.55,1.62),(-1.2,2.52),(.35,2.82),(1.8,2.42),(2.95,1.50),(3.85,.62),(4.8,.10)],w=.125,dep=.200,hi=.120,lo=.030,e=(.30,.42)),   # 主褶：从眼后低处垂下来，绕到眼前散开
       dict(pts=[(-5.9,-.4),(-4.7,1.15),(-3.2,2.62),(-1.4,3.62),(.5,3.86),(2.2,3.36),(3.7,2.35)],w=.21,dep=.105,hi=.085,lo=.030,e=(.35,.45)),
       dict(pts=[(-3.05,.10),(-2.3,1.12),(-1.1,1.93),(.3,2.14),(1.5,1.80),(2.4,1.18)],w=.060,dep=.040,hi=.018,lo=.012,e=(.35,.45))]
LOWER=[dict(pts=[(-3.3,-1.05),(-2.3,-1.78),(-.7,-2.26),(1.0,-2.20),(2.4,-1.58),(3.5,-.80)],w=.115,dep=.085,hi=.045,lo=.022,e=(.32,.40)),
       dict(pts=[(-2.6,-2.62),(-.9,-3.10),(1.1,-3.05),(2.9,-2.25),(4.1,-1.35)],w=.22,dep=.075,hi=.070,lo=.020,e=(.42,.45))]
FAR=[dict(pts=[(-15.,-5.6),(-11.,-4.3),(-7.6,-2.7),(-5.2,-1.45),(-3.3,-.42),(-2.8,-.20)],w=.44,dep=.115,hi=.070,lo=.045,e=(.55,.10)),     # 眼后的长沟
     dict(pts=[(-12.5,-1.3),(-9.,-.35),(-6.2,.45),(-4.2,.70)],w=.34,dep=.070,hi=.050,lo=.030,e=(.45,.45)),
     dict(pts=[(2.8,-.32),(4.3,-.22),(6.6,.75),(9.5,2.6),(13.5,5.2)],w=.36,dep=.105,hi=.060,lo=.070,e=(.12,.60)),                       # 眼前通向嘴角的沟
     dict(pts=[(-19.,8.4),(-12.,8.1),(-4.,8.9),(4.,10.1),(12.,11.6),(20.,12.6)],w=.95,dep=.20,hi=.16,lo=.12,e=(.3,.3)),
     dict(pts=[(-16.,-9.),(-8.,-7.6),(0.,-7.4),(8.,-6.2),(17.,-3.6)],w=.9,dep=.15,hi=.11,lo=.10,e=(.4,.4))]
def exact(d,X,Y,a,b,XR): # 像素格子算出的距离有台阶，近处（4 厘米内）改用到睑缘曲线的真实距离，高光才不会断成一格一格
    from scipy.spatial import cKDTree; P=[]; near=np.abs(d)<.35
    for f in (a,b): # 逐列、逐行找过零点
        for ax in (0,1):
            n=np.diff(np.signbit(f),axis=ax)&(near[:-1]if ax==0 else near[:,:-1]); i,j=np.nonzero(n); f0=f[i,j]; f1=f[i+1,j] if ax==0 else f[i,j+1]; t=f0/(f0-f1); g=lambda A:A[i,j]*(1-t)+(A[i+1,j] if ax==0 else A[i,j+1])*t; P.append(np.stack([g(X),g(Y),g(a),g(b),g(XR)],-1))
    P=np.concatenate(P); P=P[(P[:,2]<1e-3)&(P[:,3]>-1e-3)&(np.abs(P[:,4])<2.862)][:,:2]; o=np.argsort(np.arctan2(P[:,1]*1.6,P[:,0])); P=P[o]; q=np.arctan2(P[:,1]*1.6,P[:,0]); k=np.linspace(-np.pi,np.pi,9001); P=np.stack([np.interp(k,q,P[:,i],period=2*np.pi) for i in (0,1)],-1); m=np.abs(d)<4.; e=cKDTree(P).query(np.stack([X[m],Y[m]],-1),workers=-1)[0]*np.sign(d[m]); w=sm((4.-np.abs(d[m]))/.8); d=d.copy(); d[m]=d[m]*(1-w)+e*w; return d.astype(np.float32)
def groove(X,Y,x,c,wob=0.):
    a=np.array(c['pts'],float); f=PchipInterpolator(a[:,0],a[:,1]); t=(x-a[0,0])/(a[-1,0]-a[0,0]); on=sm(t/c['e'][0])*sm((1-t)/c['e'][1]); q=np.clip(x,a[0,0],a[-1,0]); yc=f(q); k=1/np.sqrt(1+f.derivative()(q)**2); w=c['w']*(.6+.4*on); v=(Y+wob-yc[None])*k[None]; s=np.sqrt(v*v+(.55*w)**2)-.55*w
    return ((-c['dep']*np.exp(-s/(1.05*w))+c['hi']*np.exp(-((v-2.7*w)/(2.3*w))**2)+c['lo']*np.exp(-((v+2.5*w)/(2.1*w))**2))*on).astype(np.float32),(np.exp(-s/(1.3*w))*on).astype(np.float32)
def base(X,Y,T): # 头侧的大形：缓缓的弧面，眼睛下方向海水里沉下去
    b=1.30+.20*Y+.012*X-.0060*np.clip(Y-5,0,40)**2*.35; x2=X*X/(1+X*X/60.); u=-(Y+.05*np.clip(X,-9,9)+.010*x2); return (b-.55*.6*np.logaddexp(0,(u-2.75)/.6)+.32*1.6*np.logaddexp(0,(u-7.)/1.6)).astype(np.float32)
def stamps(X,Y,x,y,px,items,T): # 逐个盖上去的痕迹，只算各自那一小块。items: (中心x, 中心y, 半径, 画法)
    for cx,cy,r,f in items:
        i0,i1=np.searchsorted(y,[cy-r,cy+r]); j0,j1=np.searchsorted(x,[cx-r,cx+r])
        if i1-i0>1 and j1-j0>1: f((slice(i0,i1),slice(j0,j1)),X[i0:i1,j0:j1]-cx,Y[i0:i1,j0:j1]-cy)
def patch(fw,fh,nx,young=False,eye=True):
    """fw×fh 厘米、横向 nx 个点的一块皮肤。young：新生的皮肤，没有疤和脱皮。eye=False：只要皮肤的细节，不要眼睛"""
    T,T4=tex(); px=fw/(nx-1); ny=int(round(fh/px))+1; fh=(ny-1)*px; x=np.linspace(-fw/2,fw/2,nx); y=np.linspace(-fh/2,fh/2,ny); X,Y=[a.astype(np.float32) for a in np.meshgrid(x,y)]; r=np.hypot(X,Y); O=SimpleNamespace(T=T,T4=T4,x=x,y=y,X=X,Y=Y,px=px,wx=fw,wy=fh,nx=nx,ny=ny); vis=lambda size:float(sm((size/px-.7)/1.3))   # 比一格还细的东西不画
    # 睑裂：松弛的杏仁形，上睑盖住虹膜上缘，外眼角略低
    XR=X+.035*T(X,Y,.20,1); YR=Y+.030*T(X,Y,.20,2)+.060*(np.clip(X,-6,6)/2.8)+.045*(np.clip(X,-5,5)/2.8)**2; u=np.clip(XR/2.86,-1,1); up=1.52*np.clip(1-np.abs(u)**2.35,0,1)**.80*(1+.035*u); lo=-1.46*np.clip(1-np.abs(u)**2.2,0,1)**.86*(1+.05*u)
    ins=(YR<up)&(YR>lo); d=((distance_transform_edt(~ins)-distance_transform_edt(ins))*px).astype(np.float32); d=exact(d,X,Y,YR-up,YR-lo,XR); d=gaussian_filter(d,.045/px); dp=np.clip(d,0,60); th=np.arctan2(YR*1.6,XR).astype(np.float32); upper=1/(1+np.exp(-np.clip(YR/.35,-30,30))); far=sm((d-.25)/.7); wide=sm((d-1.6)/2.5)
    wp=.10*T(X,Y,.13,5)+.035*T(X,Y,.34,6)*np.clip(dp,0,1); dw=d+wp*np.clip(dp,0,1.5); span=lambda a,b_,c_:np.exp(-np.abs((X-a)/b_)**c_)
    # ---- 大形与肌肉 ----
    body=base(X,Y,T)+.022*T(X,Y,.09,3)+.006*T(X,Y,.22,4); rot=lambda cx,cy,a:((X-cx)*np.cos(a)+(Y-cy)*np.sin(a),(Y-cy)*np.cos(a)-(X-cx)*np.sin(a))
    mus=np.zeros_like(X)
    for cx,cy,a,sx,sy,h in ((-.9,5.0,.10,4.8,1.25,.40),(4.6,4.3,-.45,2.8,1.1,.20),(-6.3,-.2,.42,2.6,1.3,.26),(-1.4,-4.9,-.05,4.4,1.2,.20),(6.6,-2.4,.35,3.2,1.6,.16),(-11.,4.5,.2,5.,2.6,.35),(11.,7.,.35,5.5,2.4,.30),(9.,-7.,.2,6.,2.2,.25),(-10.,-8.5,.1,6.,2.4,.30)): U,V=rot(cx,cy,a); mus+=h*np.exp(-(U/sx)**2-(V/sy)**2*(1+.35*np.tanh(V/sy)))   # 眼眶上缘、眼后、眼下的肌肉
    far2=sm((r-20)/35); XW,YW=X+far2*(3.2*T(X,Y,.011,4)+.35*T(X,Y,.05,6)),Y+far2*(3.2*T(X,Y,.011,1)+.35*T(X,Y,.05,7)); slow=T(X,Y,.075,2)*(1-far2)+far2*(.50*T(XW*.75,YW*1.25,.061,2)+.30*T(XW*.7,YW*1.3,.113,4)+.13*T(XW*.7,YW*1.3,.23,7)+.70*T(XW*.8,YW*1.2,.029,3))*np.clip(.72+.45*T(X,Y,.011,5),.25,1.2)   # 离眼睛远了，起伏换成几种波长混在一起、顺着身体拉长，再轻轻扭弯，不留规则的圈纹
    mus+=wide*(.115*slow+.024*T(XW*.8,YW*1.2,.19,6)+.007*T(X*.8,Y*1.2,.42,1)); dome=body+.80*np.exp(-((X+.25)/3.9)**2-((Y-.12)/2.45)**2); Z=dome+mus*sm((dp-.2)/1.6); O.sh=np.zeros_like(X)
    wob=.055*T(X,Y,.22,5)+.018*T(X,Y,.7,3)
    for c in (*UPPER,*LOWER,*FAR):
        if young and c not in UPPER[:1]: c={**c,**{n_:c[n_]*.6 for n_ in ('dep','hi','lo')}}      # 幼鲸的褶子浅得多
        h,k_=groove(X,Y,x,c,wob*(1. if c['w']<.3 else 2.5)); Z+=h*sm((d-.12)/.35); O.sh=np.maximum(O.sh,k_*min(1.,c['dep']/.12))
    # ---- 眼睑：上厚下薄，绕到眼角时变窄、收进皮肤里 ----
    au=np.abs(u); ta=1-.62*sm((au-.55)/.45); lw_=.92*ta*(1+.12*T4(th/(2*np.pi)*4,X*0,1.,2)); ll=.56*ta*(1+.14*T4(th/(2*np.pi)*4,X*0,1.,5)); w_=ll+(lw_-ll)*upper; hh=(.27+.17*upper)*(1-.42*sm((au-.6)/.4))
    mr=.13; lip=.150*(1-np.exp(-(dp/mr)**1.25))+hh*(1-np.exp(-(dp/(w_*.55))**1.15)); lid=ze(r)+lip-.05*dp; k=np.exp(-(dp/(w_*1.28))**2.2); Z=lid*k+Z*(1-k)
    if not eye: Z=Z-dome
    # ---- 细节：由粗到细 ----
    Z=gaussian_filter(Z,.018/px) if .018/px>.3 else Z; Z+=(.0050*T(X,Y,.42,2)+.0016*T(X,Y,1.1,6))*far; tl=th/(2*np.pi)*4; near=np.exp(-(dp/2.6)**2); L=lambda n,w0:sm((w0-np.abs(n))/w0)
    wv=lambda ph,p_:(.5+.5*np.sin(2*np.pi*ph))**p_                                                                 # 细皱纹：顺着走向场的平行浅沟，每一道各自起止，不会绕成圈
    conc=np.maximum(wv(dw*2.7+.55*T(X,Y,.34,3)+.18*T(X,Y,.9,1),5)*np.clip(.9*T4(tl*2+.3*wp,dw*2.2,1.,3)+.05,0,1),.50*wv(dw*6.1+.7*T(X,Y,.42,2)+.15*T(X,Y,1.3,6),4)*np.clip(.9*T4(tl*3+.3*wp,dw*4.,1.,1)-.05,0,1))
    radi=wv(tl*24+.8*T(X,Y,.55,6)+.15*T(X,Y,1.6,2),2.5)*np.clip(.10+.8*T4(tl*13,dw*.7,1.,6),0,1)*np.exp(-((dp-.40)/.42)**2)*(1-.55*upper)                                                     # 睑缘外短短的放射纹
    cor=0.; fan=0.
    for sg,yo,x0 in ((1,-.05,2.55),(-1,-.25,2.45)): a_=np.arctan2(YR-yo,np.maximum(XR*sg-x0+.35,.02)); l_=np.hypot(YR-yo,XR*sg-x0+.35); fan=fan+wv(a_*3.1+.35*T(X,Y,.6,2)+.10*T(X,Y,1.7,4),5)*np.clip(.35+.8*T(a_*6.,l_*.7,1.,5),0,1)*sm((XR*sg-x0+.15)/.5)*sm((l_-.45)/.5)*np.exp(-(l_/1.9)**2)     # 眼角散开的几道
    fl=Y*.95+X*.16+1.0*T(X,Y,.10,2)+.22*T(X,Y,.35,4); net=(.75*vis(.30)*wv(fl*1.1,9)*np.clip(1.0*T(X*.36,Y*1.3,.55,5)-.55,0,.8)+.45*vis(.11)*wv(fl*2.9+.2*T(X,Y,.6,6),6)*np.clip(1.0*T(X*.34,Y*1.5,.95,7)-.50,0,.8))*np.clip(.35+.9*T(X,Y,.085,1),0,1.2)*far*sm((dp-.6)/1.5)*(px<.1)      # 远处皮肤上稀疏的真皮皱纹
    ph=(fl+.10*T(X,Y,.6,3))*2*np.pi/.085; rdg=np.sin(ph)*np.clip(.25+.6*T(X,Y,.30,2),0,1)*far*vis(.046)                                                                 # 皮嵴：不到一毫米一道的平行细棱
    lines=np.clip(np.maximum.reduce([conc*near,.7*radi,.8*fan]),0,1.2)*sm((d-.09)/.25); mark,spot,ring,hair,peel,flake=[np.zeros_like(X) for _ in range(6)]
    if not young:
        g=np.random.default_rng(4); S=max(fw,fh)/2; it=[]
        def line(o,cx,cy,a,l,w0,k0,b,ph_): # 一道刮痕：微微弯，时断时续
            def f(s_,x_,y_):
                U=x_*np.cos(a)+y_*np.sin(a); V=y_*np.cos(a)-x_*np.sin(a)+b*U*U/max(l,.5)+.02*np.sin(U*1.7+a); w1=max(w0,.55*px); o[s_]=np.maximum(o[s_],k0*w0/w1*np.exp(-.5*(V/w1)**2)*np.clip((l/2-np.abs(U))/(.35*l),0,1)*np.clip(.62+.42*np.sin(U*2.3+ph_)+.30*np.sin(U*5.1+ph_*1.7),0,1))
            return (cx,cy,l/2+.1,f)
        def dot(cx,cy,r0,k0): return (cx,cy,2*r0,lambda s_,x_,y_:spot.__setitem__(s_,np.maximum(spot[s_],k0*sm((1.25-np.hypot(x_,y_*1.12)/r0*(1+.16*np.sin(3*np.arctan2(y_,x_)+cx*9)+.12*np.sin(5*np.arctan2(y_,x_)+cy*9)+.10*np.sin(x_/r0*4+cx)*np.sin(y_/r0*3.6+cy)))/.7))))
        def scar(cx,cy,r0,k0,op): # 藤壶掉了以后的圆疤：一圈浅色的棱，缺一段，里面的皮肤更暗更平
            def f(s_,x_,y_):
                a=np.arctan2(y_,x_); e=np.hypot(x_,y_*1.08)/r0*(1+.075*T(x_+cx,y_+cy,.55/r0,2)+.018*T(x_+cx,y_+cy,2.2/r0,5)); br=np.clip(.55+.75*np.cos(a-op)+.5*T(x_+cx,y_+cy,1.4/r0,3),0,1); ring[s_]+=k0*(np.exp(-((e-1)/(.09+.09*np.clip(T(x_+cx,y_+cy,1.1/r0,6)+.3,0,1.5)))**2)*br*np.clip(.75+.35*T(x_+cx,y_+cy,1.6/r0,1),.2,1.1)+.35*np.exp(-((e-.70)/.09)**2)*np.clip(T(x_+cx,y_+cy,2./r0,4),0,1)+.22*sm((1-e)/.5)*np.clip(T(x_+cx,y_+cy,2.6/r0,3),0,1))-.20*k0*sm((1-e)/.3)
            return (cx,cy,1.6*r0,f)
        n=lambda dens:int(dens*4*60*60)   # 每平方厘米的个数，撒在 ±60 厘米里
        for _ in range(n(.085)): q_=g.uniform(-60,60,2); l=.6*(1+g.pareto(1.7)); it.append(line(mark,*q_,g.normal(.40,.38),min(l,16.),min(.005*(1+g.pareto(2.4)),.030)*(1+.03*l),g.uniform(.15,.75),g.normal(0,.10),g.uniform(0,99)))
        for _ in range(n(.030)): # 成组的平行擦痕
            c_=g.uniform(-60,60,2); a_=g.normal(.45,.7); m=g.integers(3,9)
            for _ in range(m): it.append(line(hair,*(c_+g.normal(0,.45,2)),a_+g.normal(0,.09),g.uniform(.4,2.6),g.uniform(.0035,.007),g.uniform(.15,.7),g.normal(0,.08),g.uniform(0,99)))
        Q_=g.uniform(-60,60,(n(1.1),2)); K_=np.clip(.55+.9*T(Q_[None,:,0],Q_[None,:,1],.10,6)[0],0,1.5); R_=np.minimum(.012*(1+g.pareto(2.1,len(Q_))),.12); u_=g.random(len(Q_))*1.1; a_=g.uniform(.10,.62,len(Q_)); it+=[dot(*q_,r0,k0) for q_,r0,k0,o_ in zip(Q_,R_,a_,K_>u_) if o_]
        for q_,r0,k0,op in (((-7.7,4.9),.85,.42,2.2),((9.3,-3.9),1.15,.55,.4),((6.9,7.2),.55,.35,1.),((-11.6,-1.9),.70,.40,3.),((-13.2,8.2),1.45,.55,.2),((14.2,2.6),.85,.5,4.)): it.append(scar(*q_,r0,k0,op))
        for _ in range(170): a_=g.uniform(0,6.283); R_=g.uniform(13,62); it.append(scar(R_*np.cos(a_),R_*np.sin(a_),min(.38*(1+g.pareto(1.8)),2.6),.08+.75*g.random()**2.2,g.uniform(0,6.28)))
        it=[i for i in it if abs(i[0])<fw/2+i[2] and abs(i[1])<fh/2+i[2] and i[2]>1.2*px]; stamps(X,Y,x,y,px,it,T)
        n1=T(X*.8,Y*1.2,.15,6)+.34*T(X*.8,Y*1.2,.42,2)+.10*T(X,Y,1.2,4)+.030*T(X,Y,3.4,1); gate=sm((T(X,Y,.06,4)-.25)/.8)*sm((d-1.8)/1.8); e_=n1-.62; peel=sm(e_/.30)*gate; flake=np.exp(-((e_-.03)/.045)**2)*gate*np.clip(1.1*T(X,Y,.55,5)-.05,0,1)    # 脱皮：老皮薄薄一层掀起毛边，露出下面更深更光的新皮
    for a in (mark,spot,hair,ring): a*=sm((d-.35)/.5)
    micro=(.00075*vis(.07)*T(X*.8,Y*1.25,6.5,1)+.00055*vis(.035)*T(X*.85,Y*1.2,13.,5)+.0010*vis(.17)*T(X*.75,Y*1.3,2.9,6)+(.0011*vis(.17)*T(X*.75,Y*1.3,3.3,2)+.0024*vis(.35)*T(X*.7,Y*1.35,1.45,3))*sm((d-1.2)/2.))*sm((d-.10)/.3)*np.clip(.8+.35*T(X,Y,.4,4),.2,1.4)*(.55 if young else 1.)      # 毫米级的皮纹：让高光碎开，不像漆面
    pore=np.clip(-T(X,Y,8.,4)-1.9,0,1)*far*vis(.06); Zs0=Z.copy(); Z=Z+micro-.0050*conc*near*sm((d-.09)/.25)-.0030*radi*sm((d-.05)/.2)-.0062*fan*sm((d-.1)/.3)-.0042*net+.00022*rdg-.0018*mark-.0008*hair+.0014*spot+.016*np.clip(ring,-.3,1.)-.0026*peel+.0022*flake-.0006*pore
    edge=np.clip(-d/.10,0,1); O.Z=(Z-edge*.55*eye).astype(np.float32); Zsk=gaussian_filter(np.where(d<.10,np.maximum(Zs0,ze(r)+.2),Zs0) if eye else Zs0,.10/px)
    # ---- 肤色与水膜 ----
    mid=T(X,Y,2.2,3)*.6+T(X,Y,4.5,4)*.4; alb=np.clip(.40+.105*T(X,Y,.07,0)+.036*T(X*.8,Y*1.2,.21,1)+.014*T(X*.8,Y*1.2,.75,5)+.010*mid-.07*peel+.09*flake,0,1); col=ramp(alb,RAMP); blend=lambda col,k_,c:col*(1-k_[...,None])+c*k_[...,None]
    col=blend(col,.50*mark,C(.21,.24,.27)); col=blend(col,.62*spot,C(.25,.28,.30)); col=blend(col,.24*hair,C(.19,.22,.25)); col=blend(col,.55*np.clip(ring,0,1),C(.24,.27,.29)); col*=(1-.45*np.clip(-ring*2.2,0,.6)-.20*lines-.14*net-.025*rdg-.14*pore-.30*O.sh*sm((d-.1)/.3))[...,None]
    O.base1=col.copy(); mg=.86*np.exp(-(dp/.10)**1.5)+.42*np.exp(-(dp/.60)**2); col=blend(col,mg,C(.013,.013,.016))
    film=sm(.55+.55*T(X*1.5,Y*.55,.26,7)+.30*T(X*1.4,Y*.6,.85,2)); cant=1-np.minimum(1,1.25*np.exp(-((np.abs(X)-3.35)/.75)**2-((Y+.28)/.45)**2)); O.cr=np.clip(.27-.155*film+.045*T(X,Y,1.6,2)+.14*flake+.05*peel*0-.10*np.exp(-(dp/.35)**2),.055,.45).astype(np.float32)
    O.ct0=(cant*(.62+.38*film)*sm((d+.02)/.12)).astype(np.float32); O.sp=(.35*sm((d-.05)/.3)*cant).astype(np.float32); O.col=col.astype(np.float32); O.det=((Z-dome) if eye else Z).astype(np.float32)
    for k_ in 'd dp dw upper th XR YR u up lo body dome Zsk lines mark spot ring pore film far mg cant'.split(): setattr(O,k_,np.asarray(locals()[k_],np.float32))
    O.span=span; O.uw,O.lw=[a.astype(np.float32) for a in (sm((YR+.75)/1.9),sm((-YR+.35)/1.5))]; return O

def sew(xc,yc,xs,ys):
    """把细网格（列 xc、行 yc）嵌进粗网格（xs、ys）中间挖出的洞里，缝成一张网：返回粗网格保留的四边形和沿洞口缝合的三角形。顶点编号：先细后粗"""
    nc,ns=len(xc),len(xs); n0=len(xc)*len(yc); j=np.flatnonzero((xs>=xc[0]-1e-6)&(xs<=xc[-1]+1e-6)); i=np.flatnonzero((ys>=yc[0]-1e-6)&(ys<=yc[-1]+1e-6)); j0,j1,i0,i1=j[0]-1,j[-1]+1,i[0]-1,i[-1]+1; ii,jj=np.meshgrid(np.arange(len(ys)-1),np.arange(ns-1),indexing='ij'); k=~((ii>=i0)&(ii<i1)&(jj>=j0)&(jj<j1)); a=(ii*ns+jj)[k]+n0; Q=np.stack([a,a+1,a+1+ns,a+ns],-1)
    g=lambda i_,j_,n,o:o+np.asarray(i_)*n+np.asarray(j_); m=len(yc)-1; L=lambda v,a,b:np.clip((v-a)/(b-a),0,1); u=[]
    A=[(g(0,np.arange(nc),nc,0),xc),(g(np.arange(m+1),nc-1,nc,0),yc),(g(m,np.arange(nc)[::-1],nc,0),-xc[::-1]),(g(np.arange(m+1)[::-1],0,nc,0),-yc[::-1])]; J,I=np.arange(j0,j1+1),np.arange(i0,i1+1)
    B=[(g(i0,J,ns,n0),xs[J]),(g(I,j1,ns,n0),ys[I]),(g(i1,J[::-1],ns,n0),-xs[J][::-1]),(g(I[::-1],j0,ns,n0),-ys[I][::-1])]
    for (ia,ta),(ib,tb) in zip(A,B): # 逐边像拉链一样把两排点连起来，内侧逆时针
        a=b=0
        while a<len(ia)-1 or b<len(ib)-1:
            if b==len(ib)-1 or (a<len(ia)-1 and ta[a]+ta[a+1]<=max(tb[b]+tb[b+1],2*ta[0]) and not (b==0 and tb[1]<ta[0])): u.append((ia[a],ib[b],ia[a+1])); a+=1
            else: u.append((ia[a],ib[b],ib[b+1])); b+=1
    return Q.astype(np.int32),np.array(u,np.int32)
