"""座头鲸的解剖模型。按体长比例放样身体截面，再逐项雕出嘴线、下颌、喉腹褶、头部结节、气孔、眼、背鳍、尾柄节突；
胸鳍是带前缘结节的翼型，尾鳍是带中央缺刻和锯齿后缘的升力面。最后沿一条可弯曲、可俯仰、可扭转的脊柱变形，得到游姿。
体坐标：x 从吻端(0)到尾鳍缺刻(1)，y 向左，z 向背，单位都是体长。"""
import numpy as np
from scipy.interpolate import PchipInterpolator as PC
from shortkit.noise import *
from shortkit.raster import quads
sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); G=lambda x,w:np.exp(-(x/w)**2)
S_=[0,.012,.03,.06,.10,.15,.20,.25,.30,.38,.46,.55,.63,.70,.78,.86,.93,1.0]
def SP(x,y,w=.010): # 平滑过的分段三次曲线，截面沿体长没有折角
    from scipy.ndimage import gaussian_filter1d; g=np.linspace(0,1,4001); v=PC(x,y)(g); a=gaussian_filter1d(v,w*4000,mode='nearest'); b=sm(g/.03); q=v*(1-b)+a*b; return lambda s:np.interp(s,g,q)
ZD=SP(S_,[-.006,.004,.010,.016,.023,.034,.047,.054,.061,.070,.073,.069,.060,.049,.036,.024,.015,.008])
ZV=SP(S_,[-.014,-.027,-.038,-.054,-.073,-.090,-.101,-.107,-.110,-.107,-.097,-.077,-.057,-.043,-.030,-.020,-.014,-.008])
WD=SP(S_,[.007,.024,.036,.050,.064,.078,.088,.095,.101,.104,.099,.083,.064,.048,.033,.021,.014,.011])
ZM=PC([0,.03,.08,.13,.17,.20,.225],[-.010,-.006,-.004,-.012,-.026,-.041,-.050])   # 嘴线
EYE=(.212,-.024)
def tub(): # 头部结节：吻部中线一列、两侧各一列、上唇缘与下颌缘
    r=np.random.default_rng(3); o=[]
    for s in np.linspace(.022,.165,8): o.append((s,0.,1.))
    for sg in (1,-1):
        for s in np.linspace(.030,.160,8): o.append((s+r.normal(0,.003),sg*(.62+r.normal(0,.05)),.95))
        for s in np.linspace(.016,.150,9): o.append((s+r.normal(0,.003),sg*1.18,.8))
        for s in np.linspace(.012,.105,8): o.append((s+r.normal(0,.003),sg*1.98+r.normal(0,.06),1.05))
    return o
def body(ns=1300,nt=900,T=None,seed=0,calf=False):
    T=T or Tex(1024,8,8); s=np.linspace(0,1,ns)**1.0; a=np.linspace(-np.pi,np.pi,nt); S,A=np.meshgrid(s,a,indexing='ij'); q=np.abs(A); sg=np.sign(A)+(A==0)
    zd,zv,w=ZD(S),ZV(S),WD(S); f=np.interp(S,[0,.1,.22,.4,.7,1],[.34,.36,.42,.52,.52,.5]); zc=zv+(zd-zv)*f; hd=sm((.24-S)/.10)
    if calf: w=w*(1+.05*G(S-.12,.12)); 
    e1=1-.22*hd; e2=1-.26*hd+.18*sm((S-.62)/.2); c,si=np.cos(A),np.sin(q); z=np.where(c>0,zc+(zd-zc)*np.abs(c)**e1,zc-(zc-zv)*np.abs(c)**(1-.08*hd)); y=w*si**e2
    zm=ZM(np.minimum(S,.225)); up=sm((z-zm)/.010); y=y*(1-.21*hd*up*sm(S/.02)*(1-.35*sm((S-.10)/.12)))           # 上颌比下颌窄，形成唇缘
    y=y*(1-.045*G(S-.235,.022)*sm((z-zm+.03)/.05)); y=y*(1+.040*G(S-.285,.030)*G(z+.030,.030))                         # 颈部收窄、肩胛隆起
    tp_=np.sqrt(np.clip((1.-S)/.05,0,1)); y=y*(.12+.88*tp_); z=zc+(z-zc)*(.12+.88*tp_); P=np.stack([S,sg*y,z],-1); du=np.gradient(P,axis=0); dv=np.gradient(P,axis=1); N=np.cross(du,dv); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-12; N*=np.sign((N[...,1]*P[...,1]+N[...,2]*(z-zc)).mean())
    D=np.zeros_like(S); mh=sm((.224-S)/.012)*sm(S/.006)
    D-=.0042*G(z-zm,.0020)*mh; D+=.0040*G(z-(zm-.011),.0075)*mh; D+=.0016*G(z-(zm+.007),.0045)*mh                       # 嘴线、下唇、上唇
    # 喉腹褶：从下颌一直到肚脐，褶宽沟窄，到前端自然汇拢
    a0=np.interp(S,[0,.06,.14,.22,.30,.42,.58],[1.75,1.88,2.02,2.02,1.96,2.05,2.35]); ap=(q-a0)/(np.pi-a0); wob=.10*T(S*5,A*.6,1.,2); ng=16; k=ap*ng+wob*1.6; gr=G(k-np.round(k),.13); pm=sm(ap/.05)*sm((S-.018)/.03)*sm((.575-.05*np.abs(ap-.6)+.02*T(A*2,S*3,1.,4)-S)/.05); pleat=gr*pm; D-=.0024*pleat*(.45+.55*sm((S-.03)/.12)); D+=.0004*(1-gr)*pm
    # 气孔与护水脊
    yy=P[...,1]; tp=c>0; D+=tp*(.0075*G(S-.186,.011)*G(yy,.013)+.0040*G(S-.200,.020)*G(np.abs(yy)-.0125,.0050)); D-=tp*.0060*G(S-.206,.0085)*G(np.abs(yy)-.0050-.10*(S-.206),.0016)
    D+=tp*.0030*G(yy,.0045)*sm((.18-S)/.03)*sm(S/.03)                                                               # 吻部中脊
    D+=tp*.0090*G(S-.600,.045)*G(yy,.017)                                                                          # 背鳍前的隆丘
    kn=np.clip(np.sin((S-.70)*2*np.pi/.026),0,1); D+=(tp*.0030*G(yy,.0065)+(~tp)*.0018*G(yy,.006))*kn*sm((S-.69)/.03)*sm((.94-S)/.04)  # 尾柄节突
    D+=.0042*G(S-EYE[0],.0085)*G(z-EYE[1],.0065)-.0030*G(S-EYE[0],.0052)*G(z-EYE[1]+.0002,.0013)+.0012*G(S-EYE[0],.013)*G(np.abs(z-EYE[1])-.0085,.0022) # 眼
    D+=.0006*T(S*5,A*.8,1.,1)*sm((S-.05)/.1)+.00022*T(S*16,A*2.4,1.,5)
    for i,(s0,a_,h) in enumerate(tub()):
        i0,i1=np.searchsorted(s,[s0-.016,s0+.016]); 
        if i1-i0<8: continue
        yc=np.interp(a_,A[0],P[(i0+i1)//2,:,1]); zc_=np.interp(a_,A[0],P[(i0+i1)//2,:,2]); d2=(S[i0:i1]-s0)**2+(P[i0:i1,:,1]-yc)**2+(P[i0:i1,:,2]-zc_)**2; D[i0:i1]+=.0036*h*np.exp(-d2/.0040**2)
    P=P+N*D[...,None]; return P,quads(ns,nt),np.stack([S,A/np.pi,pleat],-1)
def dorsal(calf=False):
    u=np.linspace(0,1,90); v=np.linspace(0,1,50); V,Uu=np.meshgrid(v,u,indexing='ij'); h=.030; ch=.082*(1-V)**.62*(1-.10*np.sin(np.pi*V)); x0=.598+.052*V**1.15+.012*V**3; x=x0+Uu*ch*.98; hook=-.010*np.sin(np.pi*Uu)*V*0; z=ZD(np.clip(x,0,1))-.006+(h+.006)*V+hook; th=.0085*(1-V)**.7*np.sqrt(np.clip(4*Uu*(1-Uu),0,1)); o=[]
    for sg in (1,-1): o.append((np.stack([x,sg*th,z],-1),quads(50,90),np.stack([x,0*x,0*x],-1)))
    return o
LT=[(.075,.55),(.165,1.0),(.265,.70),(.355,.95),(.450,.72),(.540,.66),(.625,.58),(.705,.50),(.780,.42),(.850,.34),(.915,.26)]   # 前缘结节：第一和第四个最大
CH=PC([0,.06,.16,.30,.50,.70,.85,.94,.985,1],[.205,.196,.190,.190,.170,.138,.100,.064,.030,.002])
def flipper(side,d0,d1,twist=(0,0),sweep=.20,span=.335,root=(.262,-.050),nt=520,nc=96):
    """d0,d1: 翼根与翼尖处的展向（体坐标，以左侧为准）；twist: 根尖处绕展向的扭转角"""
    t=np.linspace(0,1,nt); d0,d1=[np.array(d,float)/np.linalg.norm(d) for d in (d0,d1)]; k=sm(t)[:,None]*.5+t[:,None]*.5; D=d0*(1-k)+d1*k; D/=np.linalg.norm(D,axis=1,keepdims=True)
    y0=float(WD(root[0]))*.60; C=np.array([root[0],y0,root[1]])+np.cumsum(D,0)*span/nt
    c0=np.array([1.,0,0]); c=c0-(D@c0)[:,None]*D; c/=np.linalg.norm(c,axis=1,keepdims=True); n=np.cross(D,c); tw=np.radians(np.interp(t,[0,1],twist))[:,None]; c,n=c*np.cos(tw)+n*np.sin(tw),n*np.cos(tw)-c*np.sin(tw)   # c 指向后缘
    ch=CH(t)*span; bump=sum(a*np.exp(-((t-p)/(.027+.007*a))**2) for p,a in LT); le=-.42*ch-.029*span*bump*np.minimum(ch/(.12*span),1); te=.58*ch*(1+.030*np.sin(t*41+1)*sm((t-.2)/.2)+.018*np.sin(t*87)); off=sweep*span*(t**2.1)*.55-.018*span*np.sin(np.pi*t)
    ph=np.linspace(0,2*np.pi,nc); xc=(1-np.cos(ph))/2; foil=2.6*(.2969*np.sqrt(xc)-.126*xc-.3516*xc**2+.2843*xc**3-.1015*xc**4)*np.sign(np.sin(ph)+1e-9); thick=ch*np.interp(t,[0,.2,.6,1],[1.30,1.0,.82,.55])
    X=le[:,None]*(1-xc)+te[:,None]*xc+off[:,None]; Zf=foil[None]*thick[:,None]*.5*2*.5; Zf+=(.10*np.exp(-(xc/.07)**2))[None]*(bump*ch)[:,None]*np.sign(np.sin(ph)+1e-9)[None]*.35
    P=C[:,None]+X[...,None]*c[:,None]+Zf[...,None]*n[:,None]; P[...,1]*=side; TT,XC=np.meshgrid(t,xc,indexing='ij'); return P,quads(nt,nc),np.stack([TT,XC,np.sign(np.sin(ph)+1e-9)[None]*np.ones_like(TT)],-1)
def flukes(T,curl=(.02,.02),seed=1):
    o=[]
    for sg,cu in zip((1,-1),curl):
        t=np.linspace(0,1,420); le=.942+.020*t+.115*t**1.7-.006*np.sin(np.pi*t); te=1.000+.040*np.sin(np.pi*t**.60)+.077*t**2.0
        nz=(.0020*T(t*5+sg*2,t*0+seed,2.2,3)+.0011*T(t*5+sg*2,t*0+seed,6.,4))*sm(t/.06)*sm((1-t)/.05); te=np.maximum(te,le+.0006); te[0]=.995; nz=np.minimum(nz,.004)
        ph=np.linspace(0,2*np.pi,90); xc=(1-np.cos(ph))/2; X=le[:,None]*(1-xc)+te[:,None]*xc+nz[:,None]*xc**7; Y=(.004+.172*t)[:,None]*np.ones_like(X); th=np.interp(t,[0,.12,.5,1],[.0125,.0085,.0050,.0012])[:,None]*np.sqrt(np.clip(4*xc*(1-xc),0,1))[None]*np.interp(xc,[0,.3,1],[1.1,1.,.55])[None]; Z=th*np.sign(np.sin(ph)+1e-9)[None]+cu*(t[:,None]**2)*(.6+.4*xc[None])
        TT,XC=np.meshgrid(t,xc,indexing='ij'); o.append((np.stack([X,sg*Y,Z],-1),quads(420,90),np.stack([TT,XC,np.sign(np.sin(ph)+1e-9)[None]*np.ones_like(TT)],-1)))
    return o
class Spine:
    """脊柱：heading/pitch/roll 沿体长的角度(度)，(位置, 值) 成对给出"""
    def __init__(s,heading,pitch,roll,L):
        s.g=np.linspace(-.02,1.12,1500); f=lambda k:np.radians(PC(*zip(*k),extrapolate=True)(np.clip(s.g,k[0][0],k[-1][0]))); h,p,r=f(heading),f(pitch),f(roll); s.L=L
        F=np.stack([np.cos(h)*np.cos(p),np.sin(h)*np.cos(p),np.sin(p)],-1); lf=np.stack([-np.sin(h),np.cos(h),0*h],-1); up=np.cross(F,lf); s.F=F; s.l=lf*np.cos(r)[:,None]+up*np.sin(r)[:,None]; s.u=up*np.cos(r)[:,None]-lf*np.sin(r)[:,None]; s.C=-np.cumsum(F,0)*L*(s.g[1]-s.g[0]); s.C-=np.array([np.interp(0.,s.g,s.C[:,i]) for i in range(3)]); s.o=np.zeros(3)
    def __call__(s,P):
        x=P[...,0]; i=lambda A:np.stack([np.interp(x,s.g,A[:,k]) for k in range(3)],-1); return s.o+i(s.C)+(P[...,1:2]*i(s.l)+P[...,2:3]*i(s.u))*s.L
    def pin(s,p,to): s.o=s.o+np.asarray(to,float)-s(np.asarray(p,float)[None])[0]; return s
def build(spine,T,left,right,curl=(.02,.02),calf=False,ns=1300,nt=900):
    """返回 [(顶点, 面, 属性u v w 部位, 法线)]；部位 0 身体 1 背鳍 2 左胸鳍 3 右胸鳍 4 尾鳍"""
    parts=[(0,body(ns,nt,T,calf=calf))]+[(1,d) for d in dorsal()]+[(2,flipper(1,**left)),(3,flipper(-1,**right))]+[(4,f) for f in flukes(T,curl)]; o=[]
    for k,(P,F,V) in parts:
        Q=spine(P); du=np.gradient(Q,axis=0); dv=np.gradient(Q,axis=1); N=np.cross(du,dv); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-12
        ctr=Q.mean(1,keepdims=True); 
        if ((N*(Q-ctr)).sum(-1)).mean()<0: N=-N
        o.append((Q.reshape(-1,3),F,np.concatenate([V.reshape(-1,3),np.full((P.shape[0]*P.shape[1],1),float(k))],-1),N.reshape(-1,3)))
    return o
MOTHER=(14.,1.55,-21.); CALF=(8.,1.65,-12.)      # 航向（度）、速度（米/秒）、转弯半径（负为顺时针）
def pair(T,ns=1300,nt=900,t=None,amp=1.,drift=0.,w=2*np.pi/6.4,roll=0.,lift=0.):
    """第 16 段的母子姿态。母鲸左侧朝上，眼睛正好在画面中心，与第 14、15 段接上；幼鲸伴游在她的胸腹一侧。单位米。t: 相对样张时刻的秒数（None 为样张本身），amp: 摆尾幅度，drift: 幼鲸沿自己的弧线落后的角度（弧度）；roll、lift: 换气时翻身的角度与抬升。
    幼鲸的尾柄始终从母鲸左胸鳍的下面过去：越往尾巴沉得越深，母鲸翻身压低胸鳍时再让开一些，摆尾才不会穿过胸鳍。"""
    sw=lambda k,A,ph,ww=w: [(x,v+(0. if t is None else amp*A(x)*(np.sin(ww*t-ph(x))-np.sin(-ph(x))))) for x,v in k]; gr=lambda x:np.clip((x-.22)/.88,0,1)**1.35
    m=Spine([(0,2),(.12,5),(.30,11),(.55,25),(.80,33),(1.,27),(1.1,20)],sw([(0,4),(.18,9),(.34,14),(.52,10),(.72,9),(.90,2),(1.1,-12)],lambda x:20*gr(x),lambda x:3.4*x),[(0,62+roll),(.22,58+roll),(.45,46+.8*roll),(.70,26+.4*roll),(1.,2),(1.1,-4)],13.6)
    m.pin([EYE[0],float(WD(EYE[0]))*.96,EYE[1]],[0,0,.05+lift])
    q=lambda ww,ph:0. if t is None else amp*(np.sin(ww*t-ph)-np.sin(-ph)); f=q(w*.5,.6); g=q(w*.5,1.9); kc=q(w,3.6)
    A=build(m,T,dict(d0=(.42-.05*f,.80,-.62+.07*f),d1=(.95-.10*g,.34+.10*g,-.72+.14*f),twist=(18+4*g,-14+6*g),sweep=.26),dict(d0=(.30,.92,-.35+.05*g),d1=(.72,.70,-.20+.08*g),twist=(6,-8),sweep=.22),curl=(.030-.022*kc,-.012-.022*kc),ns=ns,nt=nt)
    c=Spine([(0,-6),(.15,-1),(.40,13),(.65,30),(.85,36),(1.1,22)],sw([(0,6),(.3,2),(.6,-5),(.85,4),(1.1,16)],lambda x:17*gr(x),lambda x:3.2*x+1.1,w*1.55),[(0,-10),(.4,-16),(.8,-6),(1.1,4)],4.9); c.C[:,2]-=(0. if t is None else .75-.60*roll/23.)*sm((c.g-.38)/.50); c.pin([.30,0,float(ZD(.30))],[2.05,3.55,-.38+.10*q(w*.5,.3)]); fc=q(w*.8,1.)
    B=build(c,T,dict(d0=(.62,.86,-.25+.08*fc),d1=(1.,.52,-.35+.16*fc),twist=(8,-6),sweep=.24),dict(d0=(.30,1.,-.30),d1=(.62,.90,-.45),twist=(10,-4),sweep=.18),curl=(-.02,-.03),calf=True,ns=ns*2//3,nt=nt*2//3)
    if drift: # 绕自己的转弯圆心倒回去一点
        h=np.radians(CALF[0]); p=c(np.array([[.30,0,0]]))[0]; o=np.array([p[0]-np.sin(h)*CALF[2],p[1]+np.cos(h)*CALF[2]]); cb,sb=np.cos(drift),np.sin(drift); M=np.array([[cb,sb,0],[-sb,cb,0],[0,0,1.]])
        B=[(((P-[o[0],o[1],0])@M+[o[0],o[1],0]),F,V,N@M) for P,F,V,N in B]
    return A,B,m,c
if __name__=='__main__': # 白模检查
    import cv2,sys; from shortkit.raster import Raster; T=Tex(1024,8,8); l=np.array([-.55,.5,.67])
    def clay(W,R):
        for P,F,V,N in W: R.draw(P,F,np.concatenate([V,N,V[:,:1]],-1))
        n=R.A[...,4:7]; n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; sh=np.clip(n@l,0,1)*.85+.10+.10*np.clip(n[...,2],0,1); return np.clip(np.where(R.Z>-1e8,sh,.05)**.8*255,0,255).astype(np.uint8)
    A,B,m,c=pair(T); cv2.imwrite(sys.argv[1],clay(A+B,Raster(1920,1080,28.,8)))
    if len(sys.argv)>2:
        ims=[]
        for roll in (0,90):
            sp=Spine([(0,0),(1,0)],[(0,0),(1,0)],[(0,roll),(1,roll)],1.); fl=dict(d0=(.35,1.,-.45),d1=(.75,.9,-.55),twist=(12,2)); ims.append(clay(build(sp,T,fl,fl),Raster(1900,900,1.22,8,-.52,0.)))
        cv2.imwrite(sys.argv[2],np.vstack(ims))
