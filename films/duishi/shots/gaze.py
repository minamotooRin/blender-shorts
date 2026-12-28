"""温柔的鲸眼：柔化的眼周、角膜上大片的月光与夜空倒影、泡在水里的散射光。鲸眼、鲸皮、母与子三段共用这一只眼睛。
几何、肤色、虹膜由 Cycles 渲成几层底图（sims/eye_layers.py），皮肤一层、没有倒影的眼球一层；倒影、水光、海水在这里逐帧现算，所以月亮会晃、光斑会游、眼睛会轻轻转动。
长度单位厘米，原点在瞳孔中心，x 朝吻端，y 朝喉腹（画面上方）；T 是全片时间（秒）。"""
import numpy as np, cv2; import eyeskin; from shortkit import lens; from shortkit.noise import Tex, fbm; from shortkit.stage import Shot
LOOK={'eye':[[0.,{'ev':.9,'contrast':1.13,'sat':.97}],[4.6,{'ev':.55,'contrast':1.15,'sat':1.05}]]}
SIMS={'eye_layers':{'script':'sims/eye_layers.py','args':['{cache}/eye_layers.npz'],'makes':'eye_layers.npz','deps':['sims/lidsim.py']}}
C=lens.C; sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); PUP=(1.34,1.04); GAIN=2**.53   # PUP：瞳孔的半长轴、半短轴；GAIN：换到母与子一段的曝光
F32=lambda *a:[np.asarray(v,np.float32) for v in a]
class Layer:
    """一张以瞳孔为中心的底图，按画面精度自动取合适的一级缩小版"""
    def __init__(s,a,cm): s.m=[np.ascontiguousarray(a.astype(np.float32))]; s.f=float(cm)
    def level(s,k):
        while len(s.m)<=k: s.m.append(cv2.resize(s.m[-1],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
        return s.m[k]
    def at(s,z,x,y,k): im=s.level(z); h,w=im.shape[:2]; c=s.f/w; return cv2.remap(im,(x/c+w/2-.5).astype(np.float32),(h/2-y/c-.5).astype(np.float32),cv2.INTER_LINEAR if k>.6 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    def __call__(s,x,y,px): # 相邻两级按比例掺着用：只取一级的话，换级那一帧眼睑的亮边会一下子变软
        n=s.m[0].shape[1]; k=px/(s.f/n); l=float(np.clip(np.log2(max(k,1.))-.15,0,np.log2(n/24))); z=int(l); o=s.at(z,x,y,k); return o if l-z<1e-3 else o+(s.at(z+1,x,y,k)-o)*(l-z)
    def edge(s,x,y): h,w=s.m[0].shape[:2]; e=np.minimum(s.f/2-np.abs(x),s.f*h/w/2-np.abs(y)); return sm((e-.02*s.f)/(.07*s.f)).astype(np.float32)
def window(T,X,Y,t,px=0.):
    """角膜里映着的夜空。X、Y 就是角膜表面的倾斜，约等于画面上的位置：左上方一轮圆而柔的月亮，下面拖着被水波揉碎的月光；
    四周是透亮的深蓝，越往右下越清，让出瞳孔深处的蓝绿和琥珀色的虹膜；右下缘一弯很淡的回光"""
    X,Y=np.float32(X)/1.22,np.float32(Y)/1.22; k=.020; a,b=np.float32(.05*t),np.float32(.035*t); n1=T(X+a,Y-b,1.5,2)+.4*T(X-a*1.3,Y+b,3.6,5); n2=T(X-b,Y+a,1.5,4)+.4*T(X+a,Y+b*1.4,3.6,7); u=X+k*n1; v=Y+k*n2; mx,my=-.27,.215; du,dv=u-mx,v-my; r=np.hypot(X,Y); win=1-sm((np.hypot(u,v)-.44)/.30)
    e=np.hypot(du/1.2,dv); glow=np.exp(-(e/.13)**2)*.9+np.exp(-e/.17)*.55+np.exp(-e/.45)*.40; m1,m2=(X-mx)*.80+du*.20,(Y-my)*.80+dv*.20; sw=.004*np.sin(dv*70+1.7*t+3*T(X,Y,1.2,3)); d=np.hypot(m1+sw,m2*1.02); disc=np.exp(-(np.maximum(d-.026,0)/.040)**2)*.82+np.exp(-(d/.105)**2)*.18
    a_=-dv; ax=du-.30*a_-.25*a_**2-.010*np.sin(a_*26-1.9*t); hw=.050+.20*np.clip(a_,0,.5); vv=v+1.1*(du-.1)**2; q=.055*t; n=T(u*4.2+q,vv*21+q*2.2,1.,3)+.55*T(u*9.-q*1.7,vv*43+q*3.1,1.,6); rp=sm((n*.75+.62-1.05*(np.abs(ax)/hw)**1.6)/1.15)*sm((a_-.050)/.05)*np.exp(-(a_/.30)**2)*(.35+.65*sm((.36-a_)/.3)); rp=lens.blur(rp.astype(np.float32),.030/px)*.92 if px else rp      # 碎光的边缘化开，像浮在水膜里
    gd=sm((-(X*.80-Y*.60)+.34)/.80); cl=np.clip(.5+.55*fbm(T,u*1.1+v*.5,v*2.6-u*1.1,1.5,4,.5,i0=3),0,1.4); sky=C(.055,.24,.56)*(.05+.95*gd**1.3)[...,None]*(.75+.45*cl)[...,None]+C(.16,.30,.46)*(glow*(.75+.4*cl))[...,None]
    ba=np.exp(-((r-.40)/.045)**2)*np.exp(-((np.arctan2(Y,X)+.72)/.55)**2); return (win[...,None]*(sky*4.2+(disc*22.+rp*18.)[...,None]*C(.95,.98,.98))+(ba*.9)[...,None]*C(.20,.62,.78)+C(.008,.045,.075)*.8*(1-sm((r-.9)/.5))[...,None]).astype(np.float32),glow*win
class Gaze:
    def __init__(s,cache):
        z=np.load(cache/'eye_layers.npz'); s.T=Tex(1024,8,8); s.sk=[]; s.ey=[Layer(z[k],float(z[k+'_cm'])) for k in ('eye_wide','eye_core')]
        for k in ('skin_wide','skin_mid','skin_core'): a=z[k].astype(np.float32); f=float(z[k+'_cm']); s.sk.append(Layer(a,f)); s.sh=Layer(lens.blur(a[...,3],.13*a.shape[1]/f),f) if k=='skin_mid' else getattr(s,'sh',None)      # sh：眼睑在眼球上投下的软影
    def _pile(s,L,x,y,px): # 宽的打底，中间换上更清楚的
        o=None
        for l in L:
            if o is not None and not ((np.abs(x)<l.f/2)&(np.abs(y)<l.f*.28)).any(): continue
            v=l(x,y,px)
            if o is None: o=v
            else: e=l.edge(x,y)[...,None]; o=o*(1-e)+v*e
        return o
    def stars(s,o,x0,y0,px,k,glow): # 倒影里的星：直接按角膜曲率求落点，画成像素大小的光点。k: 亮度
        g=np.random.default_rng(4); n=170; a=g.uniform(-np.pi,np.pi,n); q=.40*np.sqrt(g.random(n))*1.22; f=np.minimum(g.pareto(1.5,n)+.2,7); r=np.interp(q,eyeskin.slope[:1700],eyeskin.q[:1700]); x,y=r*np.cos(a),r*np.sin(a); X,Y=(x-x0)/px,(y0-y)/px; H,W=o.shape[:2]; m=(X>1)&(X<W-2)&(Y>1)&(Y<H-2); X,Y,f=X[m],Y[m],f[m]; g_=glow[Y.astype(int),X.astype(int)]; sg=np.maximum(.0085/px,.55)
        lens.stars(o,X,Y,(f*np.exp(-g_*3)*k*2*np.pi*(.0085/px)**2)[:,None]*C(.95,1.,1.05),sg)
    def reflect(s,x,y,px,t,foc):
        """角膜把夜空映回来多少：按菲涅耳公式。foc：0 焦点还在眼底，倒影化成一片看不见的虚光；1 焦点落在角膜上"""
        r=np.hypot(x,y); g=np.interp(r,eyeskin.q,eyeskin.slope).astype(np.float32); k=g/np.maximum(r,1e-5); R,gl=window(s.T,x*k,y*k,t,px); c=1/np.sqrt(1+g*g); n=1.376; q=np.sqrt(n*n-1+c*c); F=.5*((c-q)/(c+q))**2*(1+((c*(q+c)-1)/(c*(q-c)+1))**2); s.stars(R,float(x[0,0])-px/2,float(y[0,0])+px/2,px,1.35,gl)
        R=R*(F*(1-sm((r-2.0)/.22)))[...,None]
        if foc<1: R=lens.blur(R,.20*(1-foc)/px)*np.float32(foc)
        return R
    def dapple(s,x,y,t):
        """水面起伏聚下来的光斑：大而柔，慢慢游移"""
        T=s.T; x,y=F32(x,y); d=np.float32(.22*t); a=x+1.3*T(x+d,y,.10,2)+.5*T(x-d,y+d,.27,5); b=y+1.3*T(x,y-d,.10,4)+.5*T(x+d,y-d,.27,7); net=lambda f,i,w,o:np.exp(-(T(a+.35*T(x,y+d,.6,i+1)+o,b*1.25-o*.7,f,i)/w)**2); n=net(.105,1,.34,d*.6)*np.clip(.50+.50*T(x,y,.08,6),0,1.2)+.45*net(.19,3,.30,-d*.5)*np.clip(.4+.6*T(x,y,.12,5),0,1); return np.clip(.80+.25*T(x,y,.06,7)+.42*n,.5,1.9).astype(np.float32)
    def patch(s,x,y,px,t,foc=1.,light=None):
        """眼睛和眼周在任意位置的样子（线性光）与皮肤的遮盖度。light：(瞳孔里那团光的画面, 强度)，只在退出瞳孔的头几秒用"""
        x,y=F32(x,y); q=np.exp(-((x/3.6)**2+(y/2.6)**2)**2); y1=(y*(1+.012*np.sin(t*1.53)*q)).astype(np.float32)   # 眼睑随呼吸极轻地起伏
        S=s._pile(s.sk,x,y1,px); al=np.clip(S[...,3],0,1); o=S[...,:3]*1.; m=al<.999
        if m.any(): # 眼睛小到只有几个像素时也要画：皮肤那一层在眼裂处是空的，不画眼球，画面里就忽然剩下一道死黑的缝
            i,j=np.nonzero(m.any(1))[0],np.nonzero(m.any(0))[0]; B=(slice(max(i[0]-2,0),i[-1]+3),slice(max(j[0]-2,0),j[-1]+3)); xb,yb=x[B],y[B]; g=lambda a,p_,q_:a*(np.sin(t*p_)*.6+np.sin(t*q_)*.4); jp=lambda c:float(sm((t-c)/.13)); dx=g(.022,.83,1.91)+.035*(jp(82.6)-jp(85.4)); dy=g(.015,.67,1.43)-.02*(jp(82.6)-jp(85.4))      # 注视中的眼睛也有细微的漂移和一两次小跳动
            E=s._pile(s.ey,xb-dx,yb-dy,px)
            if light is not None: G,k=light; p=1-sm((np.hypot((xb-dx)/PUP[0],(yb-dy)/PUP[1])-.965)/.05); E=E+(G[B]/GAIN-E)*(p*k)[...,None]
            sh=np.clip(s.sh(xb,y1[B],px),0,1); a=al[B][...,None]; E=E*(1-.62*sh**1.3)[...,None]+s.reflect(xb,yb,px,t,foc)*(1-.55*sh)[...,None]; o[B]=o[B]+E*(1-a)
        return (np.maximum(o,0)*GAIN).astype(np.float32),al.astype(np.float32)
    def sea(s,im,cm,t,mask=None):
        """海水：离眼睛越远散射光越厚，四周化进蓝色里；几束很淡的光、几粒失焦的浮游微光；整幅加一层柔光。画面放宽到一米多，水色渐渐让给真正的海面。mask：眼球所在处（光斑不落在上面）"""
        H,W=im.shape[:2]; K=W/1920; fh=cm*H/W; x,y=lens.grid(W,H,cm); T=s.T; lc=np.log(cm); f=lambda a,b:float(1-sm((lc-np.log(a))/(np.log(b)-np.log(a)))); k=f(60.,630.)*(1-f(.64,2.3))      # 还在眼底里时没有海水，退出瞳孔才慢慢有
        if k<=1e-3: return im
        if cm>1.6: D=1+(s.dapple(x,y,t)-1)*f(20.,110.); D=D if mask is None else 1+(D-1)*mask; im=im*D[...,None]
        r=np.hypot(x/1.15,y); u=np.float32(.10*t); q=1-f(16.,60.); hz=(.05+.13*q+(.46-.13*q)*sm((r-2.6+.5*q)/(8.-6.*q)))*(1+f(22.,70.)*(.22*T(x+u,y,.07,3)+.10*T(x-u,y+u,.19,6))); hz=np.clip(hz,0,.92)*k; sh=0.; a=x*.5+y*.87; b=x*.80-y*.6
        for n in range(-3,9): # 光束钉在世界里；每一级粗细只在合适的画面宽度里看得见
            c=2.**n; w_=1-abs(np.log2(cm/13.)-n)
            if w_>0: q=b/c+a*.10/c/13; sh=sh+sm(w_)*(T(q*.75+.02*np.float32(t),x*0+.3+n*.37,.16,2)*.50+T(q,a*.03/c+n*.21,.30,5)*.25)
        X,Y=x/cm,y/fh; sh=np.log1p(np.exp((sh+.10)*5))/5*sm((-X*.8+Y*.6*H/W+.40)/.95); wa=(C(.012,.092,.170)*(1+.35*sm(Y+.5))[...,None]+C(.05,.15,.21)*((sh*1.05*(.45+.55*f(13.,30.))+.42*sm((-X*.8+Y*.6+.15)/1.05)**1.5)*(.85+.45*f(13.,30.)))[...,None])*GAIN
        im=im*(1-hz[...,None])*(1+(C(.86,1.,1.06)-1)*k)+wa*hz[...,None]; b_=np.minimum(im,3*GAIN); g=.30*k; im=im*(1-g)+(lens.blur(b_,7*K)*.16+lens.blur(b_,30*K)*.10+lens.blur(b_,110*K)*.05)*k
        r_=np.random.default_rng(5); n=420; R=np.exp(r_.uniform(np.log(1.5),np.log(320),n)); an=r_.uniform(-np.pi,np.pi,n); px=cm/W; xx=R*np.cos(an)+.05*R*np.sin(.31*t+an*3); yy=R*np.sin(an)*.8+.05*R*np.sin(.23*t+an*5); sg=r_.uniform(1.2,7.,n)*K; q=R/cm; e=(.05+.10*r_.random(n)**2)*sm((q-.20)/.14)*k*sm((cm-3.5)/5.); X,Y=xx/px+W/2,H/2-yy/px; m=(q<.75)&(e>1e-4); d=np.zeros_like(im); lens._stars(d,X[m].astype(np.float32),Y[m].astype(np.float32),((e*2*np.pi*sg**2)[m,None]*C(.35,.8,1.)).astype(np.float32),sg[m].astype(np.float32)); return (im+d*.6*GAIN).astype(np.float32)
STAGE=np.array([[.003825,-1.5],[.006294,0],[.009387,1.2],[.01225,2],[.01493,2.6],[.01854,3.3],[.02276,4],[.02785,4.6],[.03261,5],[.04078,5.5],[.05225,6],[.07186,6.6],[.1,7.2],[.1183,7.5],[.2778,9]])      # 眼底让位给虹膜与角膜的先后：画面宽（米）→ 定稿时的段内秒数。只跟画面宽走，光影和水仍按真实时间动
class Eye(Shot):
    """鲸眼：眼底缩进瞳孔，虹膜、眼睑、眼周依次出现，不停留。开头几秒瞳孔里还是上一段那片眼底，由瞳孔里那团光照亮，焦点从眼底退到角膜，月光的倒影随之聚拢"""
    PUP=PUP
    def setup(s): import retina; s.g=Gaze(s.ctx.cache); s.glow=retina.Glow(); s.pupil=retina.in_pupil
    def frame(s,t,w):
        cm=w*100; T=s.ctx.film.real(s.shot['t0']+t); t=float(np.interp(np.log(w),np.log(STAGE[:,0]),STAGE[:,1])); X,Y=lens.grid(s.W,s.H,cm); lk=1-float(sm((t-4.6)/2.6)); im,al=s.g.patch(X,Y,cm/s.W,T,float(sm((cm-1.7)/2.6)),(s.glow(s.W,s.H,w),lk) if lk>0 else None); return s.g.sea(s.pupil(s,im,t,w,T),cm,T,al)
make=Eye
