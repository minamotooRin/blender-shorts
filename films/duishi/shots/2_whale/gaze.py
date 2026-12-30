"""温柔的鲸眼：柔化的眼周、角膜上大片的月光与夜空倒影、泡在水里的散射光。鲸眼、鲸皮、母与子三段共用这一只眼睛。
几何、肤色、虹膜由 Cycles 渲成几层底图（sims/eye_layers.py），皮肤一层、没有倒影的眼球一层；倒影、水光、海水在这里逐帧现算，所以月亮会晃、光斑会游、眼睛会轻轻转动。
长度单位厘米，原点在瞳孔中心，x 朝吻端，y 朝喉腹（画面上方）；T 是全片时间（秒）。"""
import numpy as np, cv2, taichi as ti; import eyeskin; from shortkit import lens, lumen; from shortkit.noise import Tex, fbm; from shortkit.stage import Shot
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
A2=ti.types.ndarray(dtype=ti.f32,ndim=2); A3=ti.types.ndarray(dtype=ti.f32,ndim=3); FT=ti.template()
@ti.func
def ss(t): t=ti.min(ti.max(t,0.),1.); return t*t*(3-2*t)
@ti.func
def pick(T,u,v,f,i): # 与 shortkit.noise.Tex 同一种采样，坐标也用双精度算
    x=(ti.cast(u,ti.f64)*f/8+.137*i)*1024; y=(ti.cast(v,ti.f64)*f/8+.311*i)*1024; a=ti.floor(x); b=ti.floor(y); g=ti.cast(x-a,ti.f32); q=ti.cast(y-b,ti.f32); A=ti.cast(a,ti.i32); B=ti.cast(b,ti.i32); s=0.
    X=ti.Vector([g*(-.5+g*(1-.5*g)),1+g*g*(1.5*g-2.5),g*(.5+g*(2-1.5*g)),g*g*(.5*g-.5)]); Y=ti.Vector([q*(-.5+q*(1-.5*q)),1+q*q*(1.5*q-2.5),q*(.5+q*(2-1.5*q)),q*q*(.5*q-.5)])
    for m in ti.static(range(4)):
        for n in ti.static(range(4)): s+=Y[m]*X[n]*T[i%8,(B+m-1)&1023,(A+n-1)&1023]
    return s
_F={}
def field(T): # Tex 的八张贴图放到显卡上，同一份只放一次
    if id(T) not in _F: lumen.init(); f=ti.field(ti.f32,T.t.shape); f.from_numpy(T.t); _F[id(T)]=f,T
    return _F[id(T)][0]
@ti.func
def wuv(T,X,Y,t): # 水波轻轻推着倒影走
    k=.020; a=.05*t; b=.035*t; return X+k*(pick(T,X+a,Y-b,1.5,2)+.4*pick(T,X-a*1.3,Y+b,3.6,5)),Y+k*(pick(T,X-b,Y+a,1.5,4)+.4*pick(T,X+a,Y+b*1.4,3.6,7))
MX,MY=-.27,.215
@ti.kernel
def _ripple(X_:A2,Y_:A2,o:A2,T:FT,t:ti.f32): # 被水波揉碎的月光
    for i,j in ti.ndrange(o.shape[0],o.shape[1]):
        u,v=wuv(T,X_[i,j]/1.22,Y_[i,j]/1.22,t); du=u-MX; a=MY-v; ax=du-.30*a-.25*a**2-.010*ti.sin(a*26-1.9*t); hw=.050+.20*ti.min(ti.max(a,0.),.5); vv=v+1.1*(du-.1)**2; q=.055*t
        n=pick(T,u*4.2+q,vv*21+q*2.2,1.,3)+.55*pick(T,u*9.-q*1.7,vv*43+q*3.1,1.,6); o[i,j]=ss((n*.75+.62-1.05*ti.pow(ti.abs(ax)/hw,1.6))/1.15)*ss((a-.050)/.05)*ti.exp(-(a/.30)**2)*(.35+.65*ss((.36-a)/.3))
@ti.kernel
def _window(X_:A2,Y_:A2,rp:A2,o:A3,gl:A2,T:FT,t:ti.f32):
    for i,j in ti.ndrange(rp.shape[0],rp.shape[1]):
        X=X_[i,j]/1.22; Y=Y_[i,j]/1.22; u,v=wuv(T,X,Y,t); du=u-MX; dv=v-MY; r=ti.sqrt(X*X+Y*Y); win=1-ss((ti.sqrt(u*u+v*v)-.44)/.30); e=ti.sqrt((du/1.2)**2+dv*dv); glow=ti.exp(-(e/.13)**2)*.9+ti.exp(-e/.17)*.55+ti.exp(-e/.45)*.40
        m1=(X-MX)*.80+du*.20; m2=(Y-MY)*.80+dv*.20; sw=.004*ti.sin(dv*70+1.7*t+3*pick(T,X,Y,1.2,3)); d=ti.sqrt((m1+sw)**2+(m2*1.02)**2); disc=ti.exp(-(ti.max(d-.026,0.)/.040)**2)*.82+ti.exp(-(d/.105)**2)*.18
        gd=ss((-(X*.80-Y*.60)+.34)/.80); cl=0.
        for k in ti.static(range(4)): cl+=.5**k*pick(T,u*1.1+v*.5,v*2.6-u*1.1,1.5*2.03**k,3+k)
        cl=ti.min(ti.max(.5+.55*cl,0.),1.4); sky=ti.Vector([.055,.24,.56])*(.05+.95*ti.pow(gd,1.3))*(.75+.45*cl)+ti.Vector([.16,.30,.46])*(glow*(.75+.4*cl))
        ba=ti.exp(-((r-.40)/.045)**2)*ti.exp(-((ti.atan2(Y,X)+.72)/.55)**2); c=win*(sky*4.2+(disc*22.+rp[i,j]*18.)*ti.Vector([.95,.98,.98]))+ba*.9*ti.Vector([.20,.62,.78])+ti.Vector([.008,.045,.075])*.8*(1-ss((r-.9)/.5)); gl[i,j]=glow*win
        for q in ti.static(range(3)): o[i,j,q]=c[q]
def window(T,X,Y,t,px=0.):
    """角膜里映着的夜空。X、Y 就是角膜表面的倾斜，约等于画面上的位置：左上方一轮圆而柔的月亮，下面拖着被水波揉碎的月光；
    四周是透亮的深蓝，越往右下越清，让出瞳孔深处的蓝绿和琥珀色的虹膜；右下缘一弯很淡的回光"""
    X,Y=[np.ascontiguousarray(v,np.float32) for v in (X,Y)]; F=field(T); rp=np.empty(X.shape,np.float32); _ripple(X,Y,rp,F,float(t)); rp=lens.blur(rp,.030/px)*np.float32(.92) if px else rp      # 碎光的边缘化开，像浮在水膜里
    o=np.empty((*X.shape,3),np.float32); g=np.empty(X.shape,np.float32); _window(X,Y,rp,o,g,F,float(t)); return o,g
@ti.func
def dapple(T,x,y,d):
    """水面起伏聚下来的光斑：大而柔，慢慢游移"""
    a=x+1.3*pick(T,x+d,y,.10,2)+.5*pick(T,x-d,y+d,.27,5); b=y+1.3*pick(T,x,y-d,.10,4)+.5*pick(T,x+d,y-d,.27,7); w=.35*pick(T,x,y+d,.6,2); v=.35*pick(T,x,y+d,.6,4)
    p=pick(T,a+w+d*.6,b*1.25-d*.42,.105,1)/.34; q=pick(T,a+v-d*.5,b*1.25+d*.35,.19,3)/.30; n=ti.exp(-p*p)*ti.min(ti.max(.5+.5*pick(T,x,y,.08,6),0.),1.2)+.45*ti.exp(-q*q)*ti.min(ti.max(.4+.6*pick(T,x,y,.12,5),0.),1.); return ti.min(ti.max(.80+.25*pick(T,x,y,.06,7)+.42*n,.5),1.9)
@ti.kernel
def _sea(im:A3,mask:A2,beams:A2,T:FT,cm:ti.f32,t:ti.f32,k:ti.f32,fd:ti.f32,fq:ti.f32,fh_:ti.f32,fb:ti.f32,G:ti.f32): # sea 的逐像素部分：光斑、散射光、光束；写回 im
    H,W=im.shape[0],im.shape[1]; px=cm/W; fh=cm*H/W; q=1-fq; u=.10*t; on=mask.shape[0]==H; nb=beams.shape[0]
    for i,j in ti.ndrange(H,W):
        y=fh/2-(i+.5)*px; Y=y/fh; x=(j+.5)*px-cm/2; X=x/cm; e=1.
        if fd>0:
            e=1+(dapple(T,x,y,.22*t)-1)*fd
            if on: e=1+(e-1)*mask[i,j]
        r=ti.sqrt((x/1.15)**2+y*y); h=.05+.13*q+(.46-.13*q)*ss((r-2.6+.5*q)/(8.-6.*q))
        if fh_>0: h*=1+fh_*(.22*pick(T,x+u,y,.07,3)+.10*pick(T,x-u,y+u,.19,6))
        h=ti.min(ti.max(h,0.),.92)*k; sh=0.; a=x*.5+y*.87; b=x*.80-y*.6
        for z in range(nb): c=beams[z,0]; n=beams[z,2]; g=b/c+a*.10/c/13; sh+=beams[z,1]*(pick(T,g*.75+.02*t,.3+n*.37,.16,2)*.50+pick(T,g,a*.03/c+n*.21,.30,5)*.25)
        sh=ti.log(1+ti.exp((sh+.10)*5))/5*ss((-X*.8+Y*.6*H/W+.40)/.95); v=(sh*1.05*(.45+.55*fb)+.42*ss((-X*.8+Y*.6+.15)/1.05)**1.5)*(.85+.45*fb)
        o=ti.Vector([im[i,j,0],im[i,j,1],im[i,j,2]])*(e*(1-h))*ti.Vector([1-.14*k,1.,1+.06*k])+(ti.Vector([.012,.092,.170])*(1+.35*ss(Y+.5))+ti.Vector([.05,.15,.21])*v)*(G*h)
        for c in ti.static(range(3)): im[i,j,c]=o[c]
class Gaze:
    def __init__(s,cache):
        z=np.load(cache/'eye_layers.npz'); s.T=Tex(1024,8,8); s.TX=field(s.T); s.sk=[]; s.ey=[Layer(z[k],float(z[k+'_cm'])) for k in ('eye_wide','eye_core')]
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
        H,W=im.shape[:2]; K=W/1920; lc=np.log(cm); f=lambda a,b:float(1-sm((lc-np.log(a))/(np.log(b)-np.log(a)))); k=f(60.,630.)*(1-f(.64,2.3))      # 还在眼底里时没有海水，退出瞳孔才慢慢有
        if k<=1e-3: return im
        beams=np.array([(c,sm(w_),n) for n in range(-3,9) for c,w_ in ((2.**n,1-abs(np.log2(cm/13.)-n)),) if w_>0] or [(1.,0.,0.)])      # 光束钉在世界里；每一级粗细只在合适的画面宽度里看得见。画面窄于 8 毫米时一级都没有，补一条强度为零的，显卡程序不收空表
        im=np.array(im,np.float32,order='C'); _sea(im,np.ones((1,1),np.float32) if mask is None else np.ascontiguousarray(mask,np.float32),beams.astype(np.float32),s.TX,cm,float(t),k,f(20.,110.) if cm>1.6 else 0.,f(16.,60.),f(22.,70.),f(13.,30.),GAIN)
        b_=np.minimum(im,np.float32(3*GAIN)); im*=np.float32(1-.30*k)
        for q,w_ in ((7,.16),(30,.10),(110,.05)): im+=lens.blur(b_,q*K)*np.float32(w_*k)      # 整幅加一层柔光
        r_=np.random.default_rng(5); n=420; R=np.exp(r_.uniform(np.log(1.5),np.log(320),n)); an=r_.uniform(-np.pi,np.pi,n); px=cm/W; xx=R*np.cos(an)+.05*R*np.sin(.31*t+an*3); yy=R*np.sin(an)*.8+.05*R*np.sin(.23*t+an*5); sg=r_.uniform(1.2,7.,n)*K; q=R/cm; e=(.05+.10*r_.random(n)**2)*sm((q-.20)/.14)*k*sm((cm-3.5)/5.); X,Y=xx/px+W/2,H/2-yy/px; m=(q<.75)&(e>1e-4); lens._stars(im,X[m],Y[m],(e*2*np.pi*sg**2)[m,None]*C(.35,.8,1.)*.6*GAIN,sg[m]); return im
STAGE=np.array([[.003825,-1.5],[.006294,0],[.009387,1.2],[.01225,2],[.01493,2.6],[.01854,3.3],[.02276,4],[.02785,4.6],[.03261,5],[.04078,5.5],[.05225,6],[.07186,6.6],[.1,7.2],[.1183,7.5],[.2778,9]])      # 眼底让位给虹膜与角膜的先后：画面宽（米）→ 定稿时的段内秒数。只跟画面宽走，光影和水仍按真实时间动
class Eye(Shot):
    """鲸眼：眼底缩进瞳孔，虹膜、眼睑、眼周依次出现，不停留。开头几秒瞳孔里还是上一段那片眼底，由瞳孔里那团光照亮，焦点从眼底退到角膜，月光的倒影随之聚拢"""
    PUP=PUP
    def setup(s): import retina; s.g=Gaze(s.ctx.cache); s.glow=retina.Glow(); s.pupil=retina.in_pupil
    def frame(s,t,w):
        cm=w*100; T=s.ctx.film.real(s.shot['t0']+t); t=float(np.interp(np.log(w),np.log(STAGE[:,0]),STAGE[:,1])); X,Y=lens.grid(s.W,s.H,cm); lk=1-float(sm((t-4.6)/2.6)); im,al=s.g.patch(X,Y,cm/s.W,T,float(sm((cm-1.7)/2.6)),(s.glow(s.W,s.H,w),lk) if lk>0 else None); return s.g.sea(s.pupil(s,im,t,w,T),cm,T,al)
make=Eye
