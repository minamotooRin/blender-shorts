"""两台引擎：半人马座 A（翘曲尘带、喷流、射电瓣）和 M87（黑洞剪影、喷流、整颗巨椭圆星系）。单位 kpc。"""
import numpy as np, cv2
from numba import njit, prange
from shortkit import lens; from shortkit.noise import fbm
from gal_field import _vn, _fb, C; from gal_near import _rg
import blackhole; from gal_disc import Fast as Tex
@njit(parallel=True,fastmath=True)
def cena(X,Y,px,az,rot):
    """椭圆星系与横过它的翘曲尘盘。az 为喷流方位"""
    h,w=X.shape; o=np.zeros((h,w,4),np.float32); ca,sa=np.cos(az),np.sin(az); fine=min(px/30.,1.)
    for i in prange(h):
        for j in range(w):
            u=X[i,j]*ca+Y[i,j]*sa; v=-X[i,j]*sa+Y[i,j]*ca; r=np.sqrt((u*1.06)**2+(v*.95)**2+.02)
            if r>60.: continue
            g=1.55*np.exp(-3.1*((r/2.2)**.30-1))*.23*min((60.-r)/20.,1.); sh=1+.05*np.sin(r*1.9+2.*np.arctan2(v,u))*np.exp(-((r-13.)/6.)**2)   # 潮汐壳层
            L=np.sqrt(v*v+u*u); wp=.85*np.sin(v*.42+.35)*np.exp(-(v/7.5)**2)+.22*np.sin(v*1.3+1.); d=u-wp; n1=_fb(v*.55+3,u*.55,11,4); n2=_fb(v*1.7,u*2.4+5,17,5); n3=_fb(v*5.2,u*7.1,23,4)*fine; wd=.62+.045*v*v*.6+.35*n1; en=np.exp(-(abs(v)/6.6)**3.2)
            b=np.exp(-(d/max(wd,.2))**2)*en; b2=np.exp(-((d-.95-.10*v)/.30)**2)*en*.55+np.exp(-((d+1.05-.13*v)/.24)**2)*en*.4; f=_rg(v*1.15+rot,u*2.9,31,5); tau=(b*(1.5+2.4*f+1.7*n2)+b2*(.4+2.1*f+1.4*n2))*(1+.6*n3); tau=max(tau,0.)*1.05
            y=max(n2*.8+n3*.7+.05,0.)**2*(np.exp(-((abs(d)-wd*.72)/.26)**2))*en*2.6; hi=max(n3*1.2+n2*.5-.30,0.)*b*1.1; e=(np.exp(-.55*tau),np.exp(-.98*tau),np.exp(-1.6*tau))
            for c in range(3): o[i,j,c]=g*sh*(1.04,.80,.53)[c]*(.05+.95*e[c])+(y*(.48,.70,1.2)[c]+hi*(1.15,.46,.52)[c])*(.25+.6*e[c])*.55
            o[i,j,3]=min(g*1.2+1-np.exp(-tau*.7),1.)
    return o
@njit(parallel=True,fastmath=True)
def lobes(X,Y,az,ln,Ls,tm,w):
    """喷流与射电瓣。ln：喷流此刻伸出多远；Ls：射电瓣此刻的半长；w：画面宽"""
    h,W=X.shape; o=np.zeros((h,W,3),np.float32); ca,sa=np.cos(az),np.sin(az)
    for i in prange(h):
        for j in range(W):
            u=X[i,j]*ca+Y[i,j]*sa; v=-X[i,j]*sa+Y[i,j]*ca; z=abs(u); sg=1. if u>0 else -1.; k=0.; kn=0.
            if z<ln*1.1 and ln>.02: # 内喷流：先窄后宽，结节沿途流动
                bend=.035*sg*z*np.sin(np.log(z+.3)*1.9+.5); hw=.05+.085*z**.86; q=(v-bend)/hw
                if abs(q)<4: fr=min(max((ln-z)/(.10*ln+.05),0.),1.); lz=np.log(z+.10); n=_fb(lz*5.5-tm*.55,q*.55+sg*9,41,4); m=_vn(lz*3.6-tm*.42,sg*5.,43); m=m*m*m; e=np.exp(-q*q*1.25)*(.55+.45*q*q*.8); k=fr*e*(.45+.75*n+2.4*m)*(z+.5)**-.42*1.35*(1. if sg>0 else .62); k+=np.exp(-((z-ln*.93)/(.05*ln+.03))**2-q*q*2.2)*.9*fr*(ln<Ls*.9 or ln<30.)
            if Ls>.5: # 射电瓣：气泡沿轴涌出，边缘增亮，里面全是细丝
                for s2 in range(2):
                    L=Ls*(1. if s2==0 else .44); 
                    if s2==1 and Ls<60.: L=Ls*.44
                    a=z/L; tw=.16*sg*np.sin(a*3.4+.6)*L*(1 if s2==0 else .3); q=(v-tw)/L
                    if a>1.25 or abs(q)>.62: continue
                    n0=_fb(a*2.3+sg*4+s2*7,q*2.6+3-tm*.02,51,4); wdt=(.055+.235*np.sin(min(a*1.02,1.)*2.55)**1.25*(a+.25)**.35)*(1+.36*n0); x=abs(q+.07*n0)/max(wdt,.02); hd=1.03+.10*n0-a
                    if hd<=0 or x>1.55: continue
                    body=min(max((1.32-x)/.5,0.),1.)*min(hd/.12,1.); body=body*body*(3-2*body); ro=min(max((a-.015)/.16,0.),1.); body*=ro*ro*(3-2*ro); edge=np.exp(-((x-.92)/.20)**2)*.55+np.exp(-((hd-.10)/.075)**2)*.8*np.exp(-x*x*.8)
                    q1=a*7.+n0*1.8+sg*3-tm*.10; q2=q*9.+n0*1.5+s2*11; f=_rg(q1,q2,61,6); f2=_rg(q1*2.3+3,q2*1.4+f,67,5); sm=.5+.5*_fb(q1*.8,q2*.8,71,4); kn+=body*(.10*sm+.34*f**1.6*(.4+sm)+.24*f2**2+edge*(.12+.35*f))*(1. if s2==0 else 1.25)*(.55+.55*a)*(.95 if sg>0 else .82)
            t=min(z/(Ls+1e-3),1.)
            for c in range(3): o[i,j,c]=k*(.66,.80,1.25)[c]+kn*((.50,.56,1.00)[c]*(1-.45*t)+(.86,.58,.80)[c]*.45*t)*.42
    return o
RG=9.6e12/3.0857e19  # M87 黑洞的引力半径 GM/c²，kpc
class M87:
    def __init__(s,W,H,seed=3):
        s.W,s.H=W,H; s.T=Tex(512,8,8); r=np.random.default_rng(seed); s.st=[(r.uniform(-.5,.5,(1700,2)),np.minimum((r.pareto(1.25,1700)+.15)*.62,14),r.uniform(3300,5200,1700)) for _ in range(12)]; n=5200; R=np.exp(r.normal(np.log(24.),.95,n)); a=r.uniform(0,2*np.pi,n); s.gc=(R*np.cos(a),R*np.sin(a)*.84,np.minimum(np.exp(r.normal(0,1.1,n)),12),r.random(n)<.55); s.c={}
    def hole(s,cw,cx,cy,tm,az):
        """黑洞剪影：热气体的薄光环，朝镜头转来的一侧更亮；其余全暗"""
        W,H=s.W,s.H; m=1 if W<=1000 else 2; X,Y=lens.grid(W//m,H//m,cw/RG,cx/RG,cy/RG); c,z=np.cos(az+np.pi/2-.0),np.sin(az+np.pi/2); u=X*c+Y*z; v=-X*z+Y*c; T=s.T; om=lambda r:r**-1.5
        def tex(r,a): p=a-tm*22.*om(r); l=np.log(r); return np.clip(1+.20*fbm(T,l*1.5,p/(2*np.pi)*2,2.,3,.5,i0=1),.3,2.2)*(r/5.)**-3.*np.exp(-(r/14.)**2)
        rgb,sh,cov=blackhole.image(u.astype(np.float32),v.astype(np.float32),163.,6400.,rin=3.6,rout=34.,tex=tex,bmax=max(cw/RG,30.)*.62+6); l=rgb@C(.3,.55,.15); q=rgb/np.maximum(rgb.max(-1,keepdims=True),1e-9); l=l/s.norm(); o=(l**1.25*1.35)[...,None]*(q*.35+.65*C(1.14,.62,.29)); o=cv2.resize(o.astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC).clip(0); b=.55*RG/cw*W; return lens.blur(o,max(b,.6))*.8+lens.blur(o,b*3.2)*.2
    def norm(s): # 用固定取景定亮度，与从哪一帧开始渲染无关
        if 'n' not in s.c: X,Y=lens.grid(240,135,46.); g=blackhole.image(X.astype(np.float32),Y.astype(np.float32),163.,6400.,rin=3.6,rout=34.,tex=lambda r,a:(r/5.)**-3.*np.exp(-(r/14.)**2),bmax=36.)[0]@C(.3,.55,.15); s.c['n']=float(np.percentile(g[g>0],98.))
        return s.c['n']
    def frame(s,cw,cx,cy,t,az,K):
        """cw：画面宽 kpc；cx,cy：画面中心的位置"""
        W,H=s.W,s.H; o=np.zeros((H,W,3),np.float32); px=cw/W; lw=np.log10(cw)
        if cw<900*RG: o+=s.hole(cw,cx,cy,t,az)*float(np.clip((np.log(900*RG)-np.log(cw))/1.2,0,1))
        k=2; X,Y=lens.grid(W//k,H//k,cw,cx,cy); jet=m87jet(X,Y,az,cw,RG,t); g=float(np.clip((lw-np.log10(55*RG))/1.0,0,1)); o+=cv2.resize(jet,(W,H),interpolation=cv2.INTER_CUBIC).clip(0)*g
        cg=float(np.clip((lw+3.6)/2.6,0,1)); Z=m87stars(X,Y); o+=cv2.resize(Z,(W,H),interpolation=cv2.INTER_CUBIC)[...,None]*C(1.04,.78,.50)*cg*(.036+1.05*float(np.clip((lw-.40)/1.25,0,1))**1.6)   # 未分辨的恒星光
        lens.stars(o,[W/2-cx/px],[H/2+cy/px],[C(.95,.95,1.05)*9*K*K*float(np.clip((lw-np.log10(500*RG))/.8,0,1))],1.0*max(K,.6))
        # 从恒星之间退出来：每个倍频一层星点
        a=float(np.clip((lw+4.4)/1.,0,1)*np.clip((.75-lw)/1.,0,1))
        if a>0:
            e=np.log2(cw/1e-6)
            for j in range(6):
                q=int(np.floor(e))-1+j; f=2.**(q)*1e-6; wt=np.clip(e-q+1.6,0,1)*np.clip(3.2-(e-q),0,1) if True else 0; p,fl,Tk=s.st[q%12]; rr=((q*7919)%628)/100.; x=(p[:,0]*np.cos(rr)-p[:,1]*np.sin(rr))*f*2.2; y=(p[:,0]*np.sin(rr)+p[:,1]*np.cos(rr))*f*2.2
                if wt>0: lens.stars(o,(x-cx)/px+W/2,H/2-(y-cy)/px,lens.bbody(Tk)*(fl*.55*wt*a*K*K)[:,None],.7*max(K,.6))
        b=float(np.clip((lw-.9)/.6,0,1))
        if b>0: x,y,f,blue=s.gc; c=np.where(blue[:,None],C(.86,.90,1.02),C(1.1,.76,.46)); lens.stars(o,(x-cx)/px+W/2,H/2-(y-cy)/px,c*(np.minimum(f,7)*.30*b*K*K*min((130./cw)**1.1,2.2))[:,None],.60*max(K,.6))
        return o
@njit(parallel=True,fastmath=True)
def m87stars(X,Y):
    h,w=X.shape; o=np.zeros((h,w),np.float32)
    for i in prange(h):
        for j in range(w): r=np.sqrt((X[i,j]*.92)**2+(Y[i,j]*1.08)**2); o[i,j]=1.15/(1+(r/.62)**2)**.60*np.exp(-r/75.)*(1/(1+(r/28.)**2)**.25)
    return o
@njit(parallel=True,fastmath=True)
def m87jet(X,Y,az,cw,rg,tm):
    """朝镜头而来的喷流：从黑洞口到 2 kpc 都是同一个抛物面，边缘亮、中间暗，结节向外流；尽头散成烟"""
    h,w=X.shape; o=np.zeros((h,w,3),np.float32); ca,sa=np.cos(az),np.sin(az); K0=(1.15,1.42,1.9,2.6,.62,.30,.12)
    for i in prange(h):
        for j in range(w):
            u=X[i,j]*ca+Y[i,j]*sa; v=-X[i,j]*sa+Y[i,j]*ca; z=u
            if z<rg*2.: continue
            if z>9.: continue
            lz=np.log(z/rg); far_=z/(z+.30); hw=rg*1.9*(z/rg)**.60+.050*z*far_; w2=hw*(1+.12*np.sin(lz*2.6)); dv=v-hw*.35*np.sin(lz*1.7+.4)*min(max(lz-8.,0.)/6.,1.); q=dv/w2
            if abs(q)>5.: continue
            n=_fb(lz*3.2-tm*1.5,q*.9,81,5); m=_vn(lz*1.45-tm*.35,3.,83); m=m**4; f=_rg(lz*5.-tm*1.6+q*.6,q*1.7+n,87,4); lim=np.exp(-((abs(q)-.78)/.30)**2)*.85+np.exp(-q*q*1.1)*.55; kn=0.
            for k in range(7): kn+=np.exp(-((z-K0[k]*.72)/(.028+.030*K0[k]))**2)*(1.7,.95,.6,.35,.8,.7,.9)[k]
            I=lim*((.30+.7*max(n+.25,0.)+.6*f+2.0*m)*(1-.62*far_)+2.6*kn*np.exp(-q*q*.7)*(.55+.9*f))*min(max((lz-2.3)/2.6,0.),1.)**2; fade=min(max((9.-z)/6.5,0.),1.)**2; far=1. if z<2.1 else np.exp(-(z-2.1)/1.7); s=(z/cw*3.2+.04)**-.40*min(z/(cw*.004),1.); I*=fade*far*s*.62
            wsp=np.exp(-abs(q)*.95)*.05*fade*far*s*min(max((lz-2.3)/2.6,0.),1.)**2
            for c in range(3): o[i,j,c]=I*(.62,.82,1.28)[c]+wsp*(.6,.7,1.1)[c]
    return o
