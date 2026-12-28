"""两台引擎：半人马座 A（翘曲尘带、喷流、射电瓣）和 M87（黑洞剪影、喷流、整颗巨椭圆星系）。单位 kpc。"""
import numpy as np, cv2
from numba import njit, prange
from shortkit import lens; from shortkit.noise import fbm
from gal_field import _h, _vn, _fb, C; from gal_near import _rg
import blackhole; from gal_disc import Fast as Tex
@njit(parallel=True,fastmath=True)
def cena(X,Y,px,az,rot):
    """椭圆星系与横过它的翘曲尘盘。az 为喷流方位"""
    h,w=X.shape; o=np.zeros((h,w,4),np.float32); ca,sa=np.cos(az),np.sin(az); fine=min(px/30.,1.)
    for i in prange(h):
        for j in range(w):
            u=X[i,j]*ca+Y[i,j]*sa; v=-X[i,j]*sa+Y[i,j]*ca; r=np.sqrt((u*1.06)**2+(v*.95)**2+.02)
            if r>60.: continue
            g=1.62*np.exp(-3.75*((r/2.2)**.30-1))*.25*min((60.-r)/20.,1.); sh=1+.05*np.sin(r*1.9+2.*np.arctan2(v,u))*np.exp(-((r-13.)/6.)**2)   # 潮汐壳层
            L=np.sqrt(v*v+u*u); wp=.85*np.sin(v*.42+.35)*np.exp(-(v/7.5)**2)+.22*np.sin(v*1.3+1.); d=u-wp; n1=_fb(v*.55+3,u*.55,11,4); n2=_fb(v*1.7,u*2.4+5,17,5); n3=_fb(v*5.2,u*7.1,23,4)*fine; wd=.62+.045*v*v*.6+.35*n1; en=np.exp(-(abs(v)/6.6)**3.2)
            b=np.exp(-(d/max(wd,.2))**2)*en; b2=np.exp(-((d-.95-.10*v)/.30)**2)*en*.55+np.exp(-((d+1.05-.13*v)/.24)**2)*en*.4; f=_rg(v*1.15+rot,u*2.9,31,5); tau=(b*(1.5+2.4*f+1.7*n2)+b2*(.4+2.1*f+1.4*n2))*(1+.6*n3); wf=max(_rg(v*.62+n1*.5+7,u*1.05+n2*.35,37,5)-.52,0.)*np.exp(-(d/2.6)**2)*np.exp(-(v/8.5)**2); tau=max(tau,0.)*1.30+wf*(3.2+2.*n3)
            y=max(n2*.8+n3*.7+.05,0.)**2*(np.exp(-((abs(d)-wd*.72)/.26)**2))*en*4.6; hi=max(n3*1.2+n2*.5-.27,0.)*b*1.7; e=(np.exp(-.76*tau),np.exp(-1.*tau),np.exp(-1.30*tau))
            for c in range(3): o[i,j,c]=g*sh*(1.04,.80,.53)[c]*(.05+.95*e[c])+(y*(.48,.70,1.2)[c]+hi*(1.15,.46,.52)[c])*(.25+.6*e[c])*.55
            o[i,j,3]=min(g*1.2+1-np.exp(-tau*.7),1.)
    return o
@njit(fastmath=True)
def _lobe(z,v,L,sg,sd,tm):
    """一片射电瓣的亮度：喷流吹起的旧等离子体，像烟。三层不同深度叠在一起，边界被湍流啃碎，里面是沿流向拉长的细丝，外缘断断续续地亮"""
    a=z/L; b=v/L
    if a>1.25 or abs(b)>.60 or a<.004: return 0.
    w1=_fb(a*2.1+sd,b*2.4+3,sd,2); w2=_fb(a*2.3+9,b*2.1+sd,sd+3,2); w3=_fb(a*6.+w2*1.2,b*6.+sd+tm*.02,sd+5,3); w4=_fb(a*6.+31,b*6.+w1*1.2,sd+7,3); r=min(a*2.2,1.); s=0.
    A=a+(.12*w1+.055*w3)*r; B=b+(.13*w2+.060*w4)*r
    for l in range(3):
        kl=1.-.14*l; ol=(l-1)*.035*r
        if sg>0: c=.055*np.sin(A*3.9-.9)+.14*A*A+ol; h=(.012+.10*np.exp(-((A-.36)/.17)**2)+.165*np.exp(-((A-.80)/.24)**2))*kl; dc=.21*np.cos(A*3.9-.9)+.28*A
        else: c=-.040*np.sin(A*4.2)-.10*A*A-ol; h=(.012+.070*np.exp(-((A-.25)/.12)**2)+.185*np.exp(-((A-.68)/.27)**2))*kl; dc=-.21*np.cos(A*4.2)-.22*A
        x=(B-c)/h; y=(A-.76)/.36 if A>.76 else 0.; q=np.sqrt(x*x+y*y)
        if q>1.9: continue
        n=_fb(A*9.+l*7.,B*12.+sd,sd+21+l,5); e=min(max((1.22-q+.95*n)/.85,0.),1.); e=e*e*(3-2*e)
        if e<=0: continue
        P=A+dc*(B-c)*.6; Q=B-c; f=_rg(P*3.6+l*5.+w3*.55+sd,Q*15.+w4*.9,sd+31+l*3,5); g=_rg(P*8.5+l*3.+f*.35,Q*31.+w3*1.6+sd,sd+41+l*3,4); sm=.5+.5*_fb(P*3.+l*9.,Q*6.+sd,sd+51+l,3); pt=min(max(.62+2.1*_fb(P*2.2+l*4.+3.,Q*4.2+sd+l,sd+61+l,3),.12),1.7)
        rim=np.exp(-((q-.92-.5*n)/.22)**2)*max(.45+1.6*w3,0.); s+=e*((.035+.14*sm*sm+.95*f**2.5*(.15+1.2*sm)+.62*g**2.5*sm)*pt+rim*(.12+.75*f*f+.3*g*g))*(.44-.05*l)
    ro=min(max((a-.004)/.10,0.),1.); return s*ro*(.50+.62*min(a,1.))
@njit(fastmath=True)
def _knots(lz,q,sd,n,tm):
    """喷流里的结节：沿对数距离散布、各不相同，内侧边缘清楚、外侧拖成尾巴，横向也错开"""
    s=0.; y=lz*n-tm; i0=int(np.floor(y))
    for i in range(i0-1,i0+2):
        a=_h(i,3,sd); b=_h(i,5,sd); c=_h(i,7,sd); d=y-(i+.15+.7*a); wz=.10+.17*b; wz=wz*(.55 if d<0 else 1.5); o=(c-.5)*1.1; wq=.42+.40*_h(i,9,sd); s+=np.exp(-(d/wz)**2-((q-o)/wq)**2)*(.22+2.3*_h(i,11,sd)**3)
    return s
@njit(parallel=True,fastmath=True)
def lobes(X,Y,az,ln,Li,Lo,tm,w):
    """喷流与射电瓣。ln：喷流此刻伸出多远；Li、Lo：内瓣与外瓣此刻的长度；w：画面宽"""
    h,W=X.shape; o=np.zeros((h,W,3),np.float32); ca,sa=np.cos(az),np.sin(az); px=w/W
    for i in prange(h):
        for j in range(W):
            u=X[i,j]*ca+Y[i,j]*sa; v=-X[i,j]*sa+Y[i,j]*ca; z=abs(u); sg=1. if u>0 else -1.; k=0.; kw=0.; k1=0.; k2=0.
            if z<ln*1.05 and ln>.02: # 细而多结的喷流，轻轻蜿蜒，越往外越散
                lz=np.log2(z/.10+.35); bend=z*(.030*np.sin(lz*1.55+.6+(0. if sg>0 else 2.))+.016*np.sin(lz*3.7+1.-tm*.06)+.010*np.sin(lz*8.1+tm*.10)); fr=(z/ln)**5; h0=(.030+.026*z**.90)*(1+2.2*fr); hw=max(h0,px*.55); th=h0/hw; q=(v-bend)/hw
                if abs(q)<9.:
                    tip=min(max((ln*(1+.05*np.sin(q*3.+tm))-z)/(.55*ln),0.),1.)**.9/(1+1.2*fr); n=_fb(lz*6.-tm*.4,q*.8+sg*9,41,4); f=_rg(lz*3.2-tm*.25+q*.35,q*.9+n*.5,43,4); kn=_knots(lz,q,47+int(sg),2.6,tm*.12)+.5*_knots(lz+.3,q,53+int(sg),6.1,tm*.2); dim=1. if sg>0 else .20
                    k=tip*th*(np.exp(-q*q*.9)*(.10+.45*max(n+.2,0.)+.65*f*f)+2.1*kn)*(z+.35)**-.30*dim; kw=tip*np.exp(-abs(q)*.62)*max(.5+n,0.)*.10*(z+.6)**-.3*dim
            if Li>.3: k1=_lobe(z,v,Li,sg,51,tm*.6)*min(max((Li/8.5-.1)*1.6,0.),1.)
            if Lo>1.: k2=_lobe(z,v,Lo,sg,71,tm*.25)
            t=min(z/(Lo+1e-3),1.)
            for c in range(3): o[i,j,c]=k*(.80,.90,1.18)[c]+kw*(.56,.70,1.2)[c]+k1*(.66,.70,1.04)[c]*.62*(1. if sg>0 else .8)+k2*((.56,.62,1.0)[c]*(1-.55*t)+(.92,.64,.74)[c]*.55*t)*.80
    return o
RG=9.6e12/3.0857e19  # M87 黑洞的引力半径 GM/c²，kpc
class M87:
    def __init__(s,W,H,seed=3):
        s.W,s.H=W,H; s.T=Tex(512,8,8); r=np.random.default_rng(seed); s.st=[(r.uniform(-.5,.5,(1700,2)),np.minimum((r.pareto(1.25,1700)+.15)*.62,14),r.uniform(3300,5200,1700)) for _ in range(12)]; n=5200; R=np.exp(r.normal(np.log(24.),.95,n)); a=r.uniform(0,2*np.pi,n); s.gc=(R*np.cos(a),R*np.sin(a)*.84,np.minimum(np.exp(r.normal(0,1.1,n)),12),r.random(n)<.55); s.c={}; m=700; R2=np.exp(r.normal(np.log(2.6),.75,m)); a=r.uniform(0,2*np.pi,m); s.g2=(R2*np.cos(a),R2*np.sin(a)*.86,np.minimum(np.exp(r.normal(0,1.,m)),9),r.random(m)<.4)
    def hole(s,cw,cx,cy,tm,az):
        """黑洞剪影：热气体的薄光环，朝镜头转来的一侧更亮；其余全暗"""
        W,H=s.W,s.H; m=1 if W<=1000 else 2; X,Y=lens.grid(W//m,H//m,cw/RG,cx/RG,cy/RG); c,z=np.cos(az+np.pi/2-.0),np.sin(az+np.pi/2); u=X*c+Y*z; v=-X*z+Y*c; T=s.T; om=lambda r:r**-1.5
        def tex(r,a): p=a-tm*22.*om(r); l=np.log(r); return np.clip(1+.34*fbm(T,l*1.7,p/(2*np.pi)*2,2.,4,.55,i0=1),.25,2.4)*(r/5.)**-3.*np.exp(-(r/14.)**2)
        rgb,sh,cov=blackhole.image(u.astype(np.float32),v.astype(np.float32),163.,6400.,rin=3.6,rout=34.,tex=tex,bmax=max(cw/RG,30.)*.62+6); l=rgb@C(.3,.55,.15); q=rgb/np.maximum(rgb.max(-1,keepdims=True),1e-9); l=l/s.norm(); wn=np.arctan2(v,u); rr=np.hypot(u,v); l=l*(1+.38*np.cos(wn-2.2)+.16*np.cos(2*wn+.5+tm*.8)*np.exp(-((rr-6.5)/4.)**2)); o=(l**1.25*1.35)[...,None]*(q*.35+.65*C(1.14,.62,.29)); o=cv2.resize(o.astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC).clip(0); b=.55*RG/cw*W; return lens.blur(o,max(b,.6))*.8+lens.blur(o,b*3.2)*.2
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
        b=float(np.clip((lw+.35)/.5,0,1)*np.clip((1.75-lw)/.7,0,1))
        if b>0: x,y,f,blue=s.g2; c=np.where(blue[:,None],C(.90,.92,1.),C(1.1,.80,.50)); lens.stars(o,(x-cx)/px+W/2,H/2-(y-cy)/px,c*(f*.34*b*K*K)[:,None],.62*max(K,.6))
        return o
@njit(parallel=True,fastmath=True)
def m87stars(X,Y):
    h,w=X.shape; o=np.zeros((h,w),np.float32)
    for i in prange(h):
        for j in range(w): r=np.sqrt((X[i,j]*.92)**2+(Y[i,j]*1.08)**2); o[i,j]=1.15/(1+(r/.62)**2)**.60*np.exp(-r/75.)*(1/(1+(r/28.)**2)**.25)
    return o
KZ=np.array([.067,.205,.265,.46,.62,.84,.955,1.10,1.36,1.60,1.95]); KB=np.array([2.6,1.7,.9,1.0,1.25,.95,3.4,2.3,1.5,.40,.20]); KL=np.array([.08,.10,.11,.10,.09,.08,.040,.055,.06,.08,.12]); KO=np.array([0.,.1,-.25,.2,-.15,.25,0.,-.2,.2,-.3,.2])   # HST-1、D、E、F、I、A、B、C、G：离核距离 kpc、亮度、长度比例、横向偏移
@njit(parallel=True,fastmath=True)
def m87jet(X,Y,az,cw,rg,tm):
    """朝镜头而来的喷流，窄而有结：近黑洞处是边缘亮的抛物面；往外两股细丝互相缠绕；HST-1、D、F、A、B、C 一串亮结，A 处有一道横激波，过了 C 折弯、散成烟"""
    h,w=X.shape; o=np.zeros((h,w,3),np.float32); ca,sa=np.cos(az),np.sin(az); px=cw/w
    for i in prange(h):
        for j in range(w):
            u=X[i,j]*ca+Y[i,j]*sa; v=-X[i,j]*sa+Y[i,j]*ca; z=u
            if z<rg*2. or z>4.5: continue
            lz=np.log(z/rg); hr=rg*1.9*(z/rg)**.60+.046*z*(z/(z+.30)); hw=max(hr,px*1.0); th=hr/hw; big=min(max((z-.02)/.10,0.),1.)
            end=max(z-1.40,0.); dv=v-hr*.26*np.sin(lz*2.1+.4)*min(max(lz-8.,0.)/6.,1.)-big*(.006*z*np.sin(z*9.)+.10*end*end*(1.-.35*end)); hw*=1+.55*end; e2=min(end/1.6,1.); q=dv/hw
            if e2>0: wb=_vn(z*2.6,v*2.6,97)-.5; q+=wb*2.2*e2*(1+.5*e2)
            if abs(q)>7.: continue
            n=_fb(lz*7.4-tm*1.6,q*.9,81,5); f=_rg(lz*9.5-tm*1.9+q*.6,q*1.4+n,87,5); g=_rg(z*13.+q*.5,q*1.2+n*.8,91,4) if big>0 else 0.
            m=_vn(lz*1.5-tm*.35,3.,83)**3; lim=np.exp(-((abs(q)-.78)/.26)**2)*.95+np.exp(-q*q*1.1)*.34; near=lim*(.07+.75*max(n+.12,0.)+1.0*f*f*f+.8*m)+.95*_knots(lz*1.443,q*.9,57,2.3,tm*.7)*(.4+.9*f)*min(max(z/(cw*.12)-.15,0.),1.)
            ph=6.0*np.log(z+.10)*2.3+.4; s1=np.exp(-((q-.62*np.sin(ph))/.30)**2)*(.6+.4*np.cos(ph)); s2=np.exp(-((q+.62*np.sin(ph+.5))/.27)**2)*(.6-.4*np.cos(ph+.5)); body=np.exp(-q*q*.85)
            helix=(s1+.8*s2)*(.35+1.2*g*g+.5*max(n,0.))+body*(.10+.35*g*g*g)
            kn=0.
            for k in range(11):
                dz=(z-KZ[k]*(1+.05*(q-KO[k])*(1 if k%2 else -1)))/(KL[k]*KZ[k]+.004); wd=.80 if k in (6,8) else .46; dz=dz/(.62 if dz<0 else 1.35)
                if abs(dz)<4.: kn+=KB[k]*np.exp(-dz*dz-((q-KO[k])/wd)**2)
            far=near*(1-.62*big)+big*(helix*(.40 if z<1.45 else .40*np.exp(-(z-1.45)/.45))+1.7*kn*(.50+.85*g+.5*n)); s=(z/cw*3.2+.04)**-.40*min(z/(cw*.004),1.); s=(s*(1-big)*.62+big*.80)
            on=min(max((lz-2.3)/2.6,0.),1.)**2; I=far*s*on*.62*th; wsp=np.exp(-abs(q)*.80)*.045*s*on*th*min(max((4.5-z)/3.,0.),1.)*(np.exp(-max(z-1.5,0.)/.7)); fx=1. if e2<=0 else max(0.,1-e2*1.15+(_fb(z*2.2+q*.4,v*2.2,99,4))*1.3*e2)*np.exp(-end/.55); I*=fx; wsp*=fx
            for c in range(3): o[i,j,c]=I*(.70,.86,1.22)[c]+wsp*(.6,.7,1.1)[c]
    return o
