"""本星系群的几个成员：仙女座星系、三角座星系、大小麦哲伦云与气体长流。各自按真实的距离、朝向和投影位置放置。
镜头在北银极方向，看仙女座的倾角是 49 度（从地球看是 77 度），所以比地球上熟悉的样子更正。"""
import numpy as np, cv2
from numba import njit, prange
from gal_field import _vn, _fb, C
@njit(fastmath=True,cache=True)
def _rg(x,y,s,n): # 脊线
    r=0.; a=1.; t=0.; w=1.
    for k in range(n): v=1-abs(2*_vn(x,y,s+k*13)-1)*1.5; v=max(v,0.); v*=v; r+=a*w*v; w=min(v*1.8,1.); t+=a; a*=.55; x,y=(x*.8-y*.6)*2.05+5.1,(x*.6+y*.8)*2.05+1.7
    return r/t
@njit(parallel=True,fastmath=True,cache=True)
def andromeda(X,Y,px,rot,ci=.66,az=.017,R0=5.8,seed=5,ring=1.):
    """X,Y 单位 kpc，以星系中心为原点；px 每 kpc 像素数；ci 倾角余弦；az 短轴方位。返回 线性光与遮挡率"""
    h,w=X.shape; o=np.zeros((h,w,4),np.float32); ca,sa=np.cos(az),np.sin(az); det=min(px/26.,1.); cr,sr=np.cos(rot),np.sin(rot)
    for i in prange(h):
        for j in range(w):
            a=X[i,j]*ca+Y[i,j]*sa; b=-X[i,j]*sa+Y[i,j]*ca; u=a/ci; r=np.sqrt(u*u+b*b)+.02
            if r>34.: continue
            th=np.arctan2(b,u); lr=np.log(r); wx=_fb(u*.16+3,b*.16,seed,3); wy=_fb(u*.5+9,b*.5+4,seed+5,3); lw=lr+.075*wx+.028*wy; t2=th+rot
            ph=2*t2+7.6*lw; a1=np.exp(2.6*(np.cos(ph)-1)); a2=np.exp(3.6*(np.cos(ph*1.5+1.1+1.3*wx)-1)); rr=np.exp(lw); rg=np.exp(-((rr-10.4)/1.15)**2)+.62*np.exp(-((rr-14.6)/1.2)**2)+.50*np.exp(-((rr-5.7)/.62)**2)+.30*np.exp(-((rr-18.8)/1.4)**2)
            U=u*cr-b*sr; V=u*sr+b*cr; s1=0.; s2=0.; wb=max((abs(th)-2.74)/.80,0.)   # 在 ±π 处把两份噪声交叠，接缝看不见
            for k in range(2):
                wk=1-wb if k==0 else wb
                if wk<=0: continue
                tk=t2-(0. if k==0 else (6.2831853 if th>0 else -6.2831853)); x_=7.*(tk*.970+lw*.243)+.9*wy; y_=7.*(lw*.970-tk*.243)+.6*wx; s1+=wk*_rg(x_*1.05,y_*2.0,seed+20,5); s2+=wk*_rg(x_*2.9+4,y_*4.6,seed+40,4)
            i1=_rg(U*.42+wy,V*.42+1.3*wx,seed+27,6); s1=.45*s1+.70*i1; s2=.5*s2+.6*_rg(U*1.5+wx*2,V*1.5,seed+47,4); cl=_fb(U*.80+wy,V*.80,seed+60,6)*1.08; c2=_fb(U*3.1,V*3.1+3,seed+80,3)
            gas=(ring*rg*.95+.55*a1+.35*a2)*np.exp(-max(rr-9.,0.)/7.)*min(rr/3.2,1.)**1.5; side=1.+.38*np.tanh(-a/2.5)*np.exp(-r/9.)
            tau=gas*(.10+1.5*s1**1.5+.9*s2**2)*(1.+.8*max(c2,-.6))*1.75*side+.25*np.exp(-r/2.2)*s1
            old=.78*np.exp(-r/R0)*(1+.10*(a1-.4)+.05*_fb(u*5.,b*5.,seed+99,2)*det); q=np.sqrt((a/.80)**2+b*b+.010); bul=1.15*np.exp(-2.55*(q/1.05)**.42)*9.
            yb=gas*max(.34+1.25*cl,0.)**2.1*np.exp(-r/16.)*.85; hii=gas*max(c2-.20,0.)*max(cl+.2,0.)*3.*np.exp(-r/15.); ed=min((34.-r)/9.,1.); halo=.018*np.exp(-r/11.)
            e=(np.exp(-.60*tau),np.exp(-1.0*tau),np.exp(-1.62*tau)); f=.10
            for c in range(3): o[i,j,c]=ed*(((old+halo)*(1.02,.86,.70)[c]+bul*(1.06,.80,.50)[c])*(f+(1-f)*e[c])+yb*(.42,.66,1.22)[c]*(.25+.75*e[c])+hii*(1.15,.34,.58)[c]*.6)
            o[i,j,3]=min(1-np.exp(-tau*.6-old*2.5-bul),1.)*ed
    return o
@njit(parallel=True,fastmath=True,cache=True)
def cloud(X,Y,R,bar,ci,az,seed,sfr):
    """麦哲伦云一类：偏心的棒、零散的恒星形成区、边缘不规整"""
    h,w=X.shape; o=np.zeros((h,w,4),np.float32); ca,sa=np.cos(az),np.sin(az); cb,sb=np.cos(bar),np.sin(bar)
    for i in prange(h):
        for j in range(w):
            a=(X[i,j]*ca+Y[i,j]*sa)/ci/R; b=(-X[i,j]*sa+Y[i,j]*ca)/R; r=np.sqrt(a*a+b*b)
            if r>4.2: continue
            n1=_fb(a*1.1+3,b*1.1,seed,4); n2=_fb(a*3.3,b*3.3+2,seed+9,5); n3=_fb(a*9.,b*9.+5,seed+21,3); u=a*cb+b*sb; v=-a*sb+b*cb; br=np.exp(-((u-.1)/.75)**2-(v/.20)**2)
            d=np.exp(-r*1.15*(1+.35*n1)); arm=np.exp(-((r-1.25-.35*np.sin(np.arctan2(b,a)+.8))/.22)**2)*max(np.cos((np.arctan2(b,a)-1.2)*.5),0.); y=max(.25+1.35*n2+.5*n1,0.)**2*(d+.5*arm); hi=max(n2+.35*n3-.33,0.)*4.*(d+.6*arm)*sfr; dor=np.exp(-((a-.62)**2+(b-.38)**2)/.0085)*sfr*2.6; tau=max(_rg(a*3.,b*3.,seed+31,4)-.45,0.)*2.6*d; e=np.exp(-tau); g=min((4.2-r)/1.6,1.)
            for c in range(3): o[i,j,c]=g*((d*.42*(1+.5*n1)+br*.60)*(1.,.88,.76)[c]+y*.62*(.50,.74,1.16)[c]+(hi*.55+dor)*(1.2,.42,.62)[c])*(1-(1-e)*(.6,.85,1.)[c])
            o[i,j,3]=0.
    return o
@njit(parallel=True,fastmath=True,cache=True)
def stream(X,Y,P,wd,am,seed,drift):
    """沿曲线 P 展开的气体长流：若干股细丝互相缠绕，越往尾端越宽越淡"""
    h,w=X.shape; o=np.zeros((h,w),np.float32); n=len(P); s=np.zeros(n)
    for k in range(1,n): s[k]=s[k-1]+np.hypot(P[k,0]-P[k-1,0],P[k,1]-P[k-1,1])
    for i in prange(h):
        for j in range(w):
            x=X[i,j]; y=Y[i,j]; best=1e18; bs=0.; bd=0.; bk=0
            for k in range(n-1):
                ax=P[k,0]; ay=P[k,1]; ex=P[k+1,0]-ax; ey=P[k+1,1]-ay; l2=ex*ex+ey*ey+1e-9; q=min(max(((x-ax)*ex+(y-ay)*ey)/l2,0.),1.); dx=x-ax-q*ex; dy=y-ay-q*ey; d2=dx*dx+dy*dy; wk=wd[k]+(wd[k+1]-wd[k])*q; m=d2/(wk*wk)
                if m<best: best=m; bs=s[k]+q*np.sqrt(l2); bd=(ex*(y-ay)-ey*(x-ax))/np.sqrt(l2)/wk; bk=k
            if best>9.: continue
            a=bs*.085-drift; n1=_fb(a*.9,bd*.9,seed,4); n2=_fb(a*2.6+bd*.3,bd*2.2,seed+7,5); b=bd+.75*n1+.25*n2; f=0.
            for k in range(3): c=.62*np.sin(a*(.55+.17*k)+2.1*k)+.25*n1; f+=np.exp(-((b-c)/(.17+.05*k))**2)*(.65+.9*n2)
            fil=_rg(a*3.1,b*3.4,seed+19,5); q=(am[bk]+(am[min(bk+1,n-1)]-am[bk])*.5)*np.exp(-b*b*.9); o[i,j]=max(q*(max(f,0.)*(.35+1.1*fil)+.10*max(.6+n2,0.)),0.)
    return o
