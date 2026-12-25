"""TON 618（离轴 6.6 度，183 亿光年）：先是绝对的黑暗，只有黑洞的剪影挡住并扭弯身后的星光；第 2 秒吸积盘由内向外点亮；
退出蓝白到琥珀色的盘，穿过被它吹开的气流，退到直径约 33 万光年的发光气体；随后它的时钟走完 108 亿年，光由内向外熄灭，缩回宇宙网里，只剩一粒暗红的星系。
黑洞按史瓦西度规逐条光线计算（blackhole.py 的测地线表），盘温按标准薄盘，颜色为黑体，含光线弯曲、多普勒增亮和引力红移。质量取 660 亿倍太阳。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, lumen; from shortkit.lens import C, blur; from shortkit.stage import Shot; from shortkit.tix import *; from rnoise import *
from web_core import Web, MPC, S; from closeup import Closeup, defocus, over; from web_ring import put; import blackhole as BH
LOOK={'ton618':[[0.,{'ev':.5,'contrast':1.18,'sat':1.}],[1.6,{'ev':.5,'contrast':1.14,'sat':1.1}],[7.5,{'ev':.5,'contrast':1.14,'sat':1.1}],[9.6,{'ev':.5,'contrast':1.18,'sat':1.}]]}
SIMS={'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
RG=9.75e13; POS=(-796.6*MPC,716.2*MPC); T0=12200.; ROUT=230.; INC=np.radians(75.); TILT=np.radians(-14.); NU=1.1e7   # 引力半径（米）、盘温、盘外缘、倾角、画面里的倾斜、星云的长度单位（引力半径）
RED=34.   # 熄灭以后那粒暗红星系的亮度，universe.py 接着用
@ti.data_oriented
class Hole:
    def __init__(s,W,H):
        s.W,s.H,s.K=W,H,W/1920; a=np.linspace(-1,1,900); bs=np.unique(np.concatenate([np.linspace(.2,4.9,200),5.196+np.sign(a)*np.abs(a)**3*.35,np.geomspace(5.56,320.,1900)])); s.dp=.01; s.nphi=int(3.3*np.pi/s.dp); R=BH.table(bs,s.nphi,s.dp); s.nb=len(bs); s.bs=field(bs); s.R=field(R)
        esc=(R<0).argmax(1)*s.dp; esc[(R<0).max(1)==0]=0.; s.al=field(np.where(esc>0,np.clip(esc-np.pi,0,9.),0.)); T=np.linspace(400,26000,1024); s.lut=field(BH.planck(T)/BH.planck(np.array([9000.]))[0,1],True)
        r=np.random.default_rng(9); n=1500; st=np.zeros((n,n,3),np.float32); k=2600; lens.stars(st,r.uniform(0,n,k),r.uniform(0,n,k),lens.bbody(np.clip(r.lognormal(np.log(5600),.35,k),2800,22000))*np.minimum(r.pareto(1.25,k)*.35+.08,14)[:,None],r.uniform(.75,1.15,k)); s.st=field(st,True); s.ns=n; s.o=ti.Vector.field(4,ti.f32,(H,W)); s.h=ti.Vector.field(4,ti.f32,(H//2,W//2)); s.sky=ti.Vector.field(3,ti.f32,(H,W))
    @ti.func
    def turb(s,r,az,t):
        Om=ti.pow(r,-1.5)*70.; P=1.5; o=0.; lr=ti.log(r)
        for k in ti.static(range(2)):
            u=t/P+.5*k; c=ti.floor(u); f=u-c; a=az-Om*(f-.5)*P; w=1-ti.abs(2*f-1); q=v3(2.6*ti.cos(a),2.6*ti.sin(a),6.5*lr+c*3.7); n=fbm3(q+v3(0.,0.,9.*k),40+k,5,.58); m=ridge3(q*v3(1.7,1.7,2.4)+v3(5.,0.,2.),60+k,3,.5); o+=w*(.62+.85*n+.75*m)
        return ti.max(o,.10)
    @ti.kernel
    def disk(s,width:ti.f32,cx:ti.f32,cy:ti.f32,t:ti.f32,front:ti.f32,nq:ti.i32):
        ci,si=ti.cos(ti.f32(INC)),ti.sin(ti.f32(INC)); ct,st_=ti.cos(ti.f32(TILT)),ti.sin(ti.f32(TILT)); px=width/s.W
        for J,I in s.o:
            acc=v4(0.,0.,0.,0.); skc=v3(0.,0.,0.)
            for q in range(nq*nq):
                X0=(I+(q%nq+.5)/nq-cx)*px; Y0=(cy-J-(q//nq+.5)/nq)*px; X=X0*ct+Y0*st_; Y=-X0*st_+Y0*ct; b=ti.sqrt(X*X+Y*Y)+1e-4; rgb=v3(0.,0.,0.); cov=0.; al=ti.atan2(Y,X); defl=4./b
                if b<s.bs[s.nb-1]:
                    lo,hi=0,s.nb-1
                    while hi-lo>1:
                        md=(lo+hi)//2
                        if s.bs[md]<=b: lo=md
                        else: hi=md
                    fb=(b-s.bs[lo])/(s.bs[lo+1]-s.bs[lo]); defl=mix(s.al[lo],s.al[lo+1],fb); p0=ti.atan2(ci,-si*ti.sin(al))
                    if p0<0: p0+=3.14159265
                    for n in range(2):
                        ph=p0+n*3.14159265; k=ph/s.dp-1; k0=ti.cast(ti.floor(k),ti.i32)
                        if k0<0 or k0>s.nphi-2: continue
                        fk=k-k0; a0,a1,a2,a3=s.R[lo,k0],s.R[lo+1,k0],s.R[lo,k0+1],s.R[lo+1,k0+1]
                        if ti.min(ti.min(a0,a1),ti.min(a2,a3))<=0: continue
                        r=(a0*(1-fb)+a1*fb)*(1-fk)+(a2*(1-fb)+a3*fb)*fk
                        if r<6. or r>ROUT: continue
                        Om=ti.pow(r,-1.5); Lz=b*si*ti.cos(al); g=ti.sqrt(ti.max(1-3/r,1e-3))/(1-Om*Lz); fx=(1-ti.sqrt(6./r))/(r*r*r); f0=(1-ti.sqrt(36./49))/(8.1667**3); Tm=T0*ti.pow(fx/f0,.25)*g; x3=ti.cos(al)*ti.sin(ph); y3=ti.sin(al)*ti.sin(ph); z3=ti.cos(ph); az=ti.atan2(y3*ci-z3*si,x3)
                        m=s.turb(r,az,t); edge=sat((r-6.)/.5)*ti.pow(sat((ROUT-r)/(.55*ROUT)),1.4); fr=front*(1+.10*ti.sin(3*az+r*.05)); on=1-ss(fr*.72,fr*1.02,r); rim=ti.exp(-((r-fr*.90)/(.09*fr+1.))**2)*1.8*ss(ROUT*1.05,ROUT*.6,fr)
                        u=sat((Tm*(1+.10*(m-1)+.35*rim)-400)/25600.)*1022.; iu=ti.cast(u,ti.i32); e=mix(s.lut[iu],s.lut[iu+1],u-iu)*(ti.pow(r/9.,1.25)*ti.pow(m,1.9)*edge*(on+rim*on)); op=sat((ROUT-r)/(.3*ROUT))*.93*ss(0.,.3,on); e*=mix(v3(1.16,.88,.80),v3(.90,.98,1.12),ss(.06,.42,u/1022.)); rgb+=(1-cov)*e; cov=1-(1-cov)*(1-op)
                shd=0.
                if b<5.196: shd=1.
                rs=b-34.*defl; u=(rs*X0/b/150.+.5); v=(rs*Y0/b/150.+.5); u-=ti.floor(u); v-=ti.floor(v); i=ti.cast(u*s.ns,ti.i32)%s.ns; j=ti.cast(v*s.ns,ti.i32)%s.ns; fu,fv=u*s.ns-ti.floor(u*s.ns),v*s.ns-ti.floor(v*s.ns); i1,j1=(i+1)%s.ns,(j+1)%s.ns; sk=(s.st[j,i]*(1-fu)+s.st[j,i1]*fu)*(1-fv)+(s.st[j1,i]*(1-fu)+s.st[j1,i1]*fu)*fv
                acc+=v4(rgb[0],rgb[1],rgb[2],ti.max(cov,shd)); skc+=sk*(1-shd)*(1-cov)
            s.o[J,I]=acc/(nq*nq); s.sky[J,I]=skc/(nq*nq)
    @ti.kernel
    def wind(s,lw:ti.f32,cx:ti.f32,cy:ti.f32,t:ti.f32):
        """被辐射吹开的气流：双锥，形状与尺度无关，所以一路拉远时始终在画面里。lw: log(画面宽/引力半径)"""
        ct,st_=ti.cos(ti.f32(TILT)),ti.sin(ti.f32(TILT))
        for J,I in s.sky:
            X0=(I+.5-cx)/s.W; Y0=(cy-J-.5)/s.W; X=X0*ct+Y0*st_; Y=-X0*st_+Y0*ct; r=ti.sqrt(X*X+Y*Y)+1e-4; L=ti.log(r)+lw; c=ti.abs(Y)/r; sg=1.
            if Y<0: sg=-1.
            cone=ss(.62,.93,c); th=X/r*sg; n=ridge3(v3(th*3.2,L*1.15-t*.9,sg*3.),7,4,.55); m=fbm3(v3(th*5.,L*2.2-t*1.6,sg*5.+2.),19,4,.55); q=ti.max(0.,n*1.3-.32+.35*m); w=ss(5.2,7.5,L)*(1-ss(14.6,16.2,L)); wall=ti.exp(-((c-.72)/.10)**2); I0=(cone*.55+wall*.9)*q*w*(.35+.65*ss(.0,.05,r)); f=.75+.25*sg
            s.sky[J,I]=mix(v3(1.,.62,.46),v3(.50,.70,1.12),ss(.12,.75,q+.45*cone))*I0*f
    @ti.func
    def dens(s,p):
        w=v3(fbm3(p*1.1,201,3),fbm3(p*1.1+v3(5.,2.,1.),211,3),fbm3(p*1.1+v3(1.,7.,3.),221,3)); q=p+w*.62; r=p.norm(); a=ridge3(q*1.25,231,6,.58); b=ridge3(q*3.1+v3(3.,1.,2.),241,6,.60); e=1-ss(.45,1.75,r*(1+.42*fbm3(p*1.4+v3(9.,0.,0.),251,2))); return ti.max(0.,a*1.25+.45*b-.62)*e
    @ti.kernel
    def nebula(s,width:ti.f32,cx:ti.f32,cy:ti.f32,t:ti.f32,L:ti.f32,F:ti.f32,n:ti.i32):
        ct,st_=ti.cos(ti.f32(TILT)),ti.sin(ti.f32(TILT)); px=width/s.W; ax=v3(-st_,ct,.26).normalized()
        for J,I in s.h:
            X=(2*I+1-cx)*px; Y=(cy-2*J-1)*px; c=v3(0.,0.,0.); T=1.; R0=ti.sqrt(X*X+Y*Y)
            if R0<2.1:
                z0=ti.sqrt(4.41-R0*R0)*.72; h=2*z0/n; j=tm.fract(52.9829189*tm.fract(.06711056*I+.00583715*J))
                for k in range(n):
                    p=v3(X,Y,z0-(k+j)*h); d=s.dens(p*1.0+v3(0.,0.,t*.012))
                    if d>.004:
                        r=p.norm(); ca=ti.abs(p.dot(ax))/ti.max(r,1e-3); cone=.22+.95*ss(.50,.88,ca); Li=cone/(.24+r*r*1.5); dead=ss(F-.42,F+.10,r) if F>0 else 1.; u=sat(Li*.55); em=mix(v3(1.05,.46,.34),v3(.36,.70,1.15),ss(.10,.62,u)); em=mix(em,v3(.80,.92,1.14),.7*ss(.9,1.5,Li*.55)); em=mix(v3(.80,.17,.07)*.30,em,dead); c+=T*d*h*em*(Li*L*(.06+.94*dead)+.05); T*=ti.exp(-d*h*.85)
            s.h[J,I]=v4(c[0],c[1],c[2],1-T)
class Ton618(Shot):
    def setup(s):
        s.web=Web(s.ctx,lists=('wide',),flow=True,far=('far0','far1')); s.bh=Hole(s.W,s.H); s.cu=Closeup(size=1.7*NU*RG,width=[(-.6,40*RG),(0,42*RG),(2,52*RG),(3,84*RG),(4.,200*RG),(4.7,900*RG),(5.3,3e4*RG),(5.9,1.6e6*RG),(6.45,1.5e7*RG),(7.,3.4e7*RG),(8.95,4.8e7*RG)],place=[(0,0,0),(9,0,0)],show=(-.02,.0),home=(8.95,10.2),flux=.5,spark=(1.,.36,.17))
        G=lens.deepfield(2600,33,11.,6.2); G[:,2]*=.0068; G[:,6]*=.075; s.G=G; r=np.random.default_rng(77); n=9000; s.hr=np.exp(r.uniform(np.log(3e3),np.log(4e7),n)); a=r.uniform(0,2*np.pi,n); s.hx,s.hy=s.hr*np.cos(a),s.hr*np.sin(a)*.72; s.hc=(lens.bbody(np.clip(r.lognormal(np.log(4600),.28,n),2900,12000))*np.minimum(r.pareto(1.3,n)*.3+.10,6)[:,None]).astype(np.float32); b=s.bh; b.disk(300.,s.W/2,s.H/2,3.,9999.,1); a=b.o.to_numpy()[...,:3].max(-1); s.ex=1.05/np.percentile(a[a>1e-3],97.)
    def main(s,t,w):
        o=s.web.image(w/MPC,flow=(t+13.,.65)) if t<1 else s.web.depth(s.web.map(w/MPC),w/MPC,t-12.); return np.ascontiguousarray(o,np.float32)
    def quasar(s,q,t): # 特写：col 已乘好亮度
        W,H,K=s.W,s.H,s.K; wr=q.width/RG; o=np.zeros((H,W,3),np.float32); cov=np.ones((H,W),np.float32); Lg=S(2.,2.7,t)*(1-S(7.75,9.35,t))
        if wr<6e4:
            fr=6.+30*S(1.96,2.75,t)+max(0.,t-2.35)**1.6*130. if t>1.95 else 0.; s.bh.disk(wr,q.cx,q.cy,t,fr,2 if wr<2500 else 3); d=s.bh.o.to_numpy(); sk=s.bh.sky.to_numpy(); fs=(1-.82*S(2.,3.4,t))*(1-S(200,1500,wr)); c=d[...,:3]*s.ex*(1+.7*np.exp(-max(t-2.,0)/.30)*(t>=1.98)); l=c.max(-1,keepdims=True)+1e-6; c=c*(1.22*(1-np.exp(-l/1.22))/l); o+=c*(1-S(2.5e4,6e4,wr)); o+=sk*(.85*S(-.1,.9,t)*fs)
            g=blur(np.minimum(c,3),14*K)*.10+blur(np.minimum(c,3),60*K)*.075; o+=g; o+=C(.0016,.0019,.0034)*(1-d[...,3:]*.8)
        if wr>1.2e3:
            u=S(np.log(1.2e3),np.log(9e3),np.log(wr)); s.bh.wind(np.log(wr),q.cx,q.cy,t); o+=s.bh.sky.to_numpy()*(.62*u*Lg)
        if 2e3<wr<3e7:
            x,y=s.hx/wr*W+q.cx,q.cy-s.hy/wr*W; m=(x>-3)&(x<W+3)&(y>-3)&(y<H+3); a=S(np.log(2e3),np.log(2e4),np.log(wr))*(1-S(np.log(6e6),np.log(3e7),np.log(wr))); o=np.ascontiguousarray(o,np.float32); d=np.hypot(x[m]-q.cx,y[m]-q.cy)/W; lens.stars(o,x[m],y[m],s.hc[m]*(1.5*a*K*K*lens.sm(.012,.05,d))[:,None],.85*max(K,.55))
        if wr>1.5e6:
            u=S(np.log(1.5e6),np.log(1.1e7),np.log(wr)); far=q.u>.0 and wr>8.2e7; ww=8.2e7 if far else wr; cx,cy=(W/2,H/2) if far else (q.cx,q.cy); f=-1. if t<7.75 else .02+2.0*S(7.75,9.3,t); L=.85+.75*np.exp(-((t-7.)/.55)**2); s.bh.nebula(ww/NU,cx,cy,t,L*1.75,f,26 if W<1300 else 40); fg=.45+.55*S(np.log(8e6),np.log(2.6e7),np.log(wr)); a=cv2.resize(cv2.GaussianBlur(s.bh.h.to_numpy(),(0,0),.8),(W,H),interpolation=cv2.INTER_CUBIC); n=a[...,:3]*fg; g=np.zeros_like(o); lens.galaxies(g,s.G,ww/NU/W,(W/2-cx)*ww/NU/W,(cy-H/2)*ww/NU/W); n=n+g*(1-a[...,3:]*.75)+C(.0020,.0026,.0060); X,Y=lens.grid(W,H,ww/NU); X-=(cx-W/2)*ww/NU/W; Y+=(cy-H/2)*ww/NU/W; R=np.hypot(X,Y); h=np.exp(-7.67*((R/.17+.002)**.25-1)); n=n+(h*.035)[...,None]*(C(1.,.62,.38)*Lg*1.6+C(1.,.36,.18)*(1-Lg))
            k=S(0,.10,q.u); cv=1-lens.sm(2.3-1.1*k,3.2-1.2*k,R); cv=cv if q.u>0 else np.ones_like(cv); n=n*cv[...,None]
            if far: n,cv=put(n,ww/wr,q.cx,q.cy,W,H),put(cv,ww/wr,q.cx,q.cy,W,H)
            o=o*(1-u)+n*u+(o*u if u<1 else 0); cov=cv*(1-S(.10,.50,q.u)) if q.u>0 else cov
        if wr>1.5e4: # 盘小于几个像素以后，它就是一颗类星体
            k=S(np.log(1.5e4),np.log(8e4),np.log(wr))*Lg*(1-S(.2,.75,q.u)); A=k*(1+.8*np.exp(-((t-7.)/.5)**2)); c=C(.86,.93,1.12)*A
            if k>1e-3: o=np.ascontiguousarray(o,np.float32); lens.stars(o,[q.cx],[q.cy],[c*260*K*K],1.5*K); lens.stars(o,[q.cx],[q.cy],[c*520*K*K],7*K); lens.stars(o,[q.cx],[q.cy],[c*3600*K*K],52*K); lens.spikes(o,[q.cx],[q.cy],[c*7.],[19*K],s=.95*max(K,.7),rot=0.)
        return o,cov
    def shoot(s,t):
        f=s.ctx.film; T=s.shot['t0']+t; w=f.width(T); d=.25/s.ctx.fps; K=s.K; q=s.cu.at(t,w,POS,s.W,s.H,s.ctx.fps); z=np.zeros((s.H,s.W,3),np.float32)
        if t<.30: z=lens.zoomblur(s.main(t,w),f.width(T+d)/f.width(T-d))*(1-S(0.,.28,t))
        if t>8.4:
            z=s.main(t,w)
            if t>=9.7: x,y=POS[0]/w*s.W+s.W/2,s.H/2-POS[1]/w*s.W; c=C(1.,.30,.12)*RED*(1+.8*np.exp(-max(t-10.1,0)/.35))*S(9.7,10.1,t)*max(K,.5)**2; lens.stars(z,[x],[y],[c],.8*max(K,.55)); lens.stars(z,[x],[y],[c*.55],3.2*K)
            z=lens.zoomblur(z,f.width(T+d)/f.width(T-d))
        if q and not q.done:
            q.shut=.45; col,cov=s.quasar(q,t); fo=q.focus if q.u>0 else 1.; z=defocus(z,7*K*fo,1-.5*fo) if t>8.4 else z; a=1. if t>.3 else S(0.,.28,t); q.alpha=1.; q.disc=1. if q.u<=0 else q.disc; m,o=over(z,q,col,cov*(1. if t>.3 else 0.),K,gain=.0 if q.u<.5 else 1.); z=m+o*a
            if q.u>.08: b=S(.08,.35,q.u)*(.45+.55*S(1.,6.,q.radius))*(1-S(9.9,10.15,t))*max(K,.5)**2; c=C(1.,.36,.17)*RED*b; z=np.ascontiguousarray(z,np.float32); lens.stars(z,[q.cx],[q.cy],[c],.8*max(K,.55)); lens.stars(z,[q.cx],[q.cy],[c*.55],3.2*K)   # 归途中类星体始终是一粒红光
        return z.astype(np.float32)
    def frame(s,t,w): return s.main(t,w)
make=Ton618
