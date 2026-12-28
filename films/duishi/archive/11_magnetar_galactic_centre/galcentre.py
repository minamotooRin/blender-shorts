"""磁星与银心。
磁星 SGR 1935+2154：星壳被内部磁场撕裂，十分之一秒的闪光；随后光在星际尘埃上散射，一圈圈光环越走越慢、越张越大，照出尘埃的纹理。
银心：恒星绕着看不见的人马座 A* 疾驰。轨道根数取自 GRAVITY 与凯克望远镜的公开结果（S2、S1、S4714、S62、S55、S38 等），按开普勒方程求解。
闪光特写接近实时，银心特写 1 秒约 3 年。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.lens import C, bbody; from shortkit.stage import Shot
from scipy.interpolate import PchipInterpolator
from shortkit.tix import *; from rnoise import *
from neb_disc import Disc, starfield, POS, LY; from neb_compact import Neutron, Quake, Loops, to_star; from closeup import Closeup, defocus, motion
LOOK={'magnetar_centre':{'ev':.35,'contrast':1.12,'sat':1.06}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'}}
sm=lambda a,b,x:float(lens.sm(a,b,x)); BASE=C(.0024,.0031,.0050)
MAX=(.28,.90,.33); FLASH=2.2; RINGS=(2.65,3.2,3.85,4.6)
# 恒星: a(角秒) e i Ω ω(度) 近心时刻(年) 周期(年) 色温 亮度
ORB=[('S2',.1255,.884,134.6,228.2,66.3,2018.38,16.05,25000,1.6),('S1',.595,.556,119.1,342.,122.3,2001.8,166.,26000,1.3),('S4714',.102,.985,127.7,129.3,357.3,2017.3,12.0,14000,.6),('S62',.0905,.976,72.8,122.6,42.6,2003.3,9.9,14000,.6),('S55',.1078,.721,150.1,325.5,331.5,2009.3,12.8,20000,.7),('S38',.1416,.820,171.1,101.1,17.99,2003.2,19.2,20000,.8),('S13',.264,.425,24.7,74.5,245.2,2004.9,49.,22000,.9),('S14',.286,.976,100.6,226.4,334.6,2000.1,55.3,22000,.9),('S8',.405,.803,74.4,315.4,346.7,1983.6,92.9,26000,1.2),('S12',.299,.888,33.6,230.1,317.9,1995.6,58.9,23000,1.),('S9',.273,.644,82.4,156.6,150.6,1976.7,51.3,23000,1.),('S17',.356,.397,96.8,191.6,326.,1991.2,76.6,4200,1.1),('S21',.219,.764,58.8,259.6,166.4,2027.4,37.,4400,1.),('S24',.944,.897,103.7,7.9,290.,2024.5,331.,4300,1.2),('S4716',.0489,.756,161.2,151.5,.07,2017.4,4.0,14000,.45),('S29',.428,.969,105.8,161.9,346.5,2021.4,101.,22000,1.)]
AS=.1309  # 1 角秒在 8.28 千秒差距处对应的光年数
def orbit(o,yr):
    _,a,e,i,O,w,t0,P,_,_=o; i,O,w=np.radians([i,O,w]); M=2*np.pi*((yr-t0)/P%1.); E=M+e*np.sin(M)
    for _ in range(30): E-=(E-e*np.sin(E)-M)/(1-e*np.cos(E))
    X,Y=a*(np.cos(E)-e),a*np.sqrt(1-e*e)*np.sin(E); dn=(np.cos(O)*np.cos(w)-np.sin(O)*np.sin(w)*np.cos(i))*X+(-np.cos(O)*np.sin(w)-np.sin(O)*np.cos(w)*np.cos(i))*Y; de=(np.sin(O)*np.cos(w)+np.cos(O)*np.sin(w)*np.cos(i))*X+(-np.sin(O)*np.sin(w)+np.cos(O)*np.cos(w)*np.cos(i))*Y; dz=np.sin(i)*(np.sin(w)*X+np.cos(w)*Y); return de*AS,dn*AS,dz*AS
def view(p): # 由地球看到的方位（东、北、远离地球）换到镜头画面（右、上）
    ra,de=np.radians(266.417),np.radians(-29.008); N=np.array([-np.sin(de)*np.cos(ra),-np.sin(de)*np.sin(ra),np.cos(de)]); E=np.array([-np.sin(ra),np.cos(ra),0]); S=np.array([np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)]); e0,n0=FR; v=p[0]*E+p[1]*N+p[2]*S; return v@e0,v@n0
def _frame(): # 与 solar_ephemeris 的 e0、n0 相同（赤经 192.82°，赤纬 27.2° 为朝镜头方向，天北在上）
    r,d=np.radians(192.823),np.radians(27.05); c=np.array([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)]); n=np.array([0,0,1.])-c*np.sin(d); n/=np.linalg.norm(n); return np.cross(n,c),n
FR=_frame()
@ti.data_oriented
class Echo:
    """尘埃散射光环：只有光走到的那一层壳才亮，亮度就是那里的尘埃密度"""
    def __init__(s,W,H): s.W,s.H=W,H; s.im=ti.Vector.field(3,ti.f32,(H,W)); s.rg=ti.Vector.field(3,ti.f32,4)
    @ti.kernel
    def _d(s,fw:ti.f32,cx:ti.f32,cy:ti.f32,T:ti.f32):
        px=fw/s.W
        for y,x in s.im:
            P=v2((x+.5-cx)*px,(cy-y-.5)*px); r=P.norm(); C=v3(0.,0.,0.); w=v2(fbm2l(P*.030,301,px*.03,5,.55),fbm2l(P*.030+v2(4.,2.),303,px*.03,5,.55)); d0=.5+.5*fbm2l(P*.022+w*.6,305,px*.022,6,.55); f0=ridge2(P*.05+w*1.2,307,7,.57); C+=v3(.040,.025,.019)*ss(.45,1.,d0)*(.3+1.2*f0*f0)
            for i in range(4): # 每一层尘埃一个正圆：光程只差在距离上，所以圆环本身没有起伏，起伏全在尘埃的疏密
                R=s.rg[i][0]; I=s.rg[i][1]; de=s.rg[i][2]
                if I>1e-4:
                    k=(r-R)/de
                    if ti.abs(k)<7.:
                        q=P+v2(i*31.,i*17.); u=v2(fbm2l(q*.05,311+i,px*.05,5,.55),fbm2l(q*.05+v2(3.,8.),321+i,px*.05,5,.55)); dn=.16+1.15*ss(-.55,.80,fbm2l(q*.036+u*.4,341+i,px*.036,4,.48))*(.60+.70*ridge2(q*.075+u*.7,331+i,3,.48)); pf=ti.exp(-k*k)+.16*ti.exp(-ti.abs(k+.6)/1.9)
                        C+=mix(v3(1.02,.84,.66),v3(.70,.87,1.10),sat(.5+k*.35+(i%2-.5)*.5))*(pf*I*dn)
            s.im[y,x]=C
    def draw(s,fw,cx,cy,T,rg): a=np.zeros((4,3),np.float32); a[:len(rg)]=np.asarray(rg,np.float32).reshape(-1,3); s.rg.from_numpy(a); s._d(fw,cx,cy,T); return s.im.to_numpy()
class GalCentre(Shot):
    def setup(s):
        lumen.init(); s.d=Disc(s.ctx); s.ns=Neutron(s.W,s.H); s.ec=Echo(s.W,s.H); s.lp=Loops(.62); n0=np.array([-.20,.34,0.]); n0[2]=np.sqrt(1-n0@n0); s.qk=Quake(to_star(n0,.35*FLASH+.6,MAX)); s.nw=PchipInterpolator([-.6,2.2,2.33,2.6,2.8],np.log([47.,40.,120.,1e5,1e8]))
        s.mg=Closeup(size=40*LY,width=[(2.25,.8*LY),(2.62,58*LY),(4.75,150*LY)],place=[(2.2,0.,0.),(4.75,0.,0.)],show=(-.8,-.5),home=(4.70,5.35),flux=1.2,spark=(.8,.9,1.1),path=4.)
        s.gc=Closeup(size=.12*LY,width=[(4.5,.062*LY),(6.5,.155*LY)],place=[(4.5,0.,0.),(6.5,0.,0.)],show=(4.62,4.98),home=(6.5,7.75),flux=2.,spark=(1.,.9,.72),path=2.)
        r=np.random.default_rng(8); n=5200; a=.012*np.exp(r.normal(1.75,.95,n)); c=r.uniform(-1,1,n); ph=r.uniform(0,2*np.pi,n); q=np.sqrt(1-c*c); X=np.stack([q*np.cos(ph)*a,q*np.sin(ph)*a],-1); s.cx=X; s.cz=c*a; yo=(r.random(n)<.16)&(a<.09); T=np.where(yo,r.uniform(15000,30000,n),r.uniform(3300,5200,n)); s.cc=bbody(T)*.8+.2; s.cf=np.minimum(r.pareto(1.30,n)*.26+.07,11.)*np.where(yo,1.5,1.)*np.clip(a/.045,.18,1.); v=1.5*np.sqrt(4.3e6*4.49e-15*0+1)*.00105/np.sqrt(np.maximum(a,.01)/.05); th=r.uniform(0,2*np.pi,n); s.cv=np.stack([np.cos(th)*v,np.sin(th)*v],-1)
    def magnetar(s,q,t,T):
        W,H,K=s.W,s.H,s.K; fw=q.width/LY; o=np.zeros((H,W,3),np.float32)+BASE; dt=t-FLASH; far=sm(2.40,2.62,t)
        if far>0:
            rg=[]
            for i,b in enumerate(RINGS):
                a=t-b
                if a>-.02: R=(4.+(24.+13*i)*(1-np.exp(-max(a,0.)/(.60+.34*i)))+1.6*max(a,0.))*(1+.08*i); rg.append((R,1.15*sm(-.02,.06,a)*np.exp(-max(a,0)/(1.05+.35*i)),.40+.0165*R))
            o+=s.ec.draw(fw,q.cx,q.cy,t,rg)*far*(1-.3*sm(0,1,q.u)); o=motion(o,q); o+=s.sky(fw,51,1.45*(1-sm(0,.35,q.u)),cx=(W/2-q.cx)/W*fw,cy=(q.cy-H/2)/W*fw)*far
            c=C(.75,.88,1.15)*(1+2.2*np.exp(-max(dt,0)/.5)); lens.stars(o,[q.cx],[q.cy],[c*60*K*K*far],1.0*max(K,.6)); lens.stars(o,[q.cx],[q.cy],[c*70*K*K*far],6*K); lens.spikes(o,[q.cx],[q.cy],[c*.42*far*(1-sm(0,.5,q.u))+1e-6],W*.013,.8*max(K,.6))
        if t<2.8:
            nw=float(np.exp(s.nw(np.clip(t,-.6,2.8)))); pr=nw/W/14.; g=sm(1.62,2.24,t)**2*(1 if dt<0 else np.exp(-dt/.25)); sf=1-sm(2.36,2.6,t)
            if 1/pr>.6 and sf>0:
                ph=.35*t+.6; R=1/pr; c0=W/2+.05*W,H/2+.03*W; im,cv=s.ns.draw(pr,*c0,ph,0.,MAX,tilt=.62,lo=.030,hi=.42,spot=.42,wd=.030,limb=-.72,gran=.30,pw=2.6,T=t,nr=1)
                x,y,f=s.lp.points(ph,MAX,t); lens.stars(im,c0[0]+x*R,c0[1]-y*R,C(.50,.68,.95)*(f*R*.20*K*sf*(1+1.2*g))[:,None],1.1*max(K,.6)); lens.stars(im,c0[0]+x*R,c0[1]-y*R,C(.40,.60,.95)*(f*R*.75*K*sf*(1+1.5*g))[:,None],8*K)
                if g>.004: x,y,f=s.qk.points(ph,MAX,g); lens.stars(im,c0[0]+x*R,c0[1]-y*R,C(1.,1.04,1.10)*(f*R*.0025*K*g**.5)[:,None],.62*max(K,.6)); lens.stars(im,c0[0]+x*R,c0[1]-y*R,C(.60,.80,1.15)*(f*R*.0050*K*g)[:,None],6*K)
                n2=float(np.exp(s.nw(np.clip(t+.25/s.ctx.fps,-.6,2.8)))/nw)**2; x=lens.zoomblur(np.dstack([im,cv]),n2); o=o*(1-x[...,3:]*sf)+x[...,:3]*sf
                if t<2.4: o+=s.sky(1.,53,.9,dens=5)*(1-cv[...,None])*(1-far)
        fl=(1. if 0<=dt+.5/s.ctx.fps<1./s.ctx.fps+1e-9 or dt>=0 else 0.)*np.exp(-max(dt,0)/.075)
        if fl>.002:
            X,Y=lens.grid(W,H,1.); r=np.hypot(X,Y); o=o*(1-min(fl,.85))+(C(.80,.92,1.12)*fl*3.4)*(.55+.9*np.exp(-r/.22))[...,None]
        X,Y=lens.grid(W,H,fw,(W/2-q.cx)/W*fw,(q.cy-H/2)/W*fw); return o,1-lens.sm(.8,1.15,np.hypot(X,Y)/62.) if q.u>0 else np.ones((H,W),np.float32)
    def centre(s,q,t,T):
        W,H,K=s.W,s.H,s.K; fw=q.width/LY; o=np.zeros((H,W,3),np.float32); u=W/fw; yr=2027.28+3.*(t-5.6); X=(s.cx[:,0]+s.cv[:,0]*(yr-2027.28)*.35)*u+q.cx; Y=q.cy-(s.cx[:,1]+s.cv[:,1]*(yr-2027.28)*.35)*u; far=sm(.05,.6,q.u)
        # 微弱的引力透镜：背后的恒星被推离中心一点
        dx,dy=X-q.cx,Y-q.cy; r=np.hypot(dx,dy)+1e-3; re=.0016*u*np.sqrt(np.clip(-s.cz,0,.3)/.05); r2=.5*(r+np.sqrt(r*r+4*re*re)); X,Y=q.cx+dx/r*r2,q.cy+dy/r*r2; f=s.cf*(fw/.10)**-.35
        lens.stars(o,X,Y,s.cc*(f*17*K*K)[:,None],.72*max(K,.6)); b=f>.9; lens.stars(o,X[b],Y[b],s.cc[b]*(f[b]*13*K*K)[:,None],np.clip(2.4*K*f[b]**.2,.8,6*K)); lens.stars(o,X[b],Y[b],s.cc[b]*(f[b]*9*K*K)[:,None],np.clip(8*K*f[b]**.2,1.5,20*K)); i=np.argsort(-f*((X>0)&(X<W)&(Y>0)&(Y<H)))[:9]; lens.spikes(o,X[i],Y[i],s.cc[i]*(f[i]*.085)[:,None],np.clip(W*.0065*np.sqrt(f[i]/4),2,W*.022),.8*max(K,.6))
        g=lens.grid(W,H,fw,(W/2-q.cx)/W*fw,(q.cy-H/2)/W*fw); R=np.hypot(*g); o+=C(.28,.205,.130)*(.12/(1+(R/.030)**2)**.85)[...,None]*(1-.35*far); o+=C(.007,.0055,.0042)
        m=int(max(9,14*K))
        for S in ORB: # 快门打开的时间里走过的一小段轨道
            c=bbody(np.array([float(S[8])]))[0]*.8+.2; P=np.array([view(orbit(S,yr+3.*(k/(m-1)-.5)/s.ctx.fps*2.6)) for k in range(m)]); x,y=P[:,0]*u+q.cx,q.cy-P[:,1]*u; I=S[9]*K*K*(fw/.10)**-.3; lens.stars(o,x,y,np.tile(c*I*210/m,(m,1)),.95*max(K,.6)); lens.stars(o,x,y,np.tile(c*I*150/m,(m,1)),4.2*K); lens.stars(o,x[m//2:m//2+1],y[m//2:m//2+1],[c*I*150],11*K); lens.spikes(o,x[m//2:m//2+1],y[m//2:m//2+1],[c*.62*S[9]*(1-far)+1e-6],W*.0095*S[9]**.5,.75*max(K,.6))
        o=motion(o+BASE,q); return o,1-lens.sm(.55,1.05,R/.17) if q.u>0 else np.ones((H,W),np.float32)
    def sky(s,fw,seed,gain,tr=None,**k): 
        e=dict(K=s.K,dens=7,front=.5,smax=.7); e.update(k); return starfield(np.zeros((s.H,s.W,3),np.float32),fw,tr,seed=seed,gain=gain,**e)
    def frame(s,t,w):
        T=s.shot['t0']+t; W,H=s.W,s.H; p,g=POS['magnetar'],POS['sgrA']; q=s.mg.at(t,w,(p[0]*LY,p[1]*LY),W,H,s.ctx.fps); c=s.gc.at(t,w,(g[0]*LY,g[1]*LY),W,H,s.ctx.fps); need=q.u>0 and (c is None or c.alpha<1 or c.u>0); m=s.d.draw(w,T) if need else np.zeros((H,W,3),np.float32)
        def lay(m,q,fn,lim):
            a=q.alpha*(1-sm(.80,1.,q.u)); q.shut=.45; col,mk=fn(q,t,T); m=defocus(m,6*s.K*q.focus,1-.4*q.focus) if q.u>0 or q.alpha<1 else m; k=sm(.02,.35,q.u); cov=(mk*a*(1-k))[...,None]; return m*(1-cov)+col*cov+np.maximum(col-BASE,0)*(mk*a*k)[...,None]
        if not q.done and (c is None or c.alpha<1): m=lay(m,q,s.magnetar,1.)
        if q.done or q.u>.8: x,y=p[0]*LY/w*W+W/2,H/2-p[1]*LY/w*W; lens.stars(m,[x],[y],[C(.8,.9,1.1)*16*s.K**2*sm(.8,1.,q.u)],1.1*max(s.K,.6))
        if c is not None and not c.done: m=lay(m,c,s.centre,1.)
        return m
make=GalCentre
