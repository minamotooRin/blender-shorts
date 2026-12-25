"""太阳系区间：月球、金星与水星、太阳、火星与小行星带、木星、土星、天王星与海王星、柯伊伯带、日球层。
主曝光（solar_main.py）按真实比例缓缓拉远；每颗行星另用更长的焦距再曝光一次，然后缩成一粒光，落在它当天的真实位置（closeup.py）。
位置、相位、自转轴、光环开口都来自星历表（sims/solar_table.py），表面用探测器影像和高程（tools/fetch_maps.py）。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.lens import C; from shortkit.stage import Shot; from shortkit.tix import *
from types import SimpleNamespace
from closeup import Closeup, defocus, motion, over, spark; from solar_main import SolarMain, AU, sm; from globes import *; from worlds import *
LOOK={'moon':{'ev':.3,'contrast':1.10,'sat':1.05},'venus_mercury':{'ev':.3,'contrast':1.10,'sat':1.05},'sun':{'ev':.3,'contrast':1.10,'sat':1.05},'mars_belt':{'ev':.3,'contrast':1.10,'sat':1.05},'jupiter':{'ev':.3,'contrast':1.10,'sat':1.05},'saturn':{'ev':.3,'contrast':1.10,'sat':1.05},'uranus_neptune':{'ev':.3,'contrast':1.10,'sat':1.05},'kuiper':{'ev':.3,'contrast':1.10,'sat':1.05},'heliosphere':{'ev':.3,'contrast':1.10,'sat':1.05}}
SIMS={'solar_table':{'script':'sims/solar_table.py','args':['{cache}/solar_table.npz'],'makes':'solar_table.npz'},'earth_sprite':{'script':'sims/earth_sprite.py','args':['{cache}/earth_sprite.npz'],'makes':'earth_sprite.npz','deps':['shots/s22_earth.py']},'solar_maps':{'script':'sims/solar_maps.py','args':['{cache}'],'makes':'solar_maps/ok','needs':['planet_maps']},'planet_maps':{'script':'tools/fetch_maps.py','args':[],'makes':'maps/ok'},'jupiter_clouds':{'script':'sims/jupiter_flow.py','args':['{cache}/jupiter_clouds.npy','4096'],'makes':'jupiter_clouds.npy'}}
R_={'moon':1.7374e6,'mercury':2.4397e6,'venus':6.0518e6,'mars':3.3895e6,'jupiter':7.1492e7,'saturn':6.0268e7,'uranus':2.5559e7,'neptune':2.4764e7,'pluto':1.1883e6,'charon':6.06e5,'sun':6.957e8}
unit=lambda v:np.asarray(v,float)/np.linalg.norm(v)
class Planets(Shot):
    def setup(s):
        lumen.init(); s.m=SolarMain(s.ctx); s.dir=s.ctx.cache/'solar_maps'; s.ss=2; s.key=s.shot['key']; getattr(s,'set_'+s.key)()
    def map(s,n,scale=1/255.,off=0.): return Mip(np.load(s.dir/(n+'.npy')),scale,off)
    def frame(s,t,w):
        T=s.shot['t0']+t; m=s.m.draw(T,w,sun=sm(197.45,197.9,T)); e=getattr(s,'main_'+s.key,None); m=e(t,T,w,m) if e else m; f=s.ctx.film; d=.25/s.ctx.fps
        if s.key in ('jupiter','saturn','uranus_neptune'): # 行星特写时压暗主曝光里的小行星带，免得像行星自己的环
            q=s.at(getattr(s,'c',None) or s.cu,t,w,(0,0)); m=m*(1-.80*(q.focus if q else 0))
        m=lens.zoomblur(m,f.width(T+d)/f.width(T-d)); s.bd=s.m.backdrop(w); o=getattr(s,'do_'+s.key)(t,T,w,m)   # 只有真实比例的主曝光参与变焦模糊；背景星在无穷远，始终合焦，单独一层，只被天体挡住
        return np.zeros_like(m),(o[0]+o[1] if isinstance(o,tuple) else o)+(s.bd if s.bd is not None else 0)
    def dirs(s,n,T,frm='sun'): d=s.m.day(T); p=s.m.helio(n,d); return unit(-p)
    def comp(s,main,q,col,cov,gain=1.): return over(main,q,col,cov,s.K,gain)
    def fps(s): return s.ctx.fps
    def at(s,c,t,w,xy): return c.at(t,w,xy,s.W,s.H,s.ctx.fps)
    def stack(s,main,items):
        """items: [(q,col,cov)]，后面的在前；只虚化一次主曝光"""
        f=max([q.focus for q,_,_ in items] or [0.]); main=defocus(main,7*s.K*f,1-.5*f); bd=s.bd*(1-.35*f); s.bd=None; sec=np.zeros_like(main)
        for q,c,a in items:
            if c is None or q.disc<=0: sec=spark(sec,q,s.K); continue
            main,o=over(main,q,c,a,s.K); sec=sec*(1-np.clip(a*q.alpha*q.disc,0,1)[...,None])+o; bd=bd*(1-np.clip(a*min(1.,q.alpha*1.8)*q.disc,0,1))[...,None]   # 背景星先被挡住，免得半透明的天体上露出星点
        return main+bd,sec
    # ---------- 月球 ----------
    def set_moon(s):
        s.g=Rock(s.W,s.H,s.map('moon'),s.map('moon_dem',1/R_['moon']),s.ss,ex=1.35,tint=(.95,.92,.86),gam=1.25,lo=.05,hi=.75,sun=(8.5,8.0,7.2),fill=(.50,.70,1.02),amb=.020); s.c=Closeup(R_['moon'],[(-.5,3.3e6),(1.2,6.2e6),(2.5,9.5e6)],[(-.5,-1.42,-.06),(.6,-.838,-.045),(1.9,-.33,.0),(2.6,-.27,.02)],(.25,.70),(2.6,4.3),flux=.35,spark=(.9,.88,.84)); d=1.2; e=s.m.helio('earth',d)-s.m.helio('moon',d); p=s.m.tab['pole_moon']; s.g.orient(p,meridian(p,unit(e)),s.dirs('moon',178.2),e)
    def do_moon(s,t,T,w,m):
        q=s.at(s.c,t,w,s.m.xy('moon',T)); 
        if q is None or q.done: return m
        c,a=s.g.draw(q,R_['moon']) if q.disc>0 else (None,None); return s.stack(m,[(q,c,a)])
    # ---------- 金星与水星：同一焦距，大小比例真实 ----------
    def set_venus_mercury(s):
        s.v=Venus(s.W,s.H,s.ss); s.g=Rock(s.W,s.H,s.map('mercury'),s.map('mercury_dem',1/R_['mercury']),s.ss,ex=2.5,tint=(.98,.90,.80),gam=1.15,lo=.02,hi=.62,sun=(1.7,1.62,1.5),amb=.0015)
        W=[(-.5,3.0e6),(1.5,4.5e6),(3.4,5.7e6),(5.6,6.4e6),(6.2,8.2e6),(7.3,2.5e7)]; s.cm=Closeup(R_['mercury'],W,[(4.6,1.60,-.20),(5.0,.865,-.18),(5.6,.13,-.165),(6.2,.15,-.14),(7.3,.27,-.08)],(4.5,4.6),(7.3,9.9),flux=.6,spark=(1.,.9,.8),path=6.); s.cv=Closeup(R_['venus'],W,[(-.5,-.10,.0),(1.5,-.16,.0),(3.4,-.40,.01),(4.5,-.76,.02),(5.0,-1.04,.02),(5.6,-1.40,.03),(6.2,-1.02,.03),(7.3,-.21,.02)],(-.5,.1),(7.3,9.9),flux=1.2,spark=(1.,.93,.76),path=6.)
    def do_venus_mercury(s,t,T,w,m):
        sd=s.dirs('mercury',186.); p=s.m.tab['pole_mercury']; e=unit([-sd[0],-sd[1],0]); th=np.arccos(sd[2]); 
        o=[]; q=s.at(s.cv,t,w,s.m.xy('venus',T)); sv=s.dirs('venus',188.)
        if q and not q.done: s.v.orient(s.m.tab['pole_venus'],20.,sv); c,a=s.v.draw(q,R_['venus'],t) if q.disc>0 else (None,None); o.append((q,c,a))
        q=s.at(s.cm,t,w,s.m.xy('mercury',T))
        if q and not q.done:
            s.g.orient(p,115.,sd); c,a=s.g.draw(q,R_['mercury']) if q.disc>0 else (None,None); o.append((q,c,a))
        return s.stack(m,o) if o else m
    # ---------- 太阳 ----------
    def set_sun(s): s.g=Sun(s.W,s.H,s.ss); s.c=Closeup(R_['sun'],[(.9,2.4e8),(2.4,8.5e8),(3.7,2.5e9),(4.5,3.6e9)],[(.9,.0,.0),(2.4,.02,.0),(3.7,.0,.0),(4.5,.0,.0)],(.965,1.),(4.5,6.1),flux=0.).look((-.18,.33),1.8,3.4); s.cme=Eject(s.W,s.H)   # 从黑子群上方退出
    def do_sun(s,t,T,w,m):
        q=s.at(s.c,t,w,-s.m.centre(T)[:2])
        if q is None or q.done: return m
        ex=1.12+26*float(np.exp(-max(t-1.,0)/.24)); c,a=s.g.draw(q,R_['sun'],t,rmax=40.); lim=float(lens.sm(0.,.6,q.u)); c=c*ex; al=q.alpha*(1-float(lens.sm(.86,1.,q.u))); m=defocus(m,7*s.K*q.focus,1-.5*q.focus)+s.bd*(1-.5*q.focus); s.bd=None; from_=np.dstack([c,a]).astype(np.float32)
        from closeup import motion
        x=motion(from_,q,.25); return m*(1-np.clip(x[...,3:]*al,0,1)),x[...,:3]*al
    def main_sun(s,t,T,w,m): return s.storm(m,t,T,w)
    def main_mars_belt(s,t,T,w,m): return s.storm(m,t+8,T,w) if t<2 else m
    def storm(s,m,t,T,w): # 日冕物质抛射和彗星（主曝光里，真实比例）
        k=sm(3.2,4.6,t)*(1-sm(209,213,T)); 
        if k<=0: return m
        px=w/s.W/AU; c=s.m.centre(T)[:2]/AU; m=m+s.cme.draw(-c[0]/px+s.W/2,s.H/2+c[1]/px,px,T-197.3)*k*sm(197.35,198.1,T); s.comet(m,T,w,k); return m
    def comet(s,o,T,w,k):
        d=T-197.3; r=np.random.default_rng(12); h=np.array([.62-.030*d,-.30+.022*d]); L=np.linalg.norm(h); e=h/L; n=np.array([-e[1],e[0]]); c=s.m.centre(T)[:2]/AU; px=w/s.W/AU; P=lambda p:((p[:,0]-c[0])/px+s.W/2,s.H/2-(p[:,1]-c[1])/px); K2=s.K**2*(3e11/w)**.7*k
        m=9000; a=r.random(m)**1.5; hit=.86*0+ (L/.55); x=a*.42; dt=d-hit; cut=np.clip(dt,0,3); off=np.where(x<cut*.16,0.,1.); brk=(dt>0); xi=x+np.where((x>.0)&brk,np.clip(dt,0,3)*.13*(off),0); gap=np.where(brk,1-np.exp(-((x-cut*.16)/.018)**2)*(cut>0)*.95,1.); wav=.006*np.sin(x*38-d*3.+np.where(off>0,1.3*brk,0))*(x/.2)+np.where((off>0)&brk,.02*np.sin(x*17+d)*np.clip(dt,0,1.5),0); sp=(r.normal(0,1,m)*.0022+r.choice([-1,-.4,.2,.8],m)*.0025)*(1+x*7); p=h+e*xi[:,None]+n*(sp+wav)[:,None]; f=np.exp(-x/.17)*gap; X,Y=P(p); lens.stars(o,X,Y,C(.40,.68,1.30)*(f*K2*.10)[:,None],np.full(m,1.1*s.K+.3))
        m=8000; a=r.random(m)**1.4; x=a*.24; b=r.normal(0,1,m); p=h+e*x[:,None]*.93-n*(x**1.7*1.1+b*.010*(x/.1)**.9)[:,None]; f=np.exp(-x/.085); X,Y=P(p); lens.stars(o,X,Y,C(1.15,.95,.72)*(f*K2*.12)[:,None],np.full(m,1.3*s.K+.3)); X,Y=P(h[None]); lens.stars(o,X,Y,C(.85,1.05,.95)[None]*K2*60,3.0*s.K); lens.stars(o,X,Y,C(1.,1.,.95)[None]*K2*22,.9*max(s.K,.6))
    # ---------- 火星、灶神星与谷神星 ----------
    def set_mars_belt(s):
        s.cme=Eject(s.W,s.H)
        s.g=Mars(s.W,s.H,Mip(np.load(s.dir/'mars.npy'),1/255.),s.map('mars_dem',1/R_['mars']),s.ss,ex=2.6,sun=(4.2,3.9,3.5),fill=(.0,.0,.0),amb=.011); p=s.m.tab['pole_mars']; s.sun=s.dirs('mars',204.); best=(-9,)
        for W0 in np.arange(0,360,2.): # 这一天被照亮的只有北边一弯，水手谷在背面；取同纬度带里能看见的卡塞谷，落在晨昏线内侧
            a,b,q=[np.array([v[0],v[1],v[2]]) for v in basis(p,W0)]; la,lo=np.radians(25.),np.radians(-63.); v=np.cos(la)*np.cos(lo)*a+np.cos(la)*np.sin(lo)*b+np.sin(la)*q; sc=min(v@s.sun,.22)*3+min(v[2],.30)*2-abs(v@s.sun-.20)
            if v[2]>.08 and v@s.sun>.04 and sc>best[0]: best=(sc,W0,v)
        s.W0=best[1] if len(best)>1 else 0.; s.fv=best[2] if len(best)>1 else unit([s.sun[0],s.sun[1],.35]); print('火星取景',best,flush=True); s.g.orient(p,s.W0,s.sun)
        s.c=Closeup(R_['mars'],[(-.5,1.5e6),(1.4,2.5e6),(3.2,6.6e6),(4.6,9.5e6)],[(-.5,0,0),(1.4,0,0),(3.2,.02,-.34),(4.6,.0,-.22)],(-.5,.3),(4.6,6.4),flux=.7,spark=(1.25,.66,.40)).look(s.fv,1.3,3.7)
        s.ve=Rock(s.W,s.H,s.map('vesta'),s.map('vesta_dem',1/282000.),s.ss,ex=1.,tint=(.80,.72,.62),gam=1.25,lo=.02,hi=1.0,sun=(2.3,2.15,1.95),amb=.004); s.ce=Rock(s.W,s.H,s.map('ceres'),None,s.ss,tint=(.62,.62,.62),gam=1.3,lo=.05,hi=.9,sun=(3.0,2.9,2.7),amb=.004); s.ve.flat=.188
        W=[(5.6,1.9e6),(8.,3.0e6)]; s.cv=Closeup(2.82e5,W,[(5.4,.61,.10),(8.,.20,.13)],(5.35,5.6),(7.7,9.2),flux=.25); s.cc=Closeup(4.697e5,W,[(5.4,-.73,-.16),(8.,-.27,-.12)],(5.35,5.6),(7.9,9.4),flux=.25)
    def do_mars_belt(s,t,T,w,m):
        o=[]; q=s.at(s.c,t,w,s.m.xy('mars',T))
        if q and not q.done: c,a=s.g.draw(q,R_['mars'],t) if q.disc>0 else (None,None); o.append((q,c,a))
        d=s.m.day(T); 
        for g,cu,r0,a0,ph,spin,n in ((s.cc,s.cc,4.697e5,2.77,2.55,40.,'ceres'),(s.ve,s.cv,2.82e5,2.36,.75,-75.,'vesta')):
            th=ph+6.2831853*d/(365.25*a0**1.5); p=(np.cos(th)*s.m.B[0]+np.sin(th)*s.m.B[1])*a0*AU; xy=p[:2]-s.m.centre(T)[:2]; q=s.at(cu,t,w,xy)
            if q is None: continue
            if q.done: lens.stars(m,[q.cx],[q.cy],C(1.,.93,.84)[None]*.25*9*s.K**2,.8*max(s.K,.55)); continue
            g=s.ce if n=='ceres' else s.ve; g.orient(s.m.tab['pole_'+n],spin*t+(220 if n=='ceres' else 95),unit(-p)); c,a=g.draw(q,r0,rmax=1.5) if q.disc>0 else (None,None); o.append((q,c,a))
        return s.stack(m,o) if o else m
    # ---------- 木星 ----------
    def set_jupiter(s):
        s.g=Jupiter(s.W,s.H,Mip(np.load(s.ctx.cache/'jupiter_clouds.npy'),1/255.),s.ss); s.c=Closeup(R_['jupiter'],[(-.5,3.4e7),(2.2,7.0e7),(4.0,2.1e8),(4.55,2.8e8),(5.0,8.8e8),(5.6,2.1e9),(7.6,3.9e9)],[(-.5,0,0),(2.2,0,0),(4.0,.03,.0),(4.95,.05,0),(7.6,.03,.01)],(-.5,.3),(7.6,9.4),flux=1.7,spark=(1.05,.9,.72)); p=s.m.tab['pole_jupiter']; s.sun=s.dirs('jupiter',215.); x=np.cross(p,[0,0,1.]); x=unit(x); s.eq=(x,unit(np.cross(p,x))); s.mo=unit(np.array([0,0,1.])*.72-np.array([s.sun[0],s.sun[1],0])*.55+np.array([-.2,.1,0])); s.W0=meridian(p,unit([-.10,-.05,1.]),0.)-8.; a,b,_=[np.array([v[0],v[1],v[2]]) for v in basis(p,s.W0+5.)]; la=np.radians(-20.5); s.c.look(np.cos(la)*a+np.sin(la)*p,1.8,3.9)
        s.sat=[]; cu=[]
        for tc,u,v in ((3.4,.56,.80),(4.3,.50,.36)): # 与配乐对拍的两次：213.4 秒和 0.9 秒之后；(u,v) 为那一刻在画面里的位置
            a,b,_=[np.array([v_[0],v_[1],v_[2]]) for v_ in basis(p,s.W0+tc*5.)]; o=s.c.pos(tc); k=s.c.width(tc)/R_['jupiter']; X=(u-.5-o[0])*k; Y=((.5-v)*s.H/s.W-o[1])*k; D,q=hit_np(X,Y,p,s.g.flat); d=unit(q); cu.append((tc,float(np.arcsin(d@p)),float(np.arctan2(d@b,d@a)),1. if tc<4 else 1.55))
        s.g.storms(cu,-.5,9.)
        for n,r,a,ph,tint,gm in (('io',1.8216e6,4.217e8,2.9,(1,1,1),1.1),('europa',1.5608e6,6.709e8,-.35,(1.1,1.04,.95),1.),('ganymede',2.6341e6,1.0704e9,3.55,(.95,.9,.82),1.1),('callisto',2.4103e6,1.8827e9,.42,(.62,.56,.5),1.)): g=Rock(s.W,s.H,s.map(n),None,s.ss,tint=tint,gam=gm,lo=0.,hi=.85,sun=(3.4,3.2,2.9),fill=(.16,.15,.14),amb=.006); s.sat.append((g,r,a,ph))
    def do_jupiter(s,t,T,w,m):
        q=s.at(s.c,t,w,s.m.xy('jupiter',T))
        if q is None or q.done: return m
        p=s.m.tab['pole_jupiter']; o=[]; s.g.orient(p,s.W0+t*5.,s.sun,s.mo); c,a=s.g.draw(q,R_['jupiter'],t) if q.disc>0 else (None,None); o.append((q,c,a)); S=np.zeros_like(m); sc=s.W/q.width
        for g,r,ax,ph in s.sat:
            th=ph+t*.02*(4.2e8/ax)**1.5; v=(np.cos(th)*s.eq[0]+np.sin(th)*s.eq[1])*ax; X=q.cx+v[0]*sc; Y=q.cy-v[1]*sc; rp=r*sc; f=q.alpha*(1-float(lens.sm(.45,.95,q.u)))
            if f<=0 or X<-rp*2 or X>s.W+rp*2 or Y<-rp*2 or Y>s.H+rp*2: continue
            if rp>1.6: from types import SimpleNamespace as NS; g.orient(p,np.degrees(th)+180,s.sun,-v); cc,aa=g.draw(NS(width=q.width,cx=X,cy=Y),r); 
            else: cc=lens.stars(np.zeros_like(m),[X],[Y],C(*g.k.tint)[None]*max(rp*rp*9.,85.*s.K**2),max(rp*.6,.70*max(s.K,.6))); lens.stars(cc,[X],[Y],C(*g.k.tint)[None]*45.*s.K**2,3.*s.K); aa=np.zeros(m.shape[:2],np.float32)
            m=m*(1-aa[...,None]*f); o[0]=(q,(o[0][1] if o[0][1] is not None else S)*(1-aa[...,None])+cc*f,(o[0][2] if o[0][2] is not None else S[...,0]))
        return s.stack(m,o)
    # ---------- 土星 ----------
    def set_saturn(s):
        s.pad=e=int(np.ceil(.045*s.W)); s.g=Saturn(s.W+2*e,s.H+2*e,s.ss); s.ice=Boulders(s.W+2*e,s.H+2*e); s.c=Closeup(R_['saturn'],[(-.5,16.),(.7,64.),(1.6,1.6e5),(2.4,2.1e7),(2.8,1.0e8),(3.2,2.45e8),(3.8,3.05e8),(7.0,3.7e8)],[(-.5,0,0),(2.4,0,0),(3.2,-.02,0),(7.,-.02,.0)],(-.5,.2),(7.1,9.1),flux=1.4,spark=(1.08,.92,.66)); s.sun=s.dirs('saturn',225.); s.pole=s.m.tab['pole_saturn']; p=s.pole; x=unit(np.cross(p,[0,0,1.])); y=unit(np.cross(p,x)); s.fv=(np.cos(-.62)*x*1.0+np.sin(-.62)*y*(1. if y[1]<0 else -1.)*-1.0)*2.105; s.ax=(x,y); s.c.look(s.fv,2.22,3.5)
    def do_saturn(s,t,T,w,m):
        q=s.at(s.c,t,w,s.m.xy('saturn',T))
        if q is None or q.done: return m
        g=s.g; g.orient(s.pole,30+t*12.,s.sun); g.fade[None]=1.; e=s.pad; W2,H2=s.W+2*e,s.H+2*e; qp=SimpleNamespace(**{**q.__dict__,'cx':q.cx+e,'cy':q.cy+e,'piv':q.piv+e,'width':q.width*W2/s.W})   # 画面四周多画一圈，变焦模糊取样才不会碰到画布边缘
        g.gain[None]=float(np.interp(np.log(q.width),np.log([150.,500.,1.6e3,5e3,1.6e4]),[.56,.60,.67,.77,.86])*np.interp(t,[2.15,2.5,2.62,2.80,3.05,3.6],[1.,1.62,1.45,1.06,1.45,1.163]))   # 快门随画面里的亮度慢慢收放，掠过稠密的 B 环时放开一些；要在画之前定好
        c,a=g.draw(qp,R_['saturn'],t,rmax=2.4) if q.disc>0 else (None,None); b=float(1-lens.sm(np.log(6.4e1),np.log(3e3),np.log(q.width))); q.shut=qp.shut=.40+.60*float(lens.sm(1.2,2.2,t))
        if b>0: c2,a2=s.ice.draw(W2,H2,qp.width,t,s.sun,s.pole); c=c*(1-b)+c2*b; a=a*(1-b)+a2*b
        a=np.maximum(a,float(1-lens.sm(np.log(3e7),np.log(1.2e8),np.log(q.width)))) if a is not None else a
        if c is not None and q.u<.9 and t>3: # 土卫二：喷着冰雾
            th=2.55+t*.03; v=(np.cos(th)*s.ax[0]+np.sin(th)*s.ax[1])*3.95; sc=q.radius; X,Y=qp.cx+v[0]*sc,qp.cy-v[1]*sc; r=2.52e5/R_['saturn']*sc; yy,xx=np.mgrid[0:H2,0:W2]; dx,dy=(xx+.5-X),(yy+.5-Y); P=s.pole; d=unit([-P[0],-P[1],0]); u=dx*d[0]-dy*d[1]; vv=dx*d[1]+dy*d[0]; pl=np.where(u>0,np.exp(-(vv/(r*.6+u*.30+.3))**2)*np.exp(-u/(r*9+4*s.K)),0)*.20; f=1-float(lens.sm(.2,.8,q.u)); c=c+(pl[...,None]*C(.75,.88,1.05)*f); lens.stars(c,[X],[Y],C(1,1,1.02)[None]*max(r,.8*s.K)**2*3.2*f,max(r*.62,.62*max(s.K,.6)))
        if c is not None and 4.3<t<6.4 and q.u<=0: # 环后面有一颗恒星慢慢横过：厚的环挡住它，走到卡西尼缝（第 5.25 秒，与配乐对拍）时亮出来约半秒
            rs=1.988+(t-5.25)*.16; k=(rs-g.R0)/(g.R1-g.R0)*g.nr; tb=s.tb if hasattr(s,'tb') else g.table(g.nr); s.tb=tb; tr=float(np.exp(-tb[int(k)-40:int(k)+40]/abs(s.pole[2])).mean())*float(lens.sm(4.3,4.7,t)*lens.sm(6.4,6.0,t)); v=s.ax[0]*rs*np.sign(s.ax[0][0]); X,Y=qp.cx+v[0]*q.radius,qp.cy-v[1]*q.radius; K=max(s.K,.5); lens.stars(c,[X],[Y],C(.86,.95,1.18)[None]*150*tr*K*K,.75*K); lens.stars(c,[X],[Y],C(.7,.86,1.2)[None]*70*tr*K*K,3.*K); lens.spikes(c,[X],[Y],C(.86,.95,1.18)[None]*1.6*tr,s.W*.009,.75*K)
        if c is not None: x=motion(np.dstack([c,a]).astype(np.float32),qp)[e:-e,e:-e]; c,a=x[...,:3],x[...,3]; q.shut=0.
        return s.stack(m*(1-q.focus),[(q,c,a)])   # 特写期间主曝光收掉，免得太阳从半透明的环后面透出来
    # ---------- 天王星与海王星：同一焦距并排 ----------
    def set_uranus_neptune(s):
        s.u=Ices(s.W,s.H,0,s.ss); s.n=Ices(s.W,s.H,1,s.ss); W=[(-.5,2.6e7),(1.8,6.2e7),(4.0,1.28e8),(8.0,1.52e8)]; s.cu=Closeup(R_['uranus'],W,[(-.5,0,0),(1.8,-.03,0),(4.6,-.08,.0),(6.7,-.235,.0),(8.,-.225,.01)],(-.5,.3),(8.0,9.9),flux=1.,spark=(.62,.98,1.08)); s.cn=Closeup(R_['neptune'],W,[(4.6,1.14,-.02),(5.5,.655,-.01),(6.9,.26,.02),(8.,.235,.02)],(4.6,4.7),(8.3,10.4),flux=1.,spark=(.42,.66,1.35))
    def do_uranus_neptune(s,t,T,w,m):
        s.cu.look(-unit([*s.dirs('uranus',235.)[:2],0])*.45,1.2,3.8); o=[]; q=s.at(s.cu,t,w,s.m.xy('uranus',T))
        if q and not q.done: sd=s.dirs('uranus',235.); s.u.orient(s.m.tab['pole_uranus'],t*7.,sd); c,a=s.u.draw(q,R_['uranus'],t,rmax=2.2) if q.disc>0 else (None,None); o.append((q,c,a))
        q=s.at(s.cn,t,w,s.m.xy('neptune',T))
        if q and not q.done: p=s.m.tab['pole_neptune']; s.n.orient(p,meridian(p,unit([-.25,-.1,1.]),20.)+t*7.-28,s.dirs('neptune',235.)); c,a=s.n.draw(q,R_['neptune'],t,rmax=2.7) if q.disc>0 else (None,None); o.append((q,c,a))
        return s.stack(m,o) if o else m
    # ---------- 冥王星、阿罗科斯，然后是整个太阳系 ----------
    def set_kuiper(s):
        s.g=Rock(s.W,s.H,s.map('pluto'),s.map('pluto_dem',1/R_['pluto']),s.ss,ex=1.6,tint=(1.02,.90,.76),gam=1.15,lo=.10,hi=.92,sun=(2.35,2.25,2.1),amb=.004); s.ch=Rock(s.W,s.H,s.map('charon'),None,s.ss,tint=(.62,.60,.58),gam=1.1,lo=.08,hi=.95,sun=(2.4,2.3,2.15),amb=.004); s.ar=Arrokoth(s.W,s.H,s.ss)
        p=s.m.tab['pole_pluto']; s.sun=unit(-s.m.pluto(0)); s.p=p; s.W0=meridian(p,unit([.05,-.15,1.]),0.); s.c=Closeup(R_['pluto'],[(-.5,8.5e5),(1.4,2.0e6),(2.8,4.3e6),(3.9,3.7e7),(4.4,4.1e7)],[(-.5,0,0),(1.4,.0,0),(2.8,-.02,-.02),(3.9,-.17,-.04),(4.4,-.17,-.04)],(-.5,.3),(4.4,6.3),flux=.5,spark=(1.,.88,.78)).look((.0,.06),1.1,3.0); s.ca=Closeup(1.7e4,[(3.3,1.5e5),(5.,2.2e5)],[(3.2,.85,.20),(4.4,.24,.13),(5.4,.12,.12)],(3.2,3.6),(5.2,6.6),flux=.12,spark=(1.1,.75,.6))
    def do_kuiper(s,t,T,w,m):
        o=[]; q=s.at(s.c,t,w,s.m.xy('pluto',T))
        if q and not q.done:
            s.g.orient(s.p,s.W0+t*1.2,s.sun); c,a=s.g.draw(q,R_['pluto']) if q.disc>0 else (None,None); o.append((q,c,a)); x=unit(np.cross(s.p,[0,0,1.])); y=unit(np.cross(s.p,x)); th=-.25+t*.01; v=(np.cos(th)*x+np.sin(th)*y)*1.9596e7; v=v*np.sign(v[0]); sc=s.W/q.width; X=q.cx+v[0]*sc; Y=q.cy-v[1]*sc; r=R_['charon']*sc
            if c is not None and X<s.W+r*2 and r>.8: from types import SimpleNamespace as NS; s.ch.orient(s.p,meridian(s.p,unit(-v),0.),s.sun,-v); cc,aa=s.ch.draw(NS(width=q.width,cx=X,cy=Y),R_['charon']); f=1-float(lens.sm(.35,.8,q.u)); o[0]=(q,c*(1-aa[...,None])+cc*f,np.maximum(a,aa*f))
        q=s.at(s.ca,t,w,np.array([-1.05e12*2.9,-.62e12*2.9])*1.4)
        if q and not q.done and q.disc>0: c,a=s.ar.draw(q,s.sun,t); o.append((q,c,a))
        r=s.stack(m,o) if o else (m,np.zeros_like(m)); return r[0],s.glint(r[1],t,T,w)
    def glint(s,m,t,T,w): # 八颗行星由内到外依次一亮：从第 4 秒起每 0.36 秒一颗，与配乐对拍
        from solar_main import COL
        for i,n in enumerate(('mercury','venus','earth','mars','jupiter','saturn','uranus','neptune')):
            a=t-4.-.36*i
            if a<-1e-3: continue
            h=s.m.xy(n,T); X,Y=h[0]/w*s.W+s.W/2,s.H/2-h[1]/w*s.W; k=float(min(1.,(a+.034)/.034)*(np.exp(-max(a,0)/.42)+.20*(1-sm(8.,10.2,t)))); K=s.K; c=np.array(COL[n],np.float32)*k*K*K; g=.75 if i<4 else 1.
            lens.stars(m,[X],[Y],[c*230*g],.9*max(K,.55)); lens.stars(m,[X],[Y],[c*150*g],4.2*K); lens.spikes(m,[X],[Y],[c*3.4*g/max(K,.4)],s.W*.011*(.7+.3*k)*g,.8*max(K,.6))
        return m
    # ---------- 日球层 ----------
    def set_heliosphere(s): s.b=Bubble(s.W,s.H,s.m.tab)
    def main_heliosphere(s,t,T,w,m): return m+s.b.draw(s.m,T,w,hit=sm(3.7,4.7,t))   # 第 4 秒撞上星际介质，迎风面亮起来
    def do_heliosphere(s,t,T,w,m): return m
make=Planets
