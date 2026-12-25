"""太阳系：地月、蓝点、太阳与内行星、木星与土星、天王星海王星与柯伊伯带、日球层。146 到 185 秒是同一次曝光，画面中心一直是地球，只拉远。
所有天体都在当天的真实投影位置上，从画面边缘滑进来，再按 1/画面宽 缩小，最后剩一粒光。
地球、月球、太阳、彗尾、小天体带和日球层按真实大小；四颗巨行星各放大一个恒定的倍数（solar_main.BIG），相位、自转轴和光环开口仍按星历（sims/solar_table.py）。
地球的自转小图由 python solar.py 输出.npz 预先渲出，用的就是地球段（earth.py）的着色。"""
import sys, os
if __name__=='__main__': _h=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.join(_h,'..','sims')]
import numpy as np, cv2; from types import SimpleNamespace as NS
from shortkit import lumen, lens; from shortkit.lens import C; from shortkit.stage import Shot
from solar_main import SolarMain, AU, RE, BIG, COL, sm, lsm
_L={'ev':.3,'contrast':1.10,'sat':1.05}
LOOK={'moon':[[0,{'ev':.7,'contrast':1.12,'sat':1.}],[6,{'ev':.3,'contrast':1.10,'sat':1.05}]],'bluedot':{'ev':.3,'contrast':1.10,'sat':1.05},'sun':{'ev':.3,'contrast':1.10,'sat':1.05},'giants':{'ev':.3,'contrast':1.10,'sat':1.05},'kuiper':{'ev':.3,'contrast':1.10,'sat':1.05},'heliosphere':{'ev':.3,'contrast':1.10,'sat':1.05}}
SIMS={'solar_table':{'script':'sims/solar_table.py','args':['{cache}/solar_table.npz'],'makes':'solar_table.npz'},'solar_maps':{'script':'sims/solar_maps.py','args':['{cache}'],'makes':'solar_maps/ok','needs':['planet_maps']},'planet_maps':{'script':'tools/fetch_maps.py','args':[],'makes':'maps/ok'},'jupiter_clouds':{'script':'sims/jupiter_flow.py','args':['{cache}/jupiter_clouds.npy','4096'],'makes':'jupiter_clouds.npy'},'earth_spin':{'script':'shots/solar.py','args':['{cache}/earth_spin.npz'],'makes':'earth_spin.npz','deps':['shots/earth.py','shots/thunder.py','film.json'],'needs':['ocean_flow','isles']}}
unit=lambda v:np.asarray(v,float)/np.linalg.norm(v)
SPIN=5.6   # 自转小图的长度（秒）；再往后地球已经只剩几个像素
def spin_radius(w): return max(2*RE/w*1920,16.)   # 小图里地球的半径（像素）：4K 也够用
def bake(out):
    """从地球段的最后一刻接着渲：同一颗地球继续自转，云继续走，不含星空和镜头柔光"""
    from pathlib import Path; from shortkit.stage import Film, Ctx, Inner; import earth
    F=Film(Path(__file__).resolve().parent.parent); q=F.key['earth']; f=Inner(F,'earth'); rate=(q['src'][1]-q['src'][0])/q['seconds']; n=420; R=196.; S=earth.Earth(Ctx(f,n,n,30),f.key['earth']); S.town=lambda *a:None
    got={}; S.sky=lambda o,fw:got.update(o=o.copy()); d={}; y,x=np.mgrid[:n,:n]; r=np.hypot(x+.5-n/2,y+.5-n/2)/R; k=np.clip((1.062-r)/.03,0,1)[...,None]; m=int(SPIN*30)
    for i in range(-3,m):
        t=(i+.5)/30; S.frame(q['src'][1]-q['src'][0]+t*rate,n/R*RE); a=np.dstack([got['o']*k,np.clip((1.-r)*R*.7+.5,0,1)]).astype(np.float32); z=min(1.,spin_radius(F.width(q['t1']+t))/R); h=int(np.ceil(n*z/2))*2
        A=cv2.resize(a,(h,h),interpolation=cv2.INTER_AREA) if h<n else a; d[f'f{i+3:03d}']=A.astype(np.float16)
    np.savez(out,n=m+3,**d); print('地球自转小图',m+3,'张',flush=True)
def bubble(b,m,T,w,W,H): return cv2.resize(b.draw(m,T,w,.85)*.72,(W,H),interpolation=cv2.INTER_CUBIC) if 2.6e13<w<3e15 else 0.
class Globes:
    """巨行星与月球：各自在一小块画布上逐像素着色，再放到真实位置"""
    def __init__(s,ctx,m):
        from globes import Mip, Rock, meridian; from worlds import Jupiter, Saturn, Ices
        s.K=ctx.K; s.m=m; K=ctx.K; dim=lambda n:int(np.ceil(n*max(K,.25)/2))*2; d=ctx.cache/'solar_maps'; ss=2 if K>=1 else 3
        s.g={'jupiter':Jupiter(dim(270),dim(270),Mip(np.load(ctx.cache/'jupiter_clouds.npy'),1/255.),ss),'saturn':Saturn(dim(350),dim(350),ss),'uranus':Ices(dim(250),dim(250),0,ss),'neptune':Ices(dim(230),dim(230),1,ss)}
        s.g['jupiter'].storms([],0.,1.); s.g['jupiter'].ev=np.array([[-99.,0,0,0,.01,.05]])   # 不要闪电
        s.g['saturn'].fade[None]=1.; s.g['saturn'].gain[None]=1.25; s.rm={'jupiter':1.15,'saturn':2.42,'uranus':2.1,'neptune':1.3,'moon':1.05}
        n=dim(48)+24; s.g['moon']=Rock(n,n,Mip(np.load(d/'moon.npy'),1/255.),Mip(np.load(d/'moon_dem.npy'),1/1.7374e6),4,ex=1.35,tint=(.95,.92,.86),gam=1.25,lo=.05,hi=.75,sun=(17.,16.,14.6),fill=(.6,.85,1.25),amb=.03); s.mer=meridian; s.tone={'moon':(0.,(2.3,2.3,2.3)),'uranus':(.15,(.74,.76,.76)),'neptune':(.34,(.74,.80,.80)),'saturn':(0.,(.92,.90,.88))}   # 去一点饱和、压一点亮度
    def orient(s,n,T):
        t=s.m.tab; d=s.m.day(T); h=s.m.helio(n,d); L=unit(-h); g=s.g[n]
        if n=='moon': e=unit(s.m.helio('earth',d)-h); p=t['pole_moon']; g.orient(p,s.mer(p,e),L,e)                   # 一面永远朝着地球；暗面有地照
        elif n=='jupiter': g.orient(t['pole_jupiter'],-60+(T-165)*9.,L,unit([.8*L[0],.8*L[1],.30]))   # 夜面只留一点反照，让出晨昏线
        elif n=='saturn': g.orient(t['pole_saturn'],30+(T-170)*9.,L)
        else: g.orient(t['pole_'+n],40+(T-174)*6.,L)
    def draw(s,o,n,T,w):
        """把圆面叠到主曝光 o（rgb+遮挡率）上；刚入画时略微虚焦，走进画面就合焦"""
        H,W=o.shape[:2]; R=(BIG[n] if n in BIG else 1.7374e6)/w*W; X,Y=s.m.at(n,T,w); g=s.g[n]; rm=s.rm[n]; S=g.W; vis=s.m.disc(n,w) if n in BIG else sm(.5,1.6,1.7374e6/w*1920)
        if vis<=0 or X<-rm*R-8 or X>W+rm*R+8 or Y<-rm*R-8 or Y>H+rm*R+8: return
        x0,y0=int(np.floor(X))-S//2,int(np.floor(Y))-S//2; s.orient(n,T); c,a=g.draw(NS(width=S/R,cx=X-x0,cy=Y-y0),1.,T-165.,rmax=rm); l=c.mean(-1,keepdims=True); k,t=s.tone.get(n,(0.,(1,1,1))); q=np.dstack([(c*(1-k)+l*k)*C(*t)+(a[...,None]*C(.0045,.0060,.0085) if n!='moon' else 0),a]).astype(np.float32)*vis
        e=max(abs(X/W-.5)*2,abs(Y/H-.5)*2); f=3.2*s.K*sm(.72,1.06,e)*(n!='moon'); q=lens.blur(q,f)
        a0,b0,a1,b1=max(x0,0),max(y0,0),min(x0+S,W),min(y0+S,H)
        if a1<=a0 or b1<=b0: return
        q=q[b0-y0:b1-y0,a0-x0:a1-x0]; v=o[b0:b1,a0:a1]; v*=1-q[...,3:]; v+=q
        return X,Y,R,vis
class Solar(Shot):
    def setup(s):
        lumen.init(); s.m=SolarMain(s.ctx); s.g=Globes(s.ctx,s.m); k=s.shot['key']; s.es=None
        from worlds import Eject, Bubble
        if k in ('moon','bluedot'): z=np.load(s.ctx.cache/'earth_spin.npz'); s.es=[z[f'f{i:03d}'].astype(np.float32) for i in range(int(z['n']))]
        if k=='sun': s.cme=Eject(s.W,s.H)
        if k in ('kuiper','heliosphere'): s.b=Bubble(s.W//2,s.H//2,s.m.tab)     # 气泡本来就柔，按一半的画幅算再放大
    def earth(s,o,T,w):
        r=RE/w*s.W; f=sm(1.0,3.2,RE/w*1920)
        if f<=0 or s.es is None: return
        i=float(np.clip((T-146.)*30+2.5,0,len(s.es)-1)); a=int(i); u=i-a; H,W=s.H,s.W
        for j,g in ((a,1-u),(min(a+1,len(s.es)-1),u)):
            if g<.02: continue
            im=s.es[j]; R=im.shape[0]*196./420; k=r/R
            while k<.55 and im.shape[0]>7: im=cv2.resize(im,(im.shape[1]//2,im.shape[0]//2),interpolation=cv2.INTER_AREA); R=im.shape[0]*196./420; k=r/R
            m=im.shape[0]; A=np.float32([[1/k,0,m/2-W/2/k-.5+.5/k],[0,1/k,m/2-H/2/k-.5+.5/k]]); q=cv2.warpAffine(im,A,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)*(f*g); o*=1-q[...,3:]; q[...,:3]*=1+1.6*sm(147.6,150.8,T); o+=q
    def comet(s,o,T,w): # 彗星：尘埃尾宽而弯，离子尾直而细，都背着太阳；长度约 0.4 天文单位，真实比例
        W,H,K=s.W,s.H,s.K; k=1-lsm(3.5e12,1.2e13,w)
        if k<=0 or w<2.5e11: return
        d=s.m.day(T)-s.m.day(160.); r=np.random.default_rng(12); h=np.array([1.40-.010*d,-.92+.012*d]); L=np.linalg.norm(h); e=h/L; n=np.array([-e[1],e[0]]); c=s.m.centre(T)[:2]/AU; px=w/W/AU; P=lambda p:((p[:,0]-c[0])/px+W/2,H/2-(p[:,1]-c[1])/px); g=K*K*(4.5e11/w)**1.55*k*1.25
        m=9000; a=r.random(m)**1.5; x=a*.62; ray=r.choice(7,m); u=r.uniform(-1,1,7); wav=.0022*np.sin(x*30-d*3.)*(x/.2)+.0012*np.sin(x*(47+ray*9)+ray*2.)*(x/.2); sp=(r.normal(0,1,m)*.0007*(1+x*5)+u[ray]*.0042)*(.55+x*5); p=h+e*x[:,None]+n*(sp+wav)[:,None]; X,Y=P(p); lens.stars(o,X,Y,C(.40,.68,1.30)*(np.exp(-x/.26)*np.minimum(.25+x/.05,1)*r.uniform(.4,1.6,7)[ray]*g*.085)[:,None],np.full(m,.9*K+.3))
        m=9000; a=r.random(m)**1.4; x=a*.44; b=r.normal(0,1,m); p=h+e*x[:,None]*.93-n*(x**1.7*1.1+b*(.0012+.0145*(x/.1)**.85))[:,None]; X,Y=P(p); lens.stars(o,X,Y,C(1.15,.95,.72)*(np.exp(-x/.17)*np.minimum(.2+x/.06,1)*g*.12)[:,None],np.full(m,1.0*K+.3)); X,Y=P(h[None]); lens.stars(o,X,Y,C(.85,1.05,.95)[None]*g*16,2.4*K); lens.stars(o,X,Y,C(1.,1.,.95)[None]*g*14,.8*max(K,.6))
    def moons(s,o,T,w,q): # 四颗大卫星：轨道面与木星赤道一致，轨道半径压缩过，先后次序不变
        X,Y,R,vis=q; p=s.m.tab['pole_jupiter']; x=unit(np.cross(p,[0,0,1.])); y=np.cross(p,x); K=s.K; d=s.m.day(T)
        for a,P_,ph,c in ((5.90,1.769,2.75,(1.10,.98,.66)),(9.38,3.551,-.55,(1.,.98,.94)),(14.97,7.155,3.75,(.95,.90,.82)),(26.33,16.69,.62,(.74,.70,.64))):
            th=ph+6.2831853*(d-s.m.day(165.))/P_*.12; v=(np.cos(th)*x+np.sin(th)*y)*(1.05*a**.52)*R; lens.stars(o,[X+v[0]],[Y-v[1]],C(*c)[None]*(26.*K*K*vis*min(1.,(R/(40*K))**1.2)),.95*max(K,.55)); lens.stars(o,[X+v[0]],[Y-v[1]],C(*c)[None]*(14.*K*K*vis*min(1.,(R/(40*K))**1.2)),3.*K)
    def main(s,T,w):
        W,H,K=s.W,s.H,s.K; o=np.zeros((H,W,4),np.float32); a=np.ascontiguousarray(s.m.draw(T,w,pts=False))
        if s.shot['key']=='sun':
            d=s.m.day(T)-s.m.day(159.4); k=sm(158.6,159.8,T)*(1-sm(163.,165.,T))
            if k>0: c=s.m.centre(T); px=w/W/AU; a+=lens.blur(s.cme.draw(-c[0]/AU/px+W/2,H/2+c[1]/AU/px,px,d),1.6*K)*k*.5
        s.comet(a,T,w)
        if hasattr(s,'b'): a+=bubble(s.b,s.m,T,w,W,H)
        o[...,:3]=a; s.earth(o,T,w)
        if w<4e9: s.g.draw(o,'moon',T,w)
        b=np.zeros((H,W,3),np.float32)
        for n in ('neptune','uranus','saturn','jupiter'):
            q=s.g.draw(o,n,T,w)
            if q and n=='jupiter': s.moons(b,T,w,q)
        s.m.points(b,T,w); o[...,:3]+=b
        return o
    def shoot(s,t):
        f=s.ctx.film; T=s.shot['t0']+t; w=f.width(T); d=.5/s.ctx.fps*getattr(s,'rate',1.); r=f.width(T+d/2)/f.width(T-d/2); K=s.K
        o=lens.zoomblur(s.main(T,w),r**.6); b=lens.zoomblur(s.m.sky.draw(T),r**s.m.sky.rate(T)); o=o[...,:3]+b*(1-o[...,3:]); k=1-sm(149.,155.,T)
        if k>0: q=np.minimum(o,4); o=o+(lens.blur(q,s.W*.008)*.07+lens.blur(q,s.W*.04)*.05)*k      # 与地球段相同的镜头柔光，地球变小后收掉
        return o.astype(np.float32)
make=Solar
if __name__=='__main__': bake(sys.argv[1])
