"""太阳系：地月、蓝点、太阳与内行星、小行星带、柯伊伯带、日球层。146 到 175 秒是同一次曝光，画面中心一直是地球，只拉远。
所有天体都在当天的真实投影位置上，从画面边缘滑进来，再按 1/画面宽 缩小，最后剩一粒光。
所有天体都按真实大小：地球和月球先是圆面，随后收成光点；其余行星从入画起就只是光点，位置和亮度按星历（sims/solar_table.py）。
地球的自转小图由 python solar.py 输出.npz 预先渲出，用的就是地球段（earth.py）的着色。"""
import sys, os
if __name__=='__main__': from pathlib import Path; D=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=[*shots(D),str(D/'sims')]
import numpy as np, cv2; from types import SimpleNamespace as NS
from shortkit import lumen, lens; from shortkit.lens import C; from shortkit.stage import Shot
from solar_main import SolarMain, AU, RE, sm, lsm
_L={'ev':.3,'contrast':1.20,'sat':1.10}
LOOK={'moon':[[0,{'ev':.7,'contrast':1.12,'sat':1.}],[5,{'ev':.3,'contrast':1.20,'sat':1.10}]],'bluedot':{'ev':.3,'contrast':1.20,'sat':1.10},'sun':{'ev':.3,'contrast':1.20,'sat':1.10},'giants':{'ev':.3,'contrast':1.20,'sat':1.10},'kuiper':{'ev':.3,'contrast':1.20,'sat':1.10},'heliosphere':{'ev':.3,'contrast':1.20,'sat':1.10}}
SIMS={'solar_table':{'script':'sims/solar_table.py','args':['{cache}/solar_table.npz'],'makes':'solar_table.npz'},'solar_maps':{'script':'sims/solar_maps.py','args':['{cache}'],'makes':'solar_maps/ok','needs':['planet_maps']},'planet_maps':{'script':'tools/fetch_maps.py','args':[],'makes':'maps/ok'},'earth_spin':{'script':'shots/5_solar/solar.py','args':['{cache}/earth_spin.npz'],'makes':'earth_spin.npz','deps':['shots/4_earth/earth.py','shots/4_earth/thunder.py','film.json'],'needs':['ocean_flow','isles']}}
unit=lambda v:np.asarray(v,float)/np.linalg.norm(v)
SPIN=4.7   # 自转小图的长度（这一段自己的秒）；再往后地球已经只剩几个像素
def spin_radius(w): return max(2*RE/w*1920,16.)   # 小图里地球的半径（像素）：4K 也够用
def bake(out):
    """从地球段的最后一刻接着渲：同一颗地球继续自转，云继续走，不含星空和镜头柔光"""
    from pathlib import Path; from shortkit.stage import Film, Ctx, Inner; import earth
    F=Film(Path(__file__).resolve().parents[2]); q=F.key['earth']; f=Inner(F,'earth'); mk=Inner(F,'moon'); n=420; R=196.; S=earth.Earth(Ctx(f,n,n,30),f.key['earth']); S.town=lambda *a:None
    got={}; S.sky=lambda o,fw:got.update(o=o.copy()); d={}; y,x=np.mgrid[:n,:n]; r=np.hypot(x+.5-n/2,y+.5-n/2)/R; k=np.clip((1.062-r)/.03,0,1)[...,None]; m=int(SPIN*30)
    for i in range(-3,m):
        t=mk.real(146+(i+.5)/30); S.frame(t-q['t0'],n/R*RE); a=np.dstack([got['o']*k,np.clip((1.-r)*R*.7+.5,0,1)]).astype(np.float32); z=min(1.,spin_radius(F.width(t))/R); h=int(np.ceil(n*z/2))*2
        A=cv2.resize(a,(h,h),interpolation=cv2.INTER_AREA) if h<n else a; d[f'f{i+3:03d}']=A.astype(np.float16)
    np.savez(out,n=m+3,**d); print('地球自转小图',m+3,'张',flush=True)
def bubble(b,m,T,w,W,H): return cv2.resize(b.draw(m,T,w,.85)*.72,(W,H),interpolation=cv2.INTER_CUBIC) if 2.6e13<w<3e15 else 0.
class Moon:
    """月球：在一小块画布上逐像素着色，再放到真实位置。真实大小，一面永远朝着地球；暗面有地照"""
    def __init__(s,ctx,m):
        from globes import Mip, Rock, meridian
        s.K,s.m,s.mer=ctx.K,m,meridian; d=ctx.cache/'solar_maps'; n=int(np.ceil(48*max(ctx.K,.25)/2))*2+24; s.g=Rock(n,n,Mip(np.load(d/'moon.npy'),1/255.),Mip(np.load(d/'moon_dem.npy'),1/1.7374e6),4,ex=1.35,tint=(.95,.92,.86),gam=1.25,lo=.05,hi=.75,sun=(17.,16.,14.6),fill=(.6,.85,1.25),amb=.03)
    def draw(s,o,T,w): # 叠到主曝光 o（rgb+遮挡率）上
        H,W=o.shape[:2]; R=1.7374e6/w*W; X,Y=s.m.at('moon',T,w); g=s.g; S=g.W; vis=sm(.5,1.6,1.7374e6/w*1920)
        if vis<=0 or X<-1.05*R-8 or X>W+1.05*R+8 or Y<-1.05*R-8 or Y>H+1.05*R+8: return
        t=s.m.tab; d=s.m.day(T); h=s.m.helio('moon',d); e=unit(s.m.helio('earth',d)-h); p=t['pole_moon']; g.orient(p,s.mer(p,e),unit(-h),e)
        x0,y0=int(np.floor(X))-S//2,int(np.floor(Y))-S//2; c,a=g.draw(NS(width=S/R,cx=X-x0,cy=Y-y0),1.,T-154.,rmax=1.05); q=np.dstack([c*2.3,a]).astype(np.float32)*vis; a0,b0,a1,b1=max(x0,0),max(y0,0),min(x0+S,W),min(y0+S,H)
        if a1>a0 and b1>b0: q=q[b0-y0:b1-y0,a0-x0:a1-x0]; v=o[b0:b1,a0:a1]; v*=1-q[...,3:]; v+=q
class Solar(Shot):
    def setup(s):
        lumen.init(); s.m=SolarMain(s.ctx); k=s.shot['key']; s.g=Moon(s.ctx,s.m) if k in ('moon','bluedot') else None; s.es=None
        from worlds import Bubble
        if k in ('moon','bluedot'): z=np.load(s.ctx.cache/'earth_spin.npz'); s.es=[z[f'f{i:03d}'].astype(np.float32) for i in range(int(z['n']))]
        if k in ('kuiper','heliosphere'): s.b=Bubble(s.W//2,s.H//2,s.m.tab)     # 气泡本来就柔，按一半的画幅算再放大
    def earth(s,o,T,w):
        r=RE/w*s.W; f=sm(1.0,3.2,RE/w*1920)
        if f<=0 or s.es is None: return
        i=float(np.clip((T-146.)*30+2.5,0,len(s.es)-1)); a=int(i); u=i-a; H,W=s.H,s.W; half=lambda a:cv2.resize(a,(a.shape[1]//2,a.shape[0]//2),interpolation=cv2.INTER_AREA)
        def put(a): k=r/(a.shape[0]*196./420); m=a.shape[0]; A=np.float32([[1/k,0,m/2-W/2/k-.5+.5/k],[0,1/k,m/2-H/2/k-.5+.5/k]]); return cv2.warpAffine(a,A,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        def one(im):
            while r/(im.shape[0]*196./420)<.55 and im.shape[0]>7: im=half(im)
            q=put(im); v=float(np.clip((.80-r/(im.shape[0]*196./420))/.25,0,1)); return q*(1-v)+put(half(im))*v if v>0 and im.shape[0]>7 else q      # 快要换小一级的图时先按比例掺着用，换的那一帧虚实不跳
        q=one(s.es[a])*(1-u)
        if u>.001: q+=one(s.es[min(a+1,len(s.es)-1)])*u      # 相邻两张先掺成一张再叠上去：分两次叠的话，前一张会被后一张多挡掉一截，地球随 u 忽明忽暗，最多差四分之一
        q*=f; o*=1-q[...,3:]; q[...,:3]*=1+1.6*sm(147.3,150.,T); o+=q
    def comet(s,o,T,w): # 彗星：尘埃尾宽而弯，离子尾直而细，都背着太阳；长度约 0.4 天文单位，真实比例
        W,H,K=s.W,s.H,s.K; k=1-lsm(3.5e12,1.2e13,w)
        if k<=0 or w<2.5e11: return
        d=s.m.day(T)-s.m.day(157.1); h=np.array([1.40-.010*d,-.92+.012*d]); c=s.m.centre(T)[:2]/AU; px=w/W/AU; s.m.lt.comet(o,(h[0]-c[0])/px+W/2,H/2-(h[1]-c[1])/px,h/np.linalg.norm(h),px,k*lsm(2.5e11,3.3e11,w)*min((4.5e11/w)**.35,1.2),d)      # 尾长和彗核都按真实比例缩；(4.5e11/w)^.35 只管亮度，越远越暗。3.3e11 米以前它还在画外，只有一点散光，从零开始放
    def main(s,T,w):
        W,H,K=s.W,s.H,s.K; o=np.zeros((H,W,4),np.float32); a=np.ascontiguousarray(s.m.draw(T,w,pts=False))
        s.comet(a,T,w)
        if hasattr(s,'b'): a+=bubble(s.b,s.m,T,w,W,H)
        o[...,:3]=a; s.earth(o,T,w)
        if s.g and w<7e9: s.g.draw(o,T,w)      # 月球的圆面在 6.7e9 米处才淡到零
        b=np.zeros((H,W,3),np.float32)
        s.m.points(b,T,w); o[...,:3]+=b
        return o
    def shoot(s,t):
        f=s.ctx.film; T=s.shot['t0']+t; w=f.width(T); d=.5/s.ctx.fps*getattr(s,'rate',1.); r=f.width(T+d/2)/f.width(T-d/2); K=s.K
        o=lens.zoomblur(s.main(T,w),r**.6); b=lens.zoomblur(s.m.sky.draw(T),r**s.m.sky.rate(T)); o=o[...,:3]+b*(1-o[...,3:]); k=1-sm(148.5,153.3,T)
        if k>0: q=np.minimum(o,4); o=o+(lens.blur(q,s.W*.008)*.07+lens.blur(q,s.W*.04)*.05)*k      # 与地球段相同的镜头柔光，地球变小后收掉
        return o.astype(np.float32)
make=Solar
if __name__=='__main__': bake(sys.argv[1])
