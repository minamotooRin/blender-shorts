"""两颗脉冲星和它们的遗迹。
船帆座：直径约 20 千米的中子星每秒转 11.19 圈；两道喷流几乎横在镜头前（自转轴与视线夹角约 77 度，由观测到的自转轴换算），像水管一样甩动；拉远后是直径约 130 光年的遗迹碎丝。
蟹状星云：脉冲星风一圈圈推开，外面是 1054 年那次爆发留下的电离气体丝网。
特写按近红外与 X 射线映射到可见光。中子星特写 1 秒约 0.01 秒，喷流与圆环按月计。"""
import numpy as np
from shortkit import lumen, lens; from shortkit.lens import C, bbody; from shortkit.stage import Shot
from scipy.interpolate import PchipInterpolator
from neb_disc import Disc, starfield, POS, LY; from neb_compact import Neutron, Wind, Shreds, Synch, Fingers; from closeup import Closeup, defocus, motion
LOOK={'vela':{'ev':.35,'contrast':1.12,'sat':1.05},'crab':{'ev':.30,'contrast':1.12,'sat':1.06}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'}}
sm=lambda a,b,x:float(lens.sm(a,b,x))
VAX=(.9516,-.2182,.2164); CAX=(.0082,-.9177,.3971); SPIN=11.19
BASE=C(.0024,.0031,.0050)
class Remnants(Shot):
    def setup(s):
        lumen.init(); s.d=Disc(s.ctx); s.key=s.shot['key']; getattr(s,'set_'+s.key)()
    def set_vela(s):
        s.ns=Neutron(s.W,s.H); s.wd=Wind(s.W,s.H); s.sh=Shreds(s.W,s.H); s.nw=PchipInterpolator([-.6,.55,.80,1.05,1.4],np.log([52.,64.,140.,2.4e4,1e9]))
        s.cu=Closeup(size=65*LY,width=[(.55,2e-4*LY),(1.30,.52*LY),(4.85,1.55*LY),(5.42,118*LY),(8.0,205*LY)],place=[(-.6,0.,0.),(8.,0.,0.)],show=(-.8,-.5),home=(8.,9.5),flux=1.,spark=(.8,.9,1.1),path=2.)
    def set_crab(s):
        s.wd=Wind(s.W,s.H); s.sh=Shreds(s.W,s.H); s.sy=Synch(s.W,s.H); s.fg=Fingers(); s.cu=Closeup(size=6*LY,width=[(-.6,1.15*LY),(2.2,1.9*LY),(5.0,13.5*LY),(6.3,16.*LY)],place=[(-.6,0.,0.),(6.3,0.,0.)],show=(-.8,-.5),home=(6.3,7.7),flux=1.6,spark=(.95,.85,.8),path=2.)
    def frame(s,t,w):
        T=s.shot['t0']+t; p=POS[s.key]; q=s.cu.at(t,w,(p[0]*LY,p[1]*LY),s.W,s.H,s.ctx.fps); a=1-sm(.80,1.,q.u); m=s.d.draw(w,T) if q.u>0 else np.zeros((s.H,s.W,3),np.float32)
        m=small(m,w,s.K,s.key,sm(.75,1.,q.u))
        if s.key=='crab' and q.done: return m
        if s.key=='vela': a=1.
        q.shut=.45; col,mk=getattr(s,'close_'+s.key)(q,t,T); main=defocus(m,6*s.K*q.focus,1-.4*q.focus); k=sm(.02,.35,q.u); cov=(mk*a*(1-k))[...,None]; return main*(1-cov)+col*cov+np.maximum(col-BASE,0)*(mk*a*k)[...,None]
    def sky(s,fw,seed,gain,tr=None,**k): 
        e=dict(K=s.K,dens=7,front=.5,smax=.7); e.update(k); return starfield(np.zeros((s.H,s.W,3),np.float32),fw,tr,seed=seed,gain=gain,**e)
    def close_vela(s,q,t,T):
        W,H,K=s.W,s.H,s.K; fw=q.width/LY; o=np.zeros((H,W,3),np.float32)+BASE; near=1-sm(np.log(6.),np.log(60.),np.log(fw)); r=np.hypot(*lens.grid(W,H,1.,(W/2-q.cx)/W,(q.cy-H/2)/W))
        # 遗迹碎丝，直径约 130 光年
        R=65.
        if near<1:
            im,tr=s.sh.draw(fw/R,q.cx,q.cy,0,T); o+=im*(1-near)*1.15*(1-.35*sm(0,1,q.u))
        if near>0:
            j=sm(.95,2.3,t); im=s.wd.draw(fw*3.6,q.cx,q.cy,VAX,t,0,jet=j,N=28); o+=im*.62*near*(.55*sm(.25,.95,t)+.45*sm(.70,1.30,t))*(1-sm(4.9,5.25,t)*.0)
        o=motion(o,q)
        st=s.sky(fw*np.exp(-0.) if fw<3 else fw,11,1.35*(1-sm(0,.3,q.u)),cx=(W/2-q.cx)/W*fw,cy=(q.cy-H/2)/W*fw) if fw>.2 else 0
        o=o+(motion(st,q)*sm(.2,.5,fw) if fw>.2 else 0)
        # 中子星：视半径约 14 千米
        if t<1.4:
            nw=float(np.exp(s.nw(np.clip(t,-.6,1.4)))); pr=nw/W/14.; ph=2*np.pi*SPIN*(t+10); dp=2*np.pi*SPIN*.25/s.ctx.fps; sf=1-sm(.9,1.15,t)
            if 1/pr>.6:
                im,cv=s.ns.draw(pr,W/2,H/2,ph,dp,VAX,mag=.20*sm(0,30,1/pr)*sf,lo=.27,hi=.50,spot=1.6,wd=.0050,limb=.42,pw=1.2,T=t); n2=float(np.exp(s.nw(np.clip(t+.25/s.ctx.fps,-.6,1.4)))/nw)**2; x=lens.zoomblur(np.dstack([im,cv]),n2); o=o*(1-x[...,3:])+x[...,:3]; lens.stars(o,[W/2],[H/2],[C(.55,.75,1.1)*1200*K*K*(1/pr/(300*K))**1.5],1.35/pr) if 1/pr<H else None
                if t<.95: st=s.sky(1.,5,1.0,dens=5); o+=st*(1-cv[...,None])*(1-sm(.6,.95,t))
        # 脉冲星自己：一粒光，随自转微微闪动
        pl=sm(.95,1.25,t)*(1-sm(.0,.5,q.u))
        if pl>0: fl=1+.10*np.cos(2*np.pi*SPIN*t); c=C(.80,.92,1.15)*pl*fl; lens.stars(o,[q.cx],[q.cy],[c*70*K*K],1.0*max(K,.6)); lens.stars(o,[q.cx],[q.cy],[c*60*K*K],5*K); lens.spikes(o,[q.cx],[q.cy],[c*.55*near],W*.012,.8*max(K,.6)) if near>.02 else None
        return o,1-lens.sm(.75,1.1,r*fw/115.) if q.u>0 else np.ones((H,W),np.float32)
    def close_crab(s,q,t,T):
        W,H,K=s.W,s.H,s.K; fw=q.width/LY; ox,oy=(W/2-q.cx)/W*fw,(q.cy-H/2)/W*fw; ex,ey,rot=5.6,4.0,np.radians(-34); far=sm(np.log(2.),np.log(9.),np.log(fw))
        sy=s.sy.draw(fw,q.cx,q.cy,t,ex,ey,rot); gc=sm(np.log(3.4),np.log(7.5),np.log(fw)); gf=1-sm(np.log(5.),np.log(10.),np.log(fw)); im=np.zeros((H,W,3),np.float32); tr=np.ones((H,W),np.float32)
        if gc>0: im,tr=s.sh.draw(fw,q.cx,q.cy,1,t,ex,ey,rot); im=im*gc*(.30+.80*far); tr=1-(1-tr)*gc
        if gf>0: f,k=s.fg.draw(W,H,fw,q.cx,q.cy,t); im=im*(1-(1-k[...,None])*gf)+f*gf; tr=tr*(1-(1-k)*gf)
        rg=[t-a for a in (-1.6,0.,1.6,3.2,4.8,6.4)]; wd=s.wd.draw(fw*1.05,q.cx,q.cy,CAX,t*.8+3,1,jet=1.,rings=[max(a,0.) for a in rg],N=28)
        pulse=sum(np.exp(-a/.35) for a in rg if a>=0); o=sy*(.12+.25*far)*tr[...,None]+wd*(1.05-.35*far)*(.6+.4*tr[...,None])*(1+.5*pulse*(1-far))+im
        tm=np.dstack([tr]*3+[np.ones((H,W),np.float32)]); o=o+s.sky(fw,13,1.5,tm,cx=ox,cy=oy,front=.4)+BASE
        c=C(.86,.95,1.12)*(1+.55*pulse); lens.stars(o,[q.cx],[q.cy],[c*46*K*K],1.0*max(K,.6)); lens.stars(o,[q.cx],[q.cy],[c*60*K*K],5.5*K); lens.spikes(o,[q.cx],[q.cy],[c*.42*(1-sm(0,.4,q.u))+1e-6],W*.012,.8*max(K,.6))
        o=motion(o,q); X,Y=lens.grid(W,H,fw,ox,oy); return o,1-lens.sm(.95,1.35,np.hypot(X/7.,Y/6.)) if q.u>0 else np.ones((H,W),np.float32)
def small(o,w,K,key,g):
    """归位后的遗迹：主曝光里的一小团光"""
    H,W=o.shape[:2]; fw=w/LY
    for n,r,c,I in (('vela',65,C(.55,.62,.62),0. if key=='vela' else 46.),('crab',5,C(.95,.78,.66),0. if key=='vela' else 30.*g)):
        if I<=0: continue
        x,y=POS[n]; X=(x/fw+.5)*W; Y=H/2-y/fw*W; lens.stars(o,[X],[Y],[c*I*K*K],max(r/fw*W*.55,1.0*max(K,.6)))
    return o
make=Remnants
