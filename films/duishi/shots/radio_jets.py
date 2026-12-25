"""半人马座 A 与 M87。
半人马座 A：喷流从翘曲的暗尘带里射出，吹成总长约 160 万光年的两片射电瓣，正侧对着镜头。
M87：从黑洞剪影开始，沿着朝镜头而来的那条喷流一路退出，直到整颗巨椭圆星系和它的球状星团，再落进室女座星系团。
主曝光同时张开：星系群连成最初的几缕纤维，把画面交给长城。"""
import numpy as np, cv2
from shortkit import lens; from shortkit.stage import Shot
from closeup import Closeup, over
from gal_field import *; from gal_coma import Coma, XY as CXY; from localgroup import Local; from web_core import Web
from gal_jets import cena, lobes, M87, RG
LOOK={'radio_jets':[[0,{'ev':.35,'contrast':1.12,'sat':1.15}],[9.5,{'ev':.35,'contrast':1.12,'sat':1.15}],[12.,{'ev':.5,'contrast':1.18,'sat':1.}]]}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
S=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
CEN=(414.4-6.9,-3561.5+4.5); VIR=(-1461.9-6.9,-4265.1+4.5); AZ=np.radians(27.); AJ=np.radians(-148.)
class RadioJets(Shot):
    def setup(s):
        c=s.ctx.cache; s.l=Local(s.ctx); s.deep=deep(c); s.coma=Coma(); s.net=Web(s.ctx,lists=('near','mid')); s.m=M87(s.W,s.H)
        s.cu=Closeup(235*KPC,width=[(-.2,21*KPC),(1.,25*KPC),(2.2,62*KPC),(3.2,215*KPC),(4.2,500*KPC),(5.0,600*KPC)],place=[(0,0,0),(1,0,0)],show=(-.1,.75),home=(4.95,5.93),flux=.12,spark=(1.,.84,.70),path=2.)
        q=np.log10; s.cm=Closeup(32*KPC,width=[(5.98,46*RG*KPC),(6.55,74*RG*KPC),(7.05,1700*RG*KPC),(7.7,.02*KPC),(8.3,1.6*KPC),(8.7,6.*KPC),(9.05,58*KPC),(9.7,120*KPC),(10.35,170*KPC)],place=[(6.,.0,.0),(6.7,.0,.0),(8.0,.20,.12),(8.7,.10,.06),(9.4,.0,.0)],show=(5.985,6.0),home=(10.25,11.55),flux=1.1,spark=(1.,.80,.55),path=2.)
    def main(s,t,w):
        W,H,K=s.W,s.H,s.K; fw=w/KPC; o=np.zeros((H,W,3),np.float32); g=S((np.log(fw)-np.log(2.0e4))/1.12); s.deep.paint(o,fw/W,expo(fw)*(1-.80*g)); a=1-S((np.log(fw)-np.log(17000))/.5)
        if a>0: n=np.zeros_like(o); s.l.paint(n,17+t,W,H,K,w); o+=disc(n,15*K,1.62)*a
        c=1-.45*S((np.log(fw)-np.log(2e4))/1.1); s.coma.members(o,fw/W,550+50*min(t,2.),-CXY[0],-CXY[1],K,c*1.25)
        if g>0: o+=s.net.image(fw/1e3)*g   # 与下一段的长城是同一张网
        if t>=s.cu.home[1]: lens.stars(o,[CEN[0]*W/fw+W/2],[H/2-CEN[1]*W/fw],[C(1.,.86,.72)*2.*K*K],.9*max(K,.6))
        if t>=s.cm.home[1]: lens.stars(o,[VIR[0]*W/fw+W/2],[H/2-VIR[1]*W/fw],[C(1.,.80,.55)*17*K*K],1.1*max(K,.6)); lens.stars(o,[VIR[0]*W/fw+W/2],[H/2-VIR[1]*W/fw],[C(1.,.80,.55)*10*K*K],3.2*K)
        return o
    def frame(s,t,w):
        W,H,K=s.W,s.H,s.K; f=s.ctx.film; T=s.shot['t0']+t; dd=.25/s.ctx.fps; q=s.cu.at(t,w,(CEN[0]*KPC,CEN[1]*KPC),W,H,s.ctx.fps); p=s.cm.at(t,w,(VIR[0]*KPC,VIR[1]*KPC),W,H,s.ctx.fps); q=None if q is None or q.done else q; p=None if p is None or p.done else p; fo=max(q.focus if q else 0,p.focus if p else 0)
        dark=p is not None and t<8.95; o=np.zeros((H,W,3),np.float32) if dark else s.main(t,w); dim=1-.72*fo
        if p: dim=min(dim,S((t-8.95)/1.4)); fo=max(fo,1-S((t-9.3)/1.7))
        if fo>.02 and not dark: o=disc(o,12*K*fo,dim)
        o+=C(.0030,.0036,.0062)*(1-S((t-8.)/4.)); o=lens.zoomblur(o,f.width(T+dd)/f.width(T-dd)); sec=np.zeros_like(o)
        if q:
            cw=q.width/KPC; px=cw/W; cx,cy=-(q.cx-W/2)*px,(q.cy-H/2)*px; X,Y=lens.grid(W,H,cw,cx,cy); col=np.zeros((H,W,4),np.float32)
            if cw<900: col=cena(X,Y,1/px,AZ,.02*t)
            ln=min(.05+13.*max(t-1.,0)**1.35+300*S((t-2.)/2.2),232.) if t>=1. else 0.; Ls=(8.*S((t-1.7)/1.2)+242*S((t-2.7)/2.35)) if t>1.7 else 0.; k=2; Xs,Ys=lens.grid(W//k,H//k,cw,cx,cy); lb=cv2.resize(lobes(Xs,Ys,AZ,ln,Ls,t*8.,cw),(W,H),interpolation=cv2.INTER_CUBIC).clip(0); nuc=.0 if t<1 else 1.; e=np.exp(-.0*X); z=col[...,:3]*(1.35-.35*S((cw-100)/500))+lb*(1-.45*col[...,3:]*(cw<120)); lens.stars(z,[q.cx],[q.cy],[C(.9,.9,1.1)*8*K*K*S((t-.95)/.08)],1.1*max(K,.6)); o,sec=over(o,q,z,np.clip(col[...,3]*1.1,0,1),K)
        if p:
            p.shut=.42; cw=p.width/KPC; px=cw/W; cx,cy=-(p.cx-W/2)*px,(p.cy-H/2)*px; z=s.m.frame(cw,cx,cy,t-6.,AJ,K); z*=1+.55*S((np.log10(cw)-1.)/.75); fade=1-.6*S(p.u*1.2); o,se=over(o,p,z*fade,np.zeros((H,W),np.float32),K); sec=sec+se
        o=o+sec; b=np.minimum(o,6); e=1-S((t-10.)/2.); return np.zeros_like(o),o+(lens.blur(b,9*K)*.06+lens.blur(b,45*K)*.045)*e
make=RadioJets
