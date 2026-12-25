"""宇宙网与爱因斯坦环：物质沿冷蓝的纤维流向暖金的节点。宇宙马蹄铁（离轴 16.3 度，57 亿光年）进入画面后，用长焦在同一格里再曝光一次：
前景的巨大椭圆星系把身后一个蓝色星系拉成近乎完整的环。成像按奇异等温椭球透镜方程逐像素计算，焦点由前景移到背景时环才清晰、合拢。
归位时特写缩回它在网里的真实位置。"""
import numpy as np, cv2
from shortkit import lens; from shortkit.lens import C, blur; from shortkit.stage import Shot; from web_core import *; from closeup import Closeup, defocus, over
LOOK={'web_ring':{'ev':.5,'contrast':1.18}}
SIMS={'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
POS=(-508.7*MPC,-235.7*MPC); SEC=2.5e20      # 真实位置；特写里 1 角秒对应的米数（约 8 千秒差距，共动）
TH,QL,PA=5.,.86,np.radians(25.)              # 爱因斯坦半径（角秒）、透镜椭率与方位
def put(img,scale,cx,cy,W,H): # 把一张 W×H 的图缩小后放到画面里，中心在 (cx,cy)
    k=max(int(np.floor(1/scale)),1); 
    if k>1: img=cv2.resize(img,(max(W//k,2),max(H//k,2)),interpolation=cv2.INTER_AREA)
    h,w=img.shape[:2]; s=scale*W/w; return cv2.warpAffine(img,np.float32([[s,0,cx-.5-s*(w-1)/2],[0,s,cy-.5-s*(h-1)/2]]),(W,H),flags=cv2.INTER_LINEAR)
class Ring:
    """透镜特写。单位角秒"""
    def __init__(s,W,H):
        s.W,s.H=W,H; s.K=W/1920; r=np.random.default_rng(5); s.fv=64.; n=int(2.1*W); s.tn=(n*9//16,n); s.tpx=s.fv/n; G=lens.deepfield(9000,21,s.fv,s.fv*9/16); G[:,2]*=.036; G[:,6]*=.115; big=G[:,2]>.14; G[big,2]*=.7; s.tex=np.zeros((*s.tn,3),np.float32); lens.galaxies(s.tex,G,s.tpx)
        F=lens.deepfield(230,8,s.fv,s.fv*9/16); F[:,2]*=.085; F[:,6]*=.11; F[:,7:10]=np.where(r.random(230)[:,None]<.75,C(1.,.62,.33),C(.95,.86,.85)); F[:,10]=1; F=F[np.hypot(F[:,0],F[:,1])>2.6]; s.F=F
        s.kn=np.concatenate([r.normal(0,.17,(18,2)),r.uniform(.014,.038,(18,1)),r.pareto(1.5,(18,1))*.6+.5],1)
    def alpha(s,X,Y): # 奇异等温椭球的偏折角，加一点软化核心
        c,n=np.cos(PA),np.sin(PA); x=X*c+Y*n; y=-X*n+Y*c; f=np.sqrt(1-QL*QL); p=np.sqrt(QL*QL*(x*x+.015)+y*y)+1e-6; ax=TH*np.sqrt(QL)/f*np.arctan(f*x/p); ay=TH*np.sqrt(QL)/f*np.arctanh(np.clip(f*y/p,-.9999,.9999)); return ax*c-ay*n,ax*n+ay*c
    def source(s,u,v,soft): # 背景里的蓝色造星星系：倾斜的盘、两条旋臂、若干造星团块
        c,n=np.cos(.7),np.sin(.7); a=u*c+v*n; b=(-u*n+v*c)/.58; q=np.sqrt(a*a+b*b)+1e-4; z=np.sqrt(1+(soft/.12)**2); q_=np.sqrt(q*q+soft*soft*.4); arm=1+.75*np.cos(2*np.arctan2(b,a)-2.6*np.log(q_+.04))*np.clip(q_/.10,0,1); I=np.exp(-q_/.12)*np.clip(arm,.15,2)*.80; o=(I/z)[...,None]*C(.34,.62,1.15)+(np.exp(-q_/.045)*.9/z)[...,None]*C(1.,.82,.66)
        for x,y,r,A in s.kn: w=np.sqrt(r*r+soft*soft); d=((u-x)**2+(v-y)**2)/(2*w*w); o+=(A*.55*(r/w)**1.3*np.exp(-np.minimum(d,30)))[...,None]*C(.45,.72,1.25)
        return o
    def image(s,width,cx,cy,beta,soft,fg_soft,edge=0.):
        """width 角秒；cx,cy 像素；beta 源的位置；soft 源面失焦"""
        W,H,K=s.W,s.H,s.K; far=width>30.; w0=60. if far else width; px=w0/W; c0=(W/2,H/2) if far else (cx,cy); X,Y=np.meshgrid(((np.arange(W)+.5-c0[0])*px).astype(np.float32),((c0[1]-np.arange(H)-.5)*px).astype(np.float32)); ax,ay=s.alpha(X,Y); bx,by=X-ax,Y-ay
        o=cv2.remap(s.tex,(bx/s.tpx+s.tn[1]/2-.5).astype(np.float32),(s.tn[0]/2-by/s.tpx-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)*lens.sm(2.2,5.2,np.hypot(X,Y))[...,None]
        o=o+s.source(bx-beta[0],by-beta[1],soft)*1.25
        if soft>.02: o=blur(o,soft*3.4/px*.35)
        f=np.zeros_like(o); lens.galaxies(f,s.F,px,(W/2-c0[0])*px,(c0[1]-H/2)*px); c,n=np.cos(PA),np.sin(PA); a=X*c+Y*n; b=(-X*n+Y*c)/QL; q=np.sqrt(a*a+b*b+.004)
        f+=(np.exp(-7.67*((q/2.3)**.25-1))*.085)[...,None]*C(1.,.60,.30)+(np.exp(-q/7.5)*.030)[...,None]*C(1.,.58,.36)
        for x,y,e,A in ((2.35,-1.1,.34,.55),(-1.5,2.9,.24,.4),(-3.6,-.9,.20,.35),(.6,-3.3,.16,.35)): d=np.hypot(X-x,(Y-y)*1.2); f+=(A*np.exp(-3.67*(np.sqrt(d/e+.01)-1))*.45)[...,None]*C(1.,.62,.33)
        if fg_soft>0: f=blur(f,fg_soft*K)
        o=o+f; l=o.max(-1,keepdims=True)+1e-6; o=o*(3.2*(1-np.exp(-l/3.2))/l)+C(.0022,.0028,.0056); R=np.hypot(X,Y); cov=1-lens.sm(15.5-6.5*edge,24.-8.*edge,R)
        if far: g=w0/width; o,cov=put(o*cov[...,None],g,cx,cy,W,H),put(cov,g,cx,cy,W,H); return o,cov
        return o*cov[...,None],cov
class WebRing(Shot):
    def setup(s):
        s.web=Web(s.ctx,lists=('mid','wide'),flow=True); s.ring=None
        s.cu=Closeup(size=9.*SEC,width=[(5.4,11*SEC),(6.6,14.5*SEC),(8.5,21*SEC),(9.4,24.5*SEC)],place=[(5.4,-.02,.0),(9.3,.0,.0)],show=(5.55,6.5),home=(9.3,10.7),flux=.55,spark=(1.,.72,.42))
    def main(s,t,w):
        m=w/MPC; o=s.web.image(m,flow=(t+2.,1.-.35*S(4,11,t))); K=s.K; x,y=POS[0]/w*s.W+s.W/2,s.H/2-POS[1]/w*s.W; k=S(4.9,5.5,t)*(1-S(5.7,6.2,t))*1.6+(S(10.65,10.75,t)*(1.2+1.6*np.exp(-max(t-10.7,0)/.25)))   # 特写开始前，它先在原处亮起一粒光
        if k>0: o=np.ascontiguousarray(o); c=C(1.,.72,.42)*k*K*K*9; lens.stars(o,[x],[y],[c],.8*max(K,.6)); lens.stars(o,[x],[y],[c*.8],3.2*K)
        return o
    def shoot(s,t):
        f=s.ctx.film; T=s.shot['t0']+t; w=f.width(T); d=.25/s.ctx.fps; o=lens.zoomblur(s.main(t,w).astype(np.float32),f.width(T+d)/f.width(T-d)); q=s.cu.at(t,w,POS,s.W,s.H,s.ctx.fps)
        if q and not q.done:
            s.ring=s.ring or Ring(s.W,s.H); u=S(5.7,8.5,t); be=(.95-.77*u,.62-.50*u); soft=.34*(1-S(6.3,8.3,t))**1.2; o=defocus(o,7*s.K*q.focus,1-.5*q.focus); q.shut=.5; col,cov=s.ring.image(q.width/SEC,q.cx,q.cy,be,soft,1.1*S(6.8,8.2,t)*(1-q.u),S(0,.12,q.u)); a,b=over(o,q,col,cov,s.K); o=a+b
        return (o*(1-S(11.0,11.28,t))).astype(np.float32)     # 下一段的声音在 11.0 秒切断，画面随之沉下去
    def frame(s,t,w): return s.main(t,w)
make=WebRing
