"""后发座星系团：焦点离开本星系群，落到三亿光年外的星系团上；一千个星系凝聚成形，沿各自的轨道摆动；随后焦点再往后移，落到它身后被引力弯成细弧的星系上。最后归位到它在画面里的真实位置。"""
import numpy as np, cv2
from shortkit import lens; from shortkit.stage import Shot
from closeup import Closeup, over
from gal_field import *; from gal_coma import Coma, XY; from localgroup import Local
LOOK={'coma':{'ev':.35,'contrast':1.12,'sat':1.15}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
S=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
class ComaShot(Shot):
    def setup(s):
        s.l=Local(s.ctx); s.deep=deep(s.ctx.cache); s.c=Coma(); s.cu=Closeup(1500*KPC,width=[(.1,1050*KPC),(3.,1250*KPC),(6.,1480*KPC),(9.3,1900*KPC)],place=[(0,.02,.02),(4,.0,.012),(9.3,.0,.0)],show=(.05,2.3),home=(9.0,10.75),flux=0.)
        R=np.array([2500.,1420.]); s.sp=1250./s.W/1.35; w,h=int(R[0]/s.sp),int(R[1]/s.sp); im=np.zeros((h,w,3),np.float32); G=cat(3000,911,2700.,size=.95,far=1.); G[:,6]*=1.25
        A=cat(9,37,1.,size=1.,far=0.,fe=0.,blue=1.); A[:,:2]=[(-26,-6),(-8,-34),(12,2),(-60,-30),(-28,-52),(30,-40),(-84,20),(64,-70),(-15,60)]; A[:,2]=[2.6,2.2,3.,2.,3.2,1.8,3.4,2.6,3.]; A[:,:2]=A[:,:2]*.62+(-3,-6); A[:,2]*=.50; A[:,8]=.04; A[:,12:15]=C(.60,.80,1.12); A[:,6]=[2.4,2.6,1.9,2.6,1.7,2.4,1.5,1.6,1.6]; A[3,12:15]=(1.1,.5,.2); A[5,12:15]=(1.05,.58,.28); A[6,12:15]=(1.1,.62,.34); draw(im,np.concatenate([G,A]),s.sp); s.src=im
    def lensed(s,X,Y):
        bx,by=s.c.lensmap(X,Y); h,w=s.src.shape[:2]; return cv2.remap(s.src,bx/s.sp+w/2-.5,h/2-by/s.sp-.5,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0)
    def frame(s,t,w):
        W,H,K=s.W,s.H,s.K; fw=w/KPC; f=s.ctx.film; T=s.shot['t0']+t; ma=50.*t; q=s.cu.at(t,w,(XY[0]*KPC,XY[1]*KPC),W,H,s.ctx.fps); fo=q.focus if q else 0.
        o=np.zeros((H,W,3),np.float32); s.deep.paint(o,fw/W,expo(fw)); n=np.zeros_like(o); s.l.paint(n,6+t,W,H,K,w); dl=S((t-.0)/1.6); o+=disc(n,15*K*dl,(1.+2.6*dl)*(1-.55*S((t-8.5)/2.4)))   # 本星系群先失焦成柔和的小圆盘
        if q is None or q.done: s.c.members(o,fw/W,ma,-XY[0],-XY[1],K) if q else None
        else: o=disc(o,11*K*fo,1-.62*fo) if fo>.02 else o
        o+=C(.0030,.0036,.0062); dd=.25/s.ctx.fps; o=lens.zoomblur(o,f.width(T+dd)/f.width(T-dd))
        if q and not q.done:
            cw=q.width/KPC; px=cw/W; cx,cy=-(q.cx-W/2)*px,(q.cy-H/2)*px; a=np.zeros((H,W,3),np.float32); s.c.members(a,px,ma,cx,cy,K); near=1-S((t-.4)/2.55); f2=S((t-6.25)/.75)*(1-S((t-8.6)/.8)); a=disc(a,30*K*near**1.2+3.6*K*f2,1-.22*f2)
            X,Y=lens.grid(W,H,cw,cx,cy); b=s.lensed(X,Y); g=(S((t-1.5)/2.)*.42+.75*S((t-6.4)/.6))*(1-S(q.u*1.6)); b=disc(b,8*K*(1-S((t-6.3)/.7)),g) if g>0 else 0.; m,sec=over(o,q,a+b,np.zeros((H,W),np.float32),K); o=m+sec
        b=np.minimum(o,6); return np.zeros_like(o),o+lens.blur(b,9*K)*.06+lens.blur(b,45*K)*.045
make=ComaShot
