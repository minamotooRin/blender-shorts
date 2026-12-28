"""尾声。构图不变：星系由中心向外逐一熄灭（离我们越近的越晚亮起，倒着走便先熄），露出整片天空最后的一层，3000 K 的等离子体；
它的明暗是真实的声学振荡：各个尺度的声波按宇宙微波背景的功率谱起伏，按各自的频率缓慢摆动（对比度放大了几千倍）。
第 4 秒光启程，走 138 亿年，波长拉长 1090 倍：琥珀、暗红、熄灭，只剩正中一粒余烬。第 7 秒是全片唯一一次剪辑：同一个位置，一只幼鲸第一次睁开的眼睛。"""
import numpy as np, cv2, scipy.fft as sf
from shortkit import lens; from shortkit.lens import C, blur; from shortkit.stage import Shot
from universe import Disc; from web_core import S
LOOK={'coda':[[0.,{'ev':.5,'contrast':1.18,'sat':1.}],[6.98,{'ev':.5,'contrast':1.18,'sat':1.}],[7.,{'ev':.55,'contrast':1.15,'sat':1.05}]]}
SIMS={'shell2160':{'script':'sims/webshell.py','args':['2160','{cache}/shell2160.npz'],'env':{'DIST':'80,130,210,330,520,850,1400','TH':'14,15,17,20,24,28,34'},'makes':'shell2160.npz'},
 'web_disc':{'script':'sims/web_disc.py','args':['{cache}/shell2160.npz','{cache}/web_disc.npz'],'env':{'GAM':'2.75','GAS':'.30','HALO':'.45','NP':'.011','PA':'.12','GN':'.95','LW':'1.15,1.0,.72,.44,.26,.16,.09'},'makes':'web_disc.npz','needs':['shell2160']},
 'eye_layers':{'script':'sims/eye_layers.py','args':['{cache}/eye_layers.npz'],'makes':'eye_layers.npz','deps':['sims/lidsim.py']},
 'calf_lids':{'script':'sims/calf_lids.py','args':['{cache}/calf_lids.npz'],'makes':'calf_lids.npz','deps':['sims/eye_layers.py','sims/lidsim.py']}}
CUT=7.; sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); N=1440
class Plasma:
    """最后散射面：高斯随机场，功率谱取微波背景温度涨落（大尺度平台、约 1 度的声学峰、小尺度阻尼）；每个波数以声速振荡"""
    def __init__(s):
        r=np.random.default_rng(1090); l=np.hypot(np.fft.fftfreq(N)[:,None],np.fft.rfftfreq(N)[None])*360*N/180; l[0,0]=1; g=lambda m,w,a:a*np.exp(-((l-m)/w)**2)
        Dl=(1500*np.exp(-(l/500)**2)+g(220,95,4900)+g(535,110,1900)+g(810,130,1700))*np.exp(-(l/1150)**2)*(1-.85*np.exp(-(l/32)**2)); A=np.sqrt(Dl)/l; A[0,0]=0; z=lambda:np.fft.rfft2(r.normal(size=(N,N)))
        s.a,s.b=[(z()*A).astype(np.complex64) for _ in range(2)]; s.om=(2*np.pi*l/220/9.).astype(np.float32); s.sd=sf.irfft2(s.a,workers=-1).std()   # 声学峰的周期放慢到 9 秒
    def at(s,t): f=sf.irfft2(s.a*np.cos(s.om*t)+s.b*np.sin(s.om*t),workers=-1); return np.clip(f/s.sd/1.,-3,3).astype(np.float32)
class Coda(Shot):
    def setup(s):
        s.d=Disc(s.W,s.H); s.pl=Plasma(); s.eye=None; n=s.d.n; u=(np.arange(n)+.5)/n*2-1; X,Y=np.meshgrid(u.astype(np.float32),u.astype(np.float32)); s.r=np.hypot(X,Y); r=np.random.default_rng(6)
        q=blur(r.normal(size=(n,n)).astype(np.float32),2.2); q/=q.std(); g=cv2.resize(r.normal(size=(60,60)).astype(np.float32),(n,n),interpolation=cv2.INTER_CUBIC); g/=g.std(); s.off=2.85*s.r**.85+.15*q+.13*g+.12; s.rev=2.75*s.r**.85+.10*g+.62   # 每团星系熄灭的时刻
        s.edge=np.clip((1-s.r)*n/2/3,0,1); T=np.linspace(300,4200,800); s.T=T; s.bb=lens.bbody(np.maximum(T,900.)).astype(np.float32)
        s.bb[T<1400]*=(np.linspace(0,1,int((T<1400).sum()))[:,None]*C(0.,.9,1.)+C(1.,.1,0.)).astype(np.float32); s.bb=(s.bb/s.bb.max(-1,keepdims=True))**C(1.,1.45,1.75)
    def plasma(s,t): # 琥珀色的初光；t>4 时按温度 3000/(1+z) 变红变暗
        u=max(t-4.,0)/2.9; f=cv2.resize(s.pl.at(t),(s.d.n,)*2,interpolation=cv2.INTER_CUBIC); r=s.r; late=np.clip(u*1.12-.30*np.exp(-(r/.16)**2)*S(.35,.9,u)+.16*r*S(.1,.8,u),0,1); T=(2900+190*f)*np.exp(-1.15*late**1.4); I=(1+.105*f)*(1-late)**1.7*.40
        c=np.stack([np.interp(T,s.T,s.bb[:,k]) for k in range(3)],-1).astype(np.float32); return c*(I*s.edge*(.93+.07*np.sqrt(np.clip(1-r*r,0,1))))[...,None].astype(np.float32)
    def sky(s,t):
        if t<=0: return s.d.full()
        I=s.d.mip[0]; a=sm((t-s.off)/.55)[...,None]; I=I*(1-a)*(C(1.,1.,1.)*(1-.6*a)+C(1.25,.62,.35)*.6*a) if t<5.2 else 0*I
        if t>.05: I=I+s.plasma(t)*(sm((t-s.rev)/.95)[...,None])
        o=s.d.full(I.astype(np.float32)); e=S(5.6,6.5,t)*(1-S(6.93,7.03,t))
        if e>0: X,Y=lens.grid(s.W,s.H,1.); r=np.hypot(X,Y); o+=(e*(np.exp(-(r/.0032)**2)*.9+np.exp(-(r/.012)**2)*.10))[...,None]*C(1.,.16,.045)   # 最后一粒余烬
        return o
    def frame(s,t,w):
        if t<CUT: return s.sky(t)
        if t>=11.62: return np.zeros((s.H,s.W,3),np.float32)
        if s.eye is None: from calf import Calf; s.eye=Calf(s.ctx,s.shot)
        return s.eye.frame(t-CUT,w)
make=Coda
