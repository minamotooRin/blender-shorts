"""幼鲸的眼睛：和母鲸同一只眼睛、同一片海水（gaze.py），小三成，皮肤更光洁。先闭着，第一次睁开，瞳孔里落进一点余烬，随后只有月光和星星。
眼睑由 sims/calf_lids.py 渲成十二个姿势，相邻两个之间顺着皮肤的移动推着走，所以是连续地滑开。"""
import numpy as np, cv2
from shortkit import lens; from shortkit.lens import C; from shortkit.stage import Shot; from gaze import Gaze, Layer, GAIN, sm
SCALE=.70; FRAME=.10   # 相对母鲸的大小；画面宽（米）
class Calf(Shot):
    def setup(s): s.g=Gaze(s.ctx.cache); net=s.g.dapple; s.g.dapple=lambda x,y,t:1+(lens.blur(net(x,y,t),.22/float(x[0,1]-x[0,0]))-1)*.75; z=np.load(s.ctx.cache/'calf_lids.npz'); s.cm=float(z['cm']); s.L=[Layer(a,s.cm) for a in z['skin']]; s.at=z['open']; s.fw,s.bk=z['fw'],z['bk']
    def open(s,t): # 1 闭合，0 睁开：先是一道颤动的缝，迟疑一下，再慢慢睁开；第 4 秒闭上
        a=1-.30*float(sm((t-.06)/.52))-.70*float(sm((t-.52)/1.08)); a+=float(sm((t-.12)/.3)*(1-sm((t-.95)/.5)))*(.030*np.sin(2*np.pi*3.3*t)+.018*np.sin(2*np.pi*5.7*t+1.)); return float(np.clip(max(a,float(sm((t-3.65)/.35))),0,1))
    def lids(s,o,x,y,px): # o: 睁开的程度
        k=int(np.clip(np.searchsorted(s.at,o,side='right')-1,0,len(s.at)-2)); a=float(np.clip((o-s.at[k])/(s.at[k+1]-s.at[k]),0,1)); h,w=s.fw.shape[1:3]; c=s.cm/w
        def back(F,m): # 这一点的皮肤在那个姿势里原本在哪儿
            u,v=x,y
            if m<1e-3: return u,v
            for _ in range(3): d=cv2.remap(F,(u/c+w/2-.5).astype(np.float32),(h/2-v/c-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*m; u,v=(x-d[...,0]).astype(np.float32),(y-d[...,1]).astype(np.float32)
            return u,v
        A=s.L[k](*back(s.fw[k],a),px)*(1-a) if a<.999 else 0; B=s.L[k+1](*back(s.bk[k],1-a),px)*a if a>.001 else 0; return A+B
    def frame(s,t,w): # t: 剪辑点之后的秒数
        d=t-2.2; T=s.shot['t0']+7+t; cm=FRAME*100/SCALE; px=cm/s.W; x,y=lens.grid(s.W,s.H,cm); x,y=x.astype(np.float32),y.astype(np.float32); J=lambda a,z:float(sm((t-a)/z)); f=lambda a,p,q:a*(np.sin(d*p)*.6+np.sin(d*q)*.4)
        g=1-J(2.12,.13); dx=f(.020,.9,2.1)+.17*g-.05*J(2.95,.10); dy=f(.016,.7,1.6)+.13*g   # 先望着天上那点光，然后目光落定在我们身上
        o=1-s.open(t); S=s.lids(o,x,y,px); al=np.clip(S[...,3],0,1); S=S[...,:3]; m=(1-al)*sum(np.exp(-(((x-u)/.55)**2+((y-.055*u)/.35)**2)**2) for u in (-2.62,2.62))*float(sm((.42-o)/.36))
        if m.max()>1e-3: b=lens.blur(np.concatenate([S,al[...,None]],-1),.10/px); S=S+(b[...,:3]/np.maximum(b[...,3:],.05)*.8)*m[...,None]; al=al+m      # 快合上时两头剩下的小缝，由旁边的皮肤盖住
        sh=np.clip(lens.blur(al,.13/px),0,1); E=s.g._pile(s.g.ey,x-np.float32(dx),y-np.float32(dy),px)*(1-.62*sh**1.3)[...,None]*(.35+.65*J(.9,1.6))+s.g.reflect(x,y,px,T,1.)*((1-.55*sh)*(.55+.45*J(1.2,1.6)))[...,None]
        lit=.24+.76*J(0.,1.6)      # 从一粒余烬剪过来，先是幽暗的蓝，随着眼睛睁开，天光慢慢亮起来
        a=(1-J(1.5,1.35))*(1+.25*np.sin(t*7.3)*np.sin(t*4.1))
        if a>1e-3: r=np.hypot(x-dx,y-dy); q=np.exp(-(r/.055)**2)*.42+np.exp(-(r/.17)**2)*.085+np.exp(-(np.hypot((x-dx)/1.25,y-dy)/.60)**2)*.030; E=E+(q*a/lit**.8)[...,None].astype(np.float32)*C(1.,.30,.10)      # 最后一点余烬落进瞳孔，上睑扫过之后才看得见
        return s.g.sea((S+np.maximum(E,0)*(1-al)[...,None])*GAIN,cm,T,al)*(lit*(1-J(4.12,.46)))
