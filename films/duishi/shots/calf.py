"""幼鲸的眼睛：在定稿的鲸眼场景（eye.py / s14_eye.py）上做减法。眼睛小三成；皮肤同样深、同样湿润，还没有划痕和斑点；先闭着，第一次睁开，瞳孔里落进一点余烬，随后只有星星。"""
import numpy as np
from shortkit import lens; from shortkit.lens import C; from eye import Eye, sm
SCALE=.70; FRAME=.10   # 相对母鲸的大小；画面宽（米）
class Calf(Eye):
    WL,WV,GLOW=1.04,.46,.5
    def skin0(s,g,ln): return super().skin0({**g,'alb':np.clip(g['alb']+.018+.012*g['mid'],0,1)},.13)*C(1.04,1.05,1.06)
    def setup(s):
        super().setup(); s.tr=0.; s.co0=s.co.copy(); s.skin1(s.g); s.last=1
    def skin1(s,g):
        dp=g['dp']; mg=(.80*np.exp(-(dp/.085)**1.6)+.40*np.exp(-(dp/.55)**2))[...,None]; s.base=(s.skin0(g,.13)*(1-mg)+C(.017,.017,.020)*mg).astype(np.float32); s.seam()   # 新生的皮肤：同样的深色与水光，没有划痕和斑点，细纹浅一半
        z=s.co0[:,2].reshape(s.X.shape); s.co[:,2]=(z+.0014*g['mark']-.0012*g['spot']+.0006*g['lines']).ravel()
    def open(s,t): # 1 闭合，0 睁开：先是一道颤动的缝，迟疑一下，再慢慢睁开；第 4 秒闭上
        a=1-.30*float(sm((t-.06)/.52))-.70*float(sm((t-.52)/1.08)); a+=float(sm((t-.12)/.3)*(1-sm((t-.95)/.5)))*(.030*np.sin(2*np.pi*3.3*t)+.018*np.sin(2*np.pi*5.7*t+1.)); return float(np.clip(max(a,float(sm((t-3.65)/.35))),0,1))
    def frame(s,t,w): # t: 剪辑点之后的秒数
        d=t-2.2; b=s.open(t); cm=FRAME*100/SCALE; s.crop(cm); s.water(d+7.,b); s.lid(b); s.sc.camera.data.ortho_scale=cm
        J=lambda a,z:float(sm((t-a)/z)); f=lambda a,p,q:a*(np.sin(d*p)*.6+np.sin(d*q)*.4); g=1-J(2.12,.13); dx=f(.020,.9,2.1)+.17*g-.05*J(2.95,.10); dy=f(.016,.7,1.6)+.13*g   # 先望着天上那点光，然后目光落定在我们身上
        s.iris.location=(dx,dy,0); s.tap.location=(dx*.8,dy*.8,s.tz); k=float(np.clip(cm/15.5,.06,1.)**.72); pc=s.stars.data; pc.attributes['radius'].data.foreach_set('value',s.sr*k*1.05); pc.attributes['b'].data.foreach_set('value',s.sb*k**-.9*1.9); pc.update_tag(); s.plk.location=(.06*np.sin(d*.5),.05*np.sin(d*.37),0)
        s.em.inputs['Strength'].default_value=s.te*(.10+.75*J(1.5,1.4)); s.sc.render.filepath=s.tmp; s.bpy.ops.render.render(write_still=True); from shortkit import grade; im=grade.load(s.tmp)
        a=(1-J(1.5,1.35))*(1+.25*np.sin(t*7.3)*np.sin(t*4.1))
        if a>1e-3: # 最后一点余烬落进瞳孔。上睑扫过之后才看得见
            X,Y=lens.grid(s.W,s.H,cm); bc=b-.07*np.sin(np.pi*b); yl=1.55-2.44*bc; vis=sm((yl-Y-.03)/.16)*sm((Y+1.44-.58*bc)/.16)*sm((yl-.02)/.35); r=np.hypot(X-dx*.8,Y-dy*.8); q=np.exp(-(r/.055)**2)*.42+np.exp(-(r/.17)**2)*.085+np.exp(-(np.hypot((X-dx)/1.25,Y-dy)/.60)**2)*.030; im=im+(q*vis*a)[...,None].astype(np.float32)*C(1.,.30,.10)
        return (im*(1-J(4.12,.46))).astype(np.float32)
