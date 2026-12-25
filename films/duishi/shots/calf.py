"""幼鲸的眼睛：在定稿的鲸眼场景（eye.py / s14_eye.py）上做减法。眼睛小三成；皮肤还没有划痕和斑点，更匀、更软；先闭着，第一次睁开，瞳孔里落进一点余烬，随后只有星星。"""
import numpy as np, cv2
from shortkit import lens; from shortkit.lens import C; from eye import Eye, sm, waves, scatter
SCALE=.70; FRAME=.10   # 相对母鲸的大小；画面宽（米）
class Calf(Eye):
    def setup(s):
        super().setup(); s.tr=0.; X,Y,px=s.X,s.Y,s.px; B=lambda a,m:cv2.GaussianBlur(a.astype(np.float32),(0,0),m/px,borderType=cv2.BORDER_REFLECT)
        far=np.clip((s.d-.06)/.35,0,1)[...,None]; soft=B(s.base,.16); s.base=(s.base*(1-.66*far)+soft*.66*far)*C(1.10,1.12,1.14)      # 新生的皮肤：细纹、划痕、斑点几乎都没有
        z=s.co[:,2].reshape(X.shape); f=np.clip((s.d-.10)/.5,0,1); s.co[:,2]=(z*(1-.60*f)+B(z,.055)*.60*f).ravel(); s.Zsk=s.Zsk.copy()
        dp=np.maximum(s.d,0); s.dm=B(s.g['dome'],.30); s.low=(s.wu+(1-s.wu)*np.exp(-(dp/.42)**2)).astype(np.float32); s.reach=(s.wu*np.exp(-(dp/2.7)**4)+(1-s.wu)*np.exp(-(dp/.8)**2)).astype(np.float32); s.rim=(.075*np.exp(-(dp/.075)**1.6)+np.clip(-s.d/.10,0,1)*.45).astype(np.float32); s.last=1
    def lid(s,b): # 闭合的眼睑是另一张面：平滑的皮肤盖过眼球，撑起一道软弧，只在两睑相接处有一条细沟；按 b 从睁开的形状过渡过去
        X,Y,px=s.X,s.Y,s.px; y=(Y+s.bd*b).astype(np.float32); r=np.hypot(X,y); zn=s.ze(r); z=s.co[:,2].reshape(X.shape); a=cv2.remap(s.dm,((X-X[0,0])/px).astype(np.float32),((y-Y[0,0])/px).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); c=zn+.17+.08*np.clip(1-r/3.2,0,1); k=.16; zt=np.maximum(a,c)+k*np.log1p(np.exp(-np.abs(a-c)/k))-s.rim
        h=float(sm(b*1.35))*s.reach; z2=z*(1-h)+zt*h; lim=zn+.05+(.08+.10*np.clip(1-r/3.2,0,1))*float(sm(b*1.3))-np.clip(-s.d/.10,0,1)*.45; q=np.clip((3.4-r)/.5,0,1)*(s.d>-.02)*s.low*min(1.,b*3); z2=z2+np.maximum(lim-z2,0)*q; me=s.skin.data; me.vertices.foreach_set('co',np.stack([X,y,z2],-1).astype(np.float32).ravel()); me.update()
    def water(s,d,b=0.): # 与母鲸同一片海、同一套算法，水线低一点，荧光只留一半；b: 眨眼的程度
        X,Y,px,Zs=s.X,s.Y,s.px,s.Zsk; B=lambda a,m:cv2.GaussianBlur(a.astype(np.float32),(0,0),m/px,borderType=cv2.BORDER_REFLECT); h=1.04+.075*np.sin(2*np.pi*d/5.6)+.03*np.sin(2*np.pi*d/3.3)+waves(X,Y,*s.N,s.P,float(d))*.46; dep=h-Zs; dc=np.clip(dep,0,9); gy,gx=np.gradient(B(dep,.05),px); sd=dep/np.clip(np.hypot(gx,gy),.12,3.); Zw=h+.11*np.exp(-dc/.10); un=sm((sd+.012)/.040); wet=np.exp(-np.clip(-dep,0,9)/.30)*(1-un)
        gy,gx=np.gradient(B(h,.06),px); u=(X-dc*.924*gx-X[0,0])/px; v=(Y-dc*.924*gy-Y[0,0])/px; cz=B(scatter(u.astype(np.float32),v.astype(np.float32)),.14); far=s.d>.2; ca=1+un*(np.clip(cz,.4,2.2)-1)*.55+1.5*np.exp(-((sd-.030)/.013)**2)*far*s.nz[0]-.40*np.exp(-((sd-.002)/.014)**2)*far; dk=(un*(1-np.exp(-dc/.62)))[...,None]; me=s.skin.data
        s.set(me,'col',(s.base*(1-dk+dk*C(.07,.36,.70))*ca[...,None]*(1-.25*wet)[...,None]).reshape(-1,3)); s.set(me,'ro',np.clip(.46-.10*wet+.12*b*s.kw,.3,.8)); s.set(me,'glow',B(np.exp(-dc/.22)*s.nz[1]*un,.16)*.005+.0030*(1-np.exp(-dc/1.2))*un); s.set(me,'ct',s.ct0*(1-.5*un)*(1-.86*min(b*2.2,1.)*s.kw))
        m=s.sea.data; m.vertices.foreach_set('co',np.stack([X[::2,::2],Y[::2,::2],Zw[::2,::2]],-1).astype(np.float32).ravel()); s.set(m,'fd',sm((sd[::2,::2]+.012)/.026)); m.update()
    def open(s,t): # 1 闭合，0 睁开：先是一道缝，停一停，再睁开；第 4 秒闭上
        a=1-.42*float(sm((t-.18)/.62))-.58*float(sm((t-.92)/.85)); return max(a,float(sm((t-3.28)/.72)))
    def frame(s,t,w): # t: 剪辑点之后的秒数
        d=t-2.2; b=s.open(t); s.water(d+7.,b); s.lid(b); cm=FRAME*100/SCALE; s.sc.camera.data.ortho_scale=cm
        J=lambda a,z:float(sm((t-a)/z)); f=lambda a,p,q:a*(np.sin(d*p)*.6+np.sin(d*q)*.4); g=1-J(2.12,.13); dx=f(.020,.9,2.1)+.17*g-.05*J(2.95,.10); dy=f(.016,.7,1.6)+.13*g   # 先望着天上那点光，然后目光落定在我们身上
        s.iris.location=(dx,dy,0); s.tap.location=(dx*.8,dy*.8,s.tz); k=float(np.clip(cm/15.5,.06,1.)**.72); pc=s.stars.data; pc.attributes['radius'].data.foreach_set('value',s.sr*k*1.05); pc.attributes['b'].data.foreach_set('value',s.sb*k**-.9*1.9); pc.update_tag(); s.plk.location=(.06*np.sin(d*.5),.05*np.sin(d*.37),0)
        s.em.inputs['Strength'].default_value=s.te*(.10+.75*J(1.5,1.4)); s.sc.render.filepath=s.tmp; s.bpy.ops.render.render(write_still=True); from shortkit import grade; im=grade.load(s.tmp)
        a=(1-J(1.5,1.35))*(1+.25*np.sin(t*7.3)*np.sin(t*4.1))
        if a>1e-3: # 最后一点余烬落进瞳孔。上睑扫过之后才看得见
            X,Y=lens.grid(s.W,s.H,cm); yl=1.52-2.58*b; vis=sm((yl-Y-.03)/.16)*sm((yl-.02)/.35); r=np.hypot(X-dx*.8,Y-dy*.8); q=np.exp(-(r/.055)**2)*.42+np.exp(-(r/.17)**2)*.085+np.exp(-(np.hypot((X-dx)/1.25,Y-dy)/.60)**2)*.030; im=im+(q*vis*a)[...,None].astype(np.float32)*C(1.,.30,.10)
        return (im*(1-J(4.12,.46))).astype(np.float32)
