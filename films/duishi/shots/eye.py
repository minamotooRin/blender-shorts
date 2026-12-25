"""鲸的眼睛：把定稿样张 s14_eye.py 的场景搭一次，之后逐帧只改动会动的部分：水面起伏、眼球细微的转动、一次缓慢的眨眼、焦距。
皮肤、虹膜、角膜里的星月都与样张相同；画面宽 15.5 厘米那一刻就是样张。用 Blender Cycles，有显卡就用显卡。"""
import os, sys, tempfile, numpy as np, cv2; from pathlib import Path; from numba import njit, prange
from shortkit import lens; from shortkit.stage import Shot
LOOK={'eye':{'ev':.9,'contrast':1.13,'sat':1.1}}
C=lens.C; sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); HERE=Path(__file__).resolve().parent
@njit(parallel=True,fastmath=True,cache=True)
def waves(X,Y,N1,N2,N3,P,t):
    """样张里的 64 列小波，各按自己的频率前进。P: 波数x 波数y 相位 振幅 频率 组别"""
    h,w=X.shape; o=np.empty((h,w),np.float32); n=len(P)
    for i in prange(h):
        for j in range(w):
            a=0.; b=0.
            for k in range(n):
                c=P[k,3]*np.cos(P[k,0]*X[i,j]+P[k,1]*Y[i,j]+P[k,2]-P[k,4]*t+(.3*N1[i,j] if P[k,5]<.5 else .5*N2[i,j]))
                if P[k,5]<.5: a+=c
                else: b+=c
            o[i,j]=a+b*N3[i,j]
    return o
class Eye(Shot):
    def setup(s):
        q=float(np.clip(s.W/1920,.35,1.))*1.16*min(s.ctx.q,1.); spp=int(os.environ.get('EYE_SPP',24 if s.W>=1500 else 12)); src=(HERE/'s14_eye.py').read_text(encoding='utf-8'); i=src.rindex('\nrender(s,OUT)'); src=src[:i].replace('(dq>-.12)','(dq>-.6)').replace('(Y[::st,::st]<1.)','(Y[::st,::st]<1.4)')
        old=dict(os.environ); os.environ.update({'FW':'18','Q':f'{q:.3f}'}); av=sys.argv; sys.argv=['s14_eye.py','x.exr',str(s.W),str(s.H),str(spp)]; g={'__name__':'eye_scene','__file__':str(HERE/'s14_eye.py')}
        try: exec(compile(src,'s14_eye.py','exec'),g)
        finally: sys.argv=av; os.environ.clear(); os.environ.update(old)
        s.g=g; import bpy; s.bpy=bpy; s.sc=g['s']; o=bpy.data.objects; s.skin,s.sea,s.iris,s.tap,s.stars,s.plk=[o[k] for k in ('skin','sea','iris','tapetum','stars','plankton')]; T,X,Y=g['T'],g['X'].astype(np.float32),g['Y'].astype(np.float32); s.X,s.Y=X,Y; s.px=g['px']; from shortkit.noise import fbm
        s.N=[T(X,Y,.12,1),T(X,Y,.25,3),np.clip(.6+.6*T(X,Y,.18,5),0,1.4)]; r=np.random.default_rng(12); P=[]
        for grp,cnt in ((0,40),(1,24)): # 与样张同一组随机数
            for _ in range(cnt): lam=2.2*4.5**r.random() if grp==0 else .55*3.**r.random(); a=np.radians(215+r.normal(0,60 if grp==0 else 70)); k=2*np.pi/lam; P.append((k*np.cos(a),k*np.sin(a),r.uniform(0,6.28),.0036*lam**1.1 if grp==0 else .0016*lam**1.2,.11*np.sqrt(981*k+72*k**3),grp))
        s.P=np.array(P,np.float32); s.Zsk=g['Zsk'].astype(np.float32); s.d=g['d'].astype(np.float32); s.base=(g['col']/((1-g['dk']+g['dk']*C(.07,.36,.70))*g['ca'][...,None]*(1-.25*g['wetb'])[...,None])).astype(np.float32); s.nz=[np.clip(.55+.55*fbm(T,X,Y,.55,3,.6,i0=1),.08,1.6),np.clip(.3+.6*fbm(T,X,Y,.30,3,.6,i0=5),0,1.5)]; s.ct0=(g['cant']*sm((s.d+.02)/.30)).astype(np.float32)
        me=s.skin.data; n=len(me.vertices); a=np.empty(n*3,np.float32); me.vertices.foreach_get('co',a); s.co=a.reshape(-1,3).copy()
        # 眨眼：睑缘各点到闭合线的距离，随离睑缘的远近衰减，皮肤带着纹理一起被拉下来
        u=np.clip(g['XR']/2.86,-1,1); y0=g['YR']-g['Y']; yu=g['up']-y0; yl=g['lo']-y0; yc=yl+.14*(yu-yl); dp=g['dp']; wu=np.clip(1/(1+np.exp(-(Y-(yu+yl)/2)/.12)),0,1); s.bd=(-(yu-yc)*np.exp(-(dp/1.75)**2)*wu+(yc-yl)*np.exp(-(dp/1.1)**2)*(1-wu)).astype(np.float32); s.bd=cv2.GaussianBlur(s.bd,(0,0),.20/s.px); s.kz=np.exp(-(dp/1.05)**2).astype(np.float32); s.kw=np.exp(-(np.maximum(dp,0)/3.2)**2).astype(np.float32); s.ze=g['ze']; s.zr=s.ze(np.hypot(X,Y)).astype(np.float32); s.wu=wu
        pc=s.stars.data; n=len(pc.points); s.sr=np.empty(n,np.float32); pc.attributes['radius'].data.foreach_get('value',s.sr); s.sb=np.empty(n,np.float32); pc.attributes['b'].data.foreach_get('value',s.sb); s.em=[x for x in s.tap.data.materials[0].node_tree.nodes if x.type=='EMISSION'][0]; s.te=s.em.inputs['Strength'].default_value; s.tz=s.tap.location.z
        q=s.shot; f=s.ctx.film; a,b=q['t0'],q['t1']+.5
        for _ in range(50): m=(a+b)/2; a,b=(m,b) if f.width(m)<.155 else (a,m)
        s.tr=a-q['t0']; s.tmp=os.path.join(tempfile.gettempdir(),f'eye_{os.getpid()}.exr'); s.last=None
    def set(s,me,k,v): me.attributes[k].data.foreach_set('vector' if k=='col' else 'value',v.astype(np.float32).ravel())
    def water(s,d,lid=0.): # d: 距样张时刻的秒数；lid：眨眼的程度，皮肤被拉平时水膜变薄，高光随之变柔
        g=s.g; X,Y,px,Zsk=s.X,s.Y,s.px,s.Zsk; B=lambda a,m:cv2.GaussianBlur(a.astype(np.float32),(0,0),m/px,borderType=cv2.BORDER_REFLECT); WL=1.10+.075*np.sin(2*np.pi*d/5.6)+.03*np.sin(2*np.pi*d/3.3); wv=waves(X,Y,*s.N,s.P,float(d))*.62; dep=WL+wv-Zsk; dpc=np.clip(dep,0,9); gy,gx=np.gradient(B(dep,.05),px); sdw=dep/np.clip(np.hypot(gx,gy),.12,3.); Zw=WL+wv+.11*np.exp(-dpc/.10); under=sm((sdw+.012)/.040); wetb=np.exp(-np.clip(-dep,0,9)/.30)*(1-under)
        gy,gx=np.gradient(B(WL+wv,.06),px); ny,nx=X.shape; a=(X-dpc*2.2*.42*gx-X[0,0])/px; b=(Y-dpc*2.2*.42*gy-Y[0,0])/px; cz=B(scatter(a.astype(np.float32),b.astype(np.float32)),.14); far=s.d>.2; ca=1+under*(np.clip(cz,.4,2.2)-1)*.55+1.5*np.exp(-((sdw-.030)/.013)**2)*far*s.nz[0]-.40*np.exp(-((sdw-.002)/.014)**2)*far
        dk=(under*(1-np.exp(-dpc/.62)))[...,None]; col=s.base*(1-dk+dk*C(.07,.36,.70))*ca[...,None]*(1-.25*wetb)[...,None]; gl=B(np.exp(-dpc/.22)*s.nz[1]*under,.16)*.010; me=s.skin.data
        s.set(me,'col',col.reshape(-1,3)); s.set(me,'ro',np.clip(.46-.10*wetb+.12*lid*s.kw,.3,.8)); s.set(me,'glow',gl+.0030*(1-np.exp(-dpc/1.2))*under); s.set(me,'ct',s.ct0*(1-.5*under)*(1-.86*min(lid*2.2,1.)*s.kw)); m=s.sea.data; v=np.stack([X[::2,::2],Y[::2,::2],Zw[::2,::2]],-1).astype(np.float32); m.vertices.foreach_set('co',v.ravel()); s.set(m,'fd',sm((sdw[::2,::2]+.012)/.026)); m.update()
    def lid(s,b): # b: 0 睁开，1 闭合
        X,Y=s.X,s.Y; y=Y+s.bd*b; z=s.co[:,2].reshape(X.shape); r=np.hypot(X,y); zn=s.ze(r); z2=z+(zn-s.zr)*s.kz*np.minimum(1,b*4); lim=zn+.13+.10*np.clip(1-r/3.2,0,1)-np.clip(-s.d/.10,0,1)*.45; z2=np.where((r<3.4)&(s.d>-.02),np.maximum(z2,mixf(z2,lim,min(1,b*3))),z2); v=np.stack([X,y,z2],-1).astype(np.float32); me=s.skin.data; me.vertices.foreach_set('co',v.ravel()); me.update()
    def blink(s,t): return float(sm((t-8.55)/1.45)*(1-sm((t-10.)/1.65)))
    def frame(s,t,w):
        d=t-s.tr; cm=w*100; b=s.blink(t); s.water(d,b)
        if b>1e-4 or s.last: s.lid(b); s.last=b>1e-4
        s.sc.camera.data.ortho_scale=cm; f=lambda a,p,q:a*(np.sin(d*p)*.6+np.sin(d*q)*.4); dx=f(.028,.83,1.91)+.05*float(sm((t-3.2)/.12)-sm((t-6.1)/.14)); dy=f(.020,.67,1.43)-.03*float(sm((t-3.2)/.12)-sm((t-6.1)/.14)); s.iris.location=(dx,dy,0); s.tap.location=(dx*.8,dy*.8,s.tz)     # 注视中的眼睛也有细微的漂移和一两次小跳动
        k=float(np.clip(w/.155,.06,1.)**.72); pc=s.stars.data; pc.attributes['radius'].data.foreach_set('value',s.sr*k); pc.attributes['b'].data.foreach_set('value',s.sb*k**-.9); pc.update_tag(); s.plk.location=(.06*np.sin(d*.5),.05*np.sin(d*.37),0)
        s.em.inputs['Strength'].default_value=s.te*(1+1.2*np.exp(-max(t+.5,0)/1.1)+1.25*float(sm((t-2.)/3.)*(1-sm((t-5.)/3.6)))); s.sc.render.filepath=s.tmp; s.bpy.ops.render.render(write_still=True); from shortkit import grade; im=grade.load(s.tmp)
        a=.55*float(1-sm((t+.3)/2.4))+.34*float(sm((t-2.)/1.5)*(1-sm((t-3.7)/3.2))) # 开头还是眼底的那片光；第 2 秒起视网膜的光充满瞳孔，第 5 秒反光膜最亮，两边对视
        if a>1e-3: X,Y=lens.grid(s.W,s.H,cm); r=np.hypot(X/1.25,Y); T=s.g['T']; m=np.clip(1+.16*T(X,Y,2.6,1)+.13*T(X,Y,7.,2)+.11*T(X,Y,19.,3)+.09*T(X,Y,46.,4),.3,2); im=im*(1+(m-1)*a*1.6)[...,None]+(a*(np.exp(-(r/.60)**2)*.10+np.exp(-(r/.20)**2)*.16+np.exp(-(r/.045)**2)*.9)*m)[...,None]*C(.22,.72,.62)
        return im
mixf=lambda a,b,t:a+(np.maximum(a,b)-a)*t
@njit(fastmath=True,cache=True)
def scatter(a,b):
    h,w=a.shape; o=np.zeros((h,w),np.float32)
    for i in range(h):
        for j in range(w):
            x=min(max(a[i,j],0.),w-1.01); y=min(max(b[i,j],0.),h-1.01); p=int(x); q=int(y); u=x-p; v=y-q; o[q,p]+=(1-u)*(1-v); o[q,p+1]+=u*(1-v); o[q+1,p]+=(1-u)*v; o[q+1,p+1]+=u*v
    return o
make=Eye
