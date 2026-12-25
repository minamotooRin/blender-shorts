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
@njit(parallel=True,fastmath=True,cache=True)
def wet_skin(wv,wx,wy,cz,gb,K,WL,Zsk,up,ul,zx,zy,ux,uy,dry,d,base,base1,lb,nz0,ct0,cr0,sp0,kw,lid,ls,col,ro,cr,sp,glow,ct,Zw,fd):
    """逐顶点：水漫过皮肤之后的颜色、粗糙度、水膜、荧光，以及水面高度。wv 与皮肤同网格；wx、wy、cz、gb 是隔 K 格取一点的粗网格"""
    h,w=wv.shape; Ex=lambda x:np.exp(-x)
    for i in prange(h):
        a=i/K; i0=int(a); v=a-i0
        for j in range(w):
            b=j/K; j0=int(b); u=b-j0; c00=(1-u)*(1-v); c01=u*(1-v); c10=(1-u)*v; c11=u*v
            gx=wx[i0,j0]*c00+wx[i0,j0+1]*c01+wx[i0+1,j0]*c10+wx[i0+1,j0+1]*c11-zx[i,j]-ux[i,j]*ul; gy=wy[i0,j0]*c00+wy[i0,j0+1]*c01+wy[i0+1,j0]*c10+wy[i0+1,j0+1]*c11-zy[i,j]-uy[i,j]*ul
            dep=WL+wv[i,j]-Zsk[i,j]-up[i,j]*ul; dc=min(max(dep,0.),9.); sd=dep/min(max(np.sqrt(gx*gx+gy*gy),.12),3.)-dry[i,j]; t=min(max((sd+.012)/.040,0.),1.); un=t*t*(3-2*t); wb=np.exp(-min(max(-dep,0.),9.)/.30)*(1-un)
            caz=cz[i0,j0]*c00+cz[i0,j0+1]*c01+cz[i0+1,j0]*c10+cz[i0+1,j0+1]*c11; ca=1+un*(min(max(caz,.4),2.2)-1)*.55
            if d[i,j]>.2 and abs(sd)<.09: ca+=1.5*np.exp(-((sd-.030)/.013)**2)*nz0[i,j]-.40*np.exp(-((sd-.002)/.014)**2)
            dk=un*(1-np.exp(-dc/.62)); m=ca*(1-.25*wb); T=(.07,.36,.70)
            for q in range(3): b0=base[i,j,q]; col[i,j,q]=(b0+(base1[i,j,q]-b0)*lb)*(1-dk+dk*T[q])*m
            k=kw[i,j]; ro[i,j]=min(max(.46-.10*wb+.12*lid*k,.3),.8); cr[i,j]=cr0[i,j]+.20*ls*k; sp[i,j]=sp0[i,j]*(1-.5*ls*k); ct[i,j]=ct0[i,j]*(1-.5*un)*(1-.86*min(lid*2.2,1.)*k)
            glow[i,j]=gb[i0,j0]*c00+gb[i0,j0+1]*c01+gb[i0+1,j0]*c10+gb[i0+1,j0+1]*c11+.0030*(1-np.exp(-dc/1.2))*un
            if i%2==0 and j%2==0: Zw[i//2,j//2]=WL+wv[i,j]+.11*np.exp(-dc/.10); t=min(max((sd+.012)/.026,0.),1.); fd[i//2,j//2]=t*t*(3-2*t)
class Eye(Shot):
    WL,WV,GLOW=1.10,.62,1.   # 水线高度、浪高、荧光
    GRID=('X','Y','Zsk','d','base','base1','ct0','cr','sp','u2','bd','reach','rim','inn','ends','fold','kw','up','dry')   # 逐顶点的数组，取景变化时一起裁
    full=None; kb=None
    def crop(s,cm):
        """只留画面里看得见的皮肤和海水，四周留出投影和次表面散射要用的边。画面每放宽两成换一次网格；其余时候几何不动，Cycles 只同步变了的那一小块"""
        if s.full is None: s.full={k:getattr(s,k) for k in s.GRID}; s.full.update(N=s.N,nz=s.nz,z=s.co[:,2].reshape(s.X.shape)); s.sea_ok=s.g['ok_'].reshape(s.g['Zq'].shape)
        k=int(np.ceil(np.log(max(cm,1.))/np.log(1.2)-1e-6))
        if k==s.kb: return
        s.kb=k; c=1.2**k; F=s.full; X,Y=F['X'][0],F['Y'][:,0]; at=lambda a,v:int(np.clip(np.searchsorted(a,v),0,len(a))); j0,j1=at(X,-c/2-2.4)//2*2,at(X,c/2+1.4); i0,i1=at(Y,-c*.28125-1.4)//2*2,at(Y,c*.28125+1.6); q=(slice(i0,i1),slice(j0,j1)); cut=lambda a:np.ascontiguousarray(a[q])
        # 皮肤上有淡淡的荧光：不把它当光源采样，否则 Cycles 每格都要为几百万个三角形重建光源树，占了大半时间（见 setup）
        for n in s.GRID: setattr(s,n,cut(F[n]))
        s.N,s.nz=[[cut(a) for a in F[n]] for n in ('N','nz')]; s.z=cut(F['z']); s.org=(float(X[0]),float(Y[0])); me=s.bpy.data.meshes; from shortkit.blender import grid_faces
        def swap(o,v,f,at_): # 换掉物体的网格，物体本身和灯光的关联不变
            old=o.data; m=me.new(old.name); m.vertices.add(len(v)); m.vertices.foreach_set('co',v.ravel()); m.loops.add(f.size); m.loops.foreach_set('vertex_index',f.ravel().astype(np.int32)); m.polygons.add(len(f)); m.polygons.foreach_set('loop_start',np.arange(0,f.size,4,dtype=np.int32)); m.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
            for a in at_: m.attributes.new(a,'FLOAT_VECTOR' if a=='col' else 'FLOAT','POINT')
            m.update(calc_edges=True); m.materials.append(old.materials[0]); o.data=m; me.remove(old)
        k=(s.d>-.14).ravel(); f=grid_faces(*s.X.shape); swap(s.skin,np.stack([s.X,s.Y,s.z],-1).reshape(-1,3).astype(np.float32),f[k[f].all(1)],('col','ro','cr','sp','glow','ct')); k=s.sea_ok[i0//2:(i1+1)//2,j0//2:(j1+1)//2]; f=grid_faces(*k.shape); f=f[k.ravel()[f].all(1)]; swap(s.sea,np.stack([s.X[::2,::2],s.Y[::2,::2],s.z[::2,::2]],-1).reshape(-1,3).astype(np.float32),f if len(f) else np.zeros((1,4),np.int32),('fd',)); s.last=s.last if s.last is None else True
        # 每格都要用的缓冲区，和隔四格取一点的粗网格（右边和下边多留一格，插值不越界）
        h,w=s.X.shape; K=4; px=s.px; Bl=lambda a:cv2.GaussianBlur(a,(0,0),.05/px,borderType=cv2.BORDER_REFLECT); (s.zy,s.zx),(s.uy,s.ux)=[[g_.astype(np.float32) for g_ in np.gradient(Bl(a.astype(np.float32)),px)] for a in (s.Zsk,s.up)]
        iy,ix=[np.minimum(np.arange(n//K+2)*K,n-1) for n in (h,w)]; t=lambda a:np.ascontiguousarray(a[np.ix_(iy,ix)]); s.co_=dict(X=(s.X[0,0]+np.arange(len(ix),dtype=np.float32)*K*px)[None].repeat(len(iy),0),Y=(s.Y[0,0]+np.arange(len(iy),dtype=np.float32)*K*px)[:,None].repeat(len(ix),1),N=[t(a) for a in s.N],nz1=t(s.nz[1]),**{k:t(getattr(s,k)) for k in ('Zsk','up','dry','zx','zy','ux','uy')})
        z=lambda *n:np.zeros(n,np.float32); s.out=dict(col=z(h,w,3),v=np.stack([s.X[::2,::2],s.Y[::2,::2],s.z[::2,::2]],-1).astype(np.float32),fd=z((h+1)//2,(w+1)//2),**{k:z(h,w) for k in ('ro','cr','sp','glow','ct')})
    def setup(s):
        q=float(np.clip(s.W/1920,.35,1.))*1.16*min(s.ctx.q,1.); spp=int(os.environ.get('EYE_SPP',24 if s.W>=1500 else 12)); src=(HERE/'s14_eye.py').read_text(encoding='utf-8'); i=src.rindex('\nrender(s,OUT)'); src=src[:i].replace('(dq>-.12)','(dq>-.6)').replace('(Y[::st,::st]<1.)','(Y[::st,::st]<1.4)')
        old=dict(os.environ); os.environ.update({'FW':'18','Q':f'{q:.3f}'}); av=sys.argv; sys.argv=['s14_eye.py','x.exr',str(s.W),str(s.H),str(spp)]; g={'__name__':'eye_scene','__file__':str(HERE/'s14_eye.py')}
        try: exec(compile(src,'s14_eye.py','exec'),g)
        finally: sys.argv=av; os.environ.clear(); os.environ.update(old)
        s.g=g; import bpy; s.bpy=bpy; s.sc=g['s']; s.sc.render.use_persistent_data=True; s.sc.cycles.denoising_use_gpu=True; bpy.data.objects['skin'].data.materials[0].cycles.emission_sampling='NONE'; o=bpy.data.objects; s.skin,s.sea,s.iris,s.tap,s.stars,s.plk=[o[k] for k in ('skin','sea','iris','tapetum','stars','plankton')]; T,X,Y=g['T'],g['X'].astype(np.float32),g['Y'].astype(np.float32); s.X,s.Y=X,Y; s.px=g['px']; from shortkit.noise import fbm
        s.N=[T(X,Y,.12,1),T(X,Y,.25,3),np.clip(.6+.6*T(X,Y,.18,5),0,1.4)]; r=np.random.default_rng(12); P=[]
        for grp,cnt in ((0,40),(1,24)): # 与样张同一组随机数
            for _ in range(cnt): lam=2.2*4.5**r.random() if grp==0 else .55*3.**r.random(); a=np.radians(215+r.normal(0,60 if grp==0 else 70)); k=2*np.pi/lam; P.append((k*np.cos(a),k*np.sin(a),r.uniform(0,6.28),.0036*lam**1.1 if grp==0 else .0016*lam**1.2,.11*np.sqrt(981*k+72*k**3),grp))
        s.P=np.array(P,np.float32); s.Zsk=g['Zsk'].astype(np.float32); s.d=g['d'].astype(np.float32); s.base=(g['col']/((1-g['dk']+g['dk']*C(.07,.36,.70))*g['ca'][...,None]*(1-.25*g['wetb'])[...,None])).astype(np.float32); s.nz=[np.clip(.55+.55*fbm(T,X,Y,.55,3,.6,i0=1),.08,1.6),np.clip(.3+.6*fbm(T,X,Y,.30,3,.6,i0=5),0,1.5)]; s.ct0=(g['cant']*sm((s.d+.02)/.30)).astype(np.float32)
        me=s.skin.data; n=len(me.vertices); a=np.empty(n*3,np.float32); me.vertices.foreach_get('co',a); s.co=a.reshape(-1,3).copy()
        s.ze=g['ze']; s.cr=np.empty(n,np.float32); me.attributes['cr'].data.foreach_get('value',s.cr); s.cr=s.cr.reshape(s.X.shape); s.sp=np.empty(n,np.float32); me.attributes['sp'].data.foreach_get('value',s.sp); s.sp=s.sp.reshape(s.X.shape); s.close(g,fbm); s.last=None
        pc=s.stars.data; n=len(pc.points); s.sr=np.empty(n,np.float32); pc.attributes['radius'].data.foreach_get('value',s.sr); s.sb=np.empty(n,np.float32); pc.attributes['b'].data.foreach_get('value',s.sb); s.em=[x for x in s.tap.data.materials[0].node_tree.nodes if x.type=='EMISSION'][0]; s.te=s.em.inputs['Strength'].default_value; s.tz=s.tap.location.z
        q=s.shot; f=s.ctx.film; a,b=q['t0'],q['t1']+.5
        for _ in range(50): m=(a+b)/2; a,b=(m,b) if f.width(m)<.155 else (a,m)
        s.tr=a-q['t0']; s.tmp=os.path.join(tempfile.gettempdir(),f'eye_{os.getpid()}.exr'); s.last=None
    def close(s,g,fbm): # 闭眼的形状。上睑几乎走完全程，下睑只抬一点，合在眼球下三分之一处一道朝下弯的弧线上
        X,Y,T,px=s.X,s.Y,g['T'],s.px; B=lambda a,m:cv2.GaussianBlur(a.astype(np.float32),(0,0),m/px,borderType=cv2.BORDER_REFLECT); d=s.d; f=sm(d/.28); d=(d*(1-f)+B(d,.24)*f).astype(np.float32); dw=g['dw']-s.d+d; dp=np.maximum(d,0)   # 睑缘最高处是一小段水平线，算出的距离在那里有台阶，拉伸后会成一道竖痕，先抹平
        u=np.clip(g['XR']/2.86,-1,1); y0=g['YR']-g['Y']; yu=g['up']-y0; yl=g['lo']-y0; yc=-y0-.88*(1-u*u)**1.12*(1+.10*u)
        wu=1/(1+np.exp(-np.clip((Y-(yu+yl)/2)/np.minimum(.12,(yu-yl)/12+.004),-40,40))); bd=(-(yu-yc)*np.exp(-(dp/.80)**2)*wu+(yc-yl)*np.exp(-(dp/.72)**2)*(1-wu)).astype(np.float32); f=sm(d/.16); s.bd=(bd*(1-f)+B(bd,.20)*f).astype(np.float32); s.u2=(u*u).astype(np.float32)
        e=sm((np.abs(X)-2.1)/1.)*np.exp(-((Y+.1)/.75)**2); L=.84+.30*e; wu=B(wu,.10); wu=wu+(1-wu)*e*.7; s.kw=np.exp(-(dp/3.2)**2).astype(np.float32); a=g['Zsk']*.24+np.minimum(g['dome'],g['Zsk']+.65)*.76; c=s.ze(np.hypot(X,Y))+.15-.95*dp**1.5; s.dm=B(np.maximum(a,c)+.14*np.log1p(np.exp(-np.abs(a-c)/.14)),.26); tp=sm((1-np.abs(u))/.16); s.eyed=sm((.42-d)/.20).astype(np.float32); s.reach=(wu*np.exp(-(dp/L)**4)+(1-wu)*np.exp(-(dp/1.)**2)).astype(np.float32); s.rim=(tp*(.034*np.exp(-(dp/.038)**1.4)+.012*np.exp(-(dp/.13)**2))).astype(np.float32); s.inn=np.clip(-d/.10,0,1).astype(np.float32)*.45; s.ends=(1-tp).astype(np.float32)
        def fold(c,w,a,p): e=dw-c; return a*np.exp(-(np.sqrt(e*e+(.6*w)**2)-.6*w)/(1.1*w))-p*np.exp(-((e-2.4*w)/(2.*w))**2)-.6*p*np.exp(-((e+2.2*w)/(1.8*w))**2)
        sp=g['span']; h=g['uw']*(fold(.72,.085,.046,.020)*sp(.35,2.6,3)+fold(.52,.050,.026,.008)*sp(-.2,2.2,3)+fold(.36,.035,.017,.004)*sp(.3,1.8,3)+fold(.23,.024,.010,.002)*sp(-.3,1.5,3))+g['lw']*fold(.46,.07,.014,.006)*sp(.2,1.9,3)   # 主褶原地不动，上睑从褶下滑出来；合拢后褶下还有两道浅褶，绕着眼球的弧度走
        for sg,A in ((1,(-30,-9,13,36)),(-1,(-22,6,27))): # 眼角几道极浅的放射细纹
            for a in A: a=np.radians(a); x=X*sg-2.78; y=Y+(.10 if sg>0 else -.01); l=x*np.cos(a)+y*np.sin(a); v=y*np.cos(a)-x*np.sin(a)-.10*l*l*np.sin(a*3); h=h+.005*np.exp(-(v/(.05+.05*np.clip(l,0,2)))**2)*sm(l/.3)*sm((1.5-l)/1.2)
        yc=Y+s.bd; cr=lambda a,b,f,i:sm((.30-np.abs(T(X*a+.10*T(X,yc,.5,i),yc*b,f,i+1)))/.30); wr=np.maximum(cr(.34,1.5,.62,2),.6*cr(.5,1.9,1.2,4))*np.clip(.55+.6*T(X,yc,.28,6),0,1.2)*sm((d-.05)/.20)*np.exp(-(dp/.95)**4)*sm((3.0-np.abs(X))/.9); h=h+.0055*wr   # 皮肤松下来时横向的细皱
        z=s.co[:,2].reshape(X.shape); s.fold=B(h-(z-B(z,.05))*sm((d-.12)/.15)*s.reach,.7*px); mg=(.50*tp*np.exp(-(dp/.050)**1.6)+.12*np.exp(-(dp/.45)**2))[...,None]; s.base1=((s.skin0(g,.32)*(1-.16*wr)[...,None]*(1-mg)+C(.017,.017,.020)*mg)*(1-.30*np.exp(-(dp/.9)**2))[...,None]).astype(np.float32); s.base1=cv2.GaussianBlur(s.base1,(0,0),.75); s.up=(.24*(1-wu)*sm((1.15-dp)/.50)).astype(np.float32); s.seam()
        s.dry=(3.*sm((Y+1.45)/.35)*np.exp(-(dp/1.3)**4)).astype(np.float32)   # 眼角低处不积水；s.up：下睑抬起时把水线往下推；s.base1：合上以后睑缘不再是一圈黑边
    def seam(s): dp=np.maximum(s.d,0); f=np.maximum(np.clip((dp-.5)/.9,0,1),sm(-s.d/.03))[...,None]; s.base1=(s.base1*(1-f)+s.base*f).astype(np.float32)   # 远处的皮肤和睑缘内侧不变
    def skin0(s,g,ln): return g['rampc'](g['alb'],[(0,(.026,.037,.052)),(.45,(.050,.068,.092)),(.75,(.085,.107,.134)),(1,(.13,.155,.18))])*(1+.10*(1-g['upper'])*np.exp(-(g['dp']/1.6)**2))[...,None]*(1-ln*g['lines']-.14*g['pore'])[...,None]
    def set(s,me,k,v): me.attributes[k].data.foreach_set('vector' if k=='col' else 'value',v.astype(np.float32).ravel())
    def water(s,d,lid=0.): # d: 距样张时刻的秒数；lid：眨眼的程度，皮肤被拉平时水膜变薄，高光随之变柔
        K=4; px=s.px; pc=px*K; h,w=s.X.shape; c=s.co_; WL=s.WL+.075*np.sin(2*np.pi*d/5.6)+.03*np.sin(2*np.pi*d/3.3); wc=waves(c['X'],c['Y'],*c['N'],s.P,float(d))*s.WV; ul=float(sm(lid*2.)); G=lambda a,m:cv2.GaussianBlur(a.astype(np.float32),(0,0),m/pc,borderType=cv2.BORDER_REFLECT)   # 波浪、焦散、荧光的光晕都很平滑，隔四格算一次
        wv=cv2.warpAffine(wc,np.float32([[K,0,0],[0,K,0]]),(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); wy,wx=np.gradient(wc,pc); wx,wy=wx.astype(np.float32),wy.astype(np.float32)
        dep=WL+wc-c['Zsk']-c['up']*ul; dpc=np.clip(dep,0,9); q=dpc*2.2*.42; cz=G(scatter(((c['X']-q*wx-c['X'][0,0])/pc).astype(np.float32),((c['Y']-q*wy-c['Y'][0,0])/pc).astype(np.float32)),.14)
        under=sm((dep/np.clip(np.hypot(wx-c['zx']-c['ux']*ul,wy-c['zy']-c['uy']*ul),.12,3.)-c['dry']+.012)/.040); gb=G(np.exp(-dpc/.22)*c['nz1']*under,.16)*np.float32(.010*s.GLOW); o=s.out
        wet_skin(wv,wx,wy,cz,gb,K,float(WL),s.Zsk,s.up,ul,s.zx,s.zy,s.ux,s.uy,s.dry,s.d,s.base,s.base1,float(sm(lid*1.1)),s.nz[0],s.ct0,s.cr,s.sp,s.kw,float(lid),float(sm(lid*1.5)),o['col'],o['ro'],o['cr'],o['sp'],o['glow'],o['ct'],o['v'][...,2],o['fd'])
        me=s.skin.data; [s.set(me,k,o[k]) for k in ('col','ro','cr','sp','glow','ct')]; m=s.sea.data; m.vertices.foreach_set('co',o['v'].ravel()); s.set(m,'fd',o['fd']); m.update()
    def lid(s,b): # b: 0 睁开，1 闭合。闭合的眼睑是另一张面：平滑的皮肤盖过眼球，撑起一道软弧，两睑相接处只有一条细沟；按 b 从睁开的形状过渡过去
        X,Y,px=s.X,s.Y,s.px; y=(Y+s.bd*s.part(b)).astype(np.float32); r=np.hypot(X,y); zn=s.ze(r).astype(np.float32); z=s.z; mu,mv=((X-s.org[0])/px).astype(np.float32),((y-s.org[1])/px).astype(np.float32); a,q=[cv2.remap(k,mu,mv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for k in (s.dm,s.eyed)]; zt=a+.02+.05*np.exp(-(X/2.1)**2-((y+.1)/1.7)**2)-s.rim; inn=s.inn*(1-s.ends*b)
        h=float(sm(b*1.35))*s.reach; z2=z*(1-h)+(zt-inn)*h-s.fold*float(sm(b*1.15)); lim=zn+.05+.05*float(sm(b*1.3))-inn; q=q*(s.d>-.02)*min(1.,b*3);   # 皮肤不许低于角膜
        z2=z2+.06*np.logaddexp(0,(lim-z2)/.06)*q; me=s.skin.data; me.vertices.foreach_set('co',np.stack([X,y,z2],-1).astype(np.float32).ravel()); me.update()
    def part(s,b): return np.clip(b+np.sin(np.pi*b)*(.28*s.u2-.07),0,1)   # 睑裂从两头收拢，中间稍慢，半闭时上睑缘仍是贴着眼球的弧
    def blink(s,t): return float(sm((t-9.65)/.35)*(1-sm((t-10.15)/.70)))   # 第 10 秒合上，停一瞬，慢慢睁开
    def frame(s,t,w):
        d=t-s.tr; cm=w*100; b=s.blink(t); s.crop(cm); s.water(d,b)
        if b>1e-4 or s.last: s.lid(b); s.last=b>1e-4
        s.sc.camera.data.ortho_scale=cm; f=lambda a,p,q:a*(np.sin(d*p)*.6+np.sin(d*q)*.4); dx=f(.028,.83,1.91)+.05*float(sm((t-3.2)/.12)-sm((t-6.1)/.14)); dy=f(.020,.67,1.43)-.03*float(sm((t-3.2)/.12)-sm((t-6.1)/.14)); s.iris.location=(dx,dy,0); s.tap.location=(dx*.8,dy*.8,s.tz)     # 注视中的眼睛也有细微的漂移和一两次小跳动
        k=float(np.clip(w/.155,.06,1.)**.72); pc=s.stars.data; pc.attributes['radius'].data.foreach_set('value',s.sr*k); pc.attributes['b'].data.foreach_set('value',s.sb*k**-.9); pc.update_tag(); s.plk.location=(.06*np.sin(d*.5),.05*np.sin(d*.37),0)
        s.em.inputs['Strength'].default_value=s.te*(1+1.2*np.exp(-max(t+.5,0)/1.1)+1.25*float(sm((t-2.)/3.)*(1-sm((t-5.)/3.6)))); s.sc.render.filepath=s.tmp; s.bpy.ops.render.render(write_still=True); from shortkit import grade; im=grade.load(s.tmp)
        a=.34*float(1-sm((t+.3)/2.3))+(.20+.13*float(sm((t-1.4)/3.6)))*float(1-sm((t-5.)/3.6)) # 开头还是眼底的那片光；第 2 秒起视网膜的光充满瞳孔，一路涨到第 5 秒反光膜最亮，两边对视
        if a>1e-3: X,Y=lens.grid(s.W,s.H,cm); r=np.hypot(X/1.25,Y); T=s.g['T']; m=np.clip(1+.16*T(X,Y,2.6,1)+.13*T(X,Y,7.,2)+.11*T(X,Y,19.,3)+.09*T(X,Y,46.,4),.3,2); im=im*(1+(m-1)*a*1.6)[...,None]+(a*(np.exp(-(r/.60)**2)*.10+np.exp(-(r/.20)**2)*.16+np.exp(-(r/.045)**2)*.9)*m)[...,None]*C(.22,.72,.62)
        return im
@njit(fastmath=True,cache=True)
def scatter(a,b):
    h,w=a.shape; o=np.zeros((h,w),np.float32)
    for i in range(h):
        for j in range(w):
            x=min(max(a[i,j],0.),w-1.01); y=min(max(b[i,j],0.),h-1.01); p=int(x); q=int(y); u=x-p; v=y-q; o[q,p]+=(1-u)*(1-v); o[q,p+1]+=u*(1-v); o[q+1,p]+=(1-u)*v; o[q+1,p+1]+=u*v
    return o
make=Eye
