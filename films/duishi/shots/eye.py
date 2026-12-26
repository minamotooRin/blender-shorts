"""鲸的眼睛：把定稿样张 s14_eye.py 的场景搭一次，之后逐帧只改动会动的部分：水面起伏、眼球细微的转动、一次缓慢的眨眼、焦距。
皮肤、虹膜、角膜里的星月都与样张相同。画面一直放宽到半米：眼睛四周用细网格，外圈用粗网格缝在一起，水面在第 12 秒前后开始退下去。用 Blender Cycles，有显卡就用显卡。"""
import os, sys, tempfile, numpy as np, cv2; from pathlib import Path; from numba import njit, prange
from shortkit import lens; from shortkit.stage import Shot; import eyeskin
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
def wet_skin(wv,wx,wy,cz,gb,x0,y0,k0,WL,Zsk,up,ul,zx,zy,ux,uy,dry,d,base,base1,lb,nz0,ct0,cr0,sp0,kw,kl,lid,ls,col,ro,cr,sp,glow,ct):
    """逐顶点：水漫过皮肤之后的颜色、粗糙度、水膜、荧光。波浪一类平滑的量（wv wx wy cz gb）来自整个画面共用的粗网格，本块第 (i,j) 个顶点落在粗网格的 (y0+i·k0, x0+j·k0)"""
    h,w=Zsk.shape; H,W=wv.shape; Ex=lambda x:np.exp(-x)
    for i in prange(h):
        a=min(max(y0+i*k0,0.),H-1.001); i0=int(a); v=a-i0
        for j in range(w):
            b=min(max(x0+j*k0,0.),W-1.001); j0=int(b); u=b-j0; c00=(1-u)*(1-v); c01=u*(1-v); c10=(1-u)*v; c11=u*v; S=lambda f:f[i0,j0]*c00+f[i0,j0+1]*c01+f[i0+1,j0]*c10+f[i0+1,j0+1]*c11
            gx=S(wx)-zx[i,j]-ux[i,j]*ul; gy=S(wy)-zy[i,j]-uy[i,j]*ul; dep=WL+S(wv)-Zsk[i,j]-up[i,j]*ul; dc=min(max(dep,0.),9.); sd=dep/min(max(np.sqrt(gx*gx+gy*gy),.12),3.)-dry[i,j]; t=min(max((sd+.012)/.040,0.),1.); un=t*t*(3-2*t); wb=np.exp(-min(max(-dep,0.),9.)/.30)*(1-un)
            ca=1+un*(min(max(S(cz),.4),2.2)-1)*.55
            if d[i,j]>.2 and abs(sd)<.09: ca+=1.5*np.exp(-((sd-.030)/.013)**2)*nz0[i,j]-.40*np.exp(-((sd-.002)/.014)**2)
            dk=un*(1-np.exp(-dc/.80)); m=ca*(1-.25*wb); T=(.07,.36,.70)
            for q in range(3): b0=base[i,j,q]; col[i,j,q]=(b0+(base1[i,j,q]-b0)*lb)*(1-dk+dk*T[q])*m
            k=kw[i,j]; ro[i,j]=min(max(.46-.10*wb+.12*lid*k,.3),.8); e=min(lid*2.,1.)*kl[i,j]; cr[i,j]=cr0[i,j]+(.24-cr0[i,j])*e+.05*ls*k; sp[i,j]=sp0[i,j]*(1-.5*ls*k); ct[i,j]=(ct0[i,j]+(.55-ct0[i,j])*e)*(1-.5*un)*(1-.35*min(lid*2.2,1.)*k)
            glow[i,j]=S(gb)+.0030*(1-np.exp(-dc/1.2))*un
@njit(parallel=True,fastmath=True,cache=True)
def sea_top(wv,wx,wy,x0,y0,k0,WL,Zsk,up,ul,zx,zy,ux,uy,dry,Zw,fd): # 水面的高度（贴着皮肤处微微爬高），和它在哪里收住
    h,w=Zsk.shape; H,W=wv.shape
    for i in prange(h):
        a=min(max(y0+i*k0,0.),H-1.001); i0=int(a); v=a-i0
        for j in range(w):
            b=min(max(x0+j*k0,0.),W-1.001); j0=int(b); u=b-j0; c00=(1-u)*(1-v); c01=u*(1-v); c10=(1-u)*v; c11=u*v; S=lambda f:f[i0,j0]*c00+f[i0,j0+1]*c01+f[i0+1,j0]*c10+f[i0+1,j0+1]*c11
            gx=S(wx)-zx[i,j]-ux[i,j]*ul; gy=S(wy)-zy[i,j]-uy[i,j]*ul; z=WL+S(wv); dep=z-Zsk[i,j]-up[i,j]*ul; sd=dep/min(max(np.sqrt(gx*gx+gy*gy),.12),3.)-dry[i,j]; t=min(max((sd+.012)/.026,0.),1.); fd[i,j]=t*t*(3-2*t); Zw[i,j]=z+.11*np.exp(-min(max(dep,0.),9.)/.10)
class Piece: # 一块皮肤网格和它逐顶点的数组
    pass
class Eye(Shot):
    PUP=(1.36,1.02)
    WL,WV,GLOW=1.10,.62,1.   # 水线高度、浪高、荧光
    WIDE,YOUNG=1,0           # 画面会放宽到核心一块之外；新生的皮肤
    CORE=('X','Y','z','Zsk','d','base','base1','ct0','cr','sp','nz0','kw','kl','up','dry','zx','zy','ux','uy','u2','bd','reach','rim','inn','ends','fold'); RING=CORE[:19]
    kb=None
    def ebb(s,t): return 9.6*max((t-11.8)/5.,0.)**2     # 涌浪退下去：将近第 12 秒起水面越降越快，拉到半个头之前整张脸都露了出来（厘米）
    def swap(s,o,v,f,at_,tris=None): # 换掉物体的网格，物体本身和灯光的关联不变
        me=s.bpy.data.meshes; old=o.data; m=s.g['fill'](me.new(old.name),v,f,tris,{k:None for k in at_}); m.materials.append(old.materials[0]); o.data=m; me.remove(old)
    def cut(s,F,c,st): # 从整块里裁出画面用得到的部分，四周留出投影和次表面散射要用的边；st: 隔几个点取一个。c 为 0 时整块都要
        X,Y=F.X[0],F.Y[:,0]; c=c or 999.; at=lambda a,v:int(np.clip(np.searchsorted(a,v),0,len(a))); j0,j1=at(X,-c/2-2.4)//st*st,at(X,c/2+1.4); i0,i1=at(Y,-c*.28125-1.4)//st*st,at(Y,c*.28125+1.6); q=(slice(i0,i1,st),slice(j0,j1,st)); p=Piece(); [setattr(p,k,np.ascontiguousarray(getattr(F,k)[q])) for k in F.names]; p.px=F.px*st; h,w=p.X.shape; z=lambda *n:np.zeros(n,np.float32); p.out=dict(col=z(h,w,3),**{k:z(h,w) for k in ('ro','cr','sp','glow','ct')}); return p
    def pick(s,k,x,y): # 任意位置取值：核心一块里用细的，外面用外圈的
        f=lambda F:cv2.remap(getattr(F,k),((x-F.X[0,0])/F.px).astype(np.float32),((y-F.Y[0,0])/F.px).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        a=f(s.F0)
        if s.F1 is None: return a
        m=(np.abs(x)<s.F0.hx-.03)&(np.abs(y)<s.F0.hy-.03); return np.where(m,a,f(s.F1)).astype(np.float32)
    def crop(s,cm):
        """只留画面里看得见的皮肤和海水。画面每放宽两成换一次网格；其余时候几何不动，Cycles 只同步变了的那一小块"""
        k=int(np.ceil(np.log(max(cm,1.))/np.log(1.2)-1e-6))
        if k==s.kb: return
        s.kb=k; c=1.2**k; st=1 if c<19 else 2 if c<33 else 3; from shortkit.blender import grid_faces
        # 皮肤上有淡淡的荧光：不把它当光源采样，否则 Cycles 每格都要为几百万个三角形重建光源树，占了大半时间（见 s14_eye.py）
        AT=('col','ro','cr','sp','glow','ct'); xyz=lambda p,z:np.stack([p.X,p.Y,z],-1).reshape(-1,3).astype(np.float32); on=s.F1 is not None and (c/2+2.4>s.F0.hx or c*.28125+1.6>s.F0.hy); p=s.p0=s.cut(s.F0,0 if on else c,st); f=grid_faces(*p.X.shape); f=f[(p.d>-.14).ravel()[f].all(1)]; s.pieces=[p]; tri=None; s.last=s.last if s.last is None else True
        if on: q=s.cut(s.F1,max(c,1.12*2*s.F0.hx,1.12*2*s.F0.hy/.5625),1 if c<33 else 2); q4,tri=eyeskin.sew(p.X[0],p.Y[:,0],q.X[0],q.Y[:,0]); f=np.concatenate([f,q4]); s.pieces.append(q)
        s.rest=[xyz(q,q.z) for q in s.pieces]; s.swap(s.skin,np.concatenate(s.rest),f,AT,tri)
        # 波浪、焦散、荧光的光晕都很平滑，整个画面共用一张粗网格；水面自己一张网格
        def grid(p_,m): x0,x1,y0,y1=[float(v) for v in (max(-c/2-m,-s.LX),min(c/2+m,s.LX),max(-c*.28125-m,-s.LY),min(c*.28125+m,s.LY))]; X,Y=np.meshgrid(np.arange(x0,x1,p_,dtype=np.float32),np.arange(y0,y1,p_,dtype=np.float32)); return X,Y
        q=Piece(); q.px=max(s.F0.px*4,c*.0016); q.X,q.Y=grid(q.px,2.2); [setattr(q,k,s.pick(k,q.X,q.Y)) for k in ('Zsk','up','dry','zx','zy','ux','uy')]; q.N=[s.T(q.X,q.Y,.12,1).astype(np.float32),s.T(q.X,q.Y,.25,3).astype(np.float32),np.clip(.6+.6*s.T(q.X,q.Y,.18,5),0,1.4).astype(np.float32)]; from shortkit.noise import fbm; q.nz1=np.clip(.3+.6*fbm(s.T,q.X,q.Y,.30,3,.6,i0=5),0,1.5).astype(np.float32); s.cg=q
        w=Piece(); w.px=max(s.F0.px*2,c/1100); w.X,w.Y=grid(w.px,1.); [setattr(w,k,s.pick(k,w.X,w.Y)) for k in ('Zsk','up','dry','zx','zy','ux','uy','d')]; w.z=np.zeros_like(w.X); w.fd=np.zeros_like(w.X); s.wg=w; f=grid_faces(*w.X.shape); k=((w.d>.25)&(w.Zsk<s.WL+.7)).ravel(); f=f[k[f].all(1)]; s.wet_any=len(f)>0; s.swap(s.sea,np.stack([w.X,w.Y,w.z],-1).reshape(-1,3).astype(np.float32),f if len(f) else np.zeros((1,4),np.int32),('fd',))
    def setup(s):
        q=float(np.clip(s.W/1920,.35,1.))*1.16*min(s.ctx.q,1.); spp=int(os.environ.get('EYE_SPP',24 if s.W>=1500 else 12)); src=(HERE/'s14_eye.py').read_text(encoding='utf-8'); i=src.rindex('\nrender(s,OUT)'); src=src[:i]
        old=dict(os.environ); os.environ.update({'FW':'18','Q':f'{q:.3f}','SQ':str(int(1700*min(max(q,.5),1.))),'YOUNG':str(s.YOUNG),**({'SKIRT':'1'} if s.WIDE else {})}); av=sys.argv; sys.argv=['s14_eye.py','x.exr',str(s.W),str(s.H),str(spp)]; g={'__name__':'eye_scene','__file__':str(HERE/'s14_eye.py')}
        try: exec(compile(src,'s14_eye.py','exec'),g)
        finally: sys.argv=av; os.environ.clear(); os.environ.update(old)
        s.g=g; import bpy; s.bpy=bpy; s.sc=g['s']; s.sc.render.use_persistent_data=True; s.sc.cycles.denoising_use_gpu=True; o=bpy.data.objects; s.skin,s.sea,s.iris,s.tap,s.stars,s.plk=[o[k] for k in ('skin','sea','iris','tapetum','stars','plankton')]; s.T=g['T']; s.P=np.array(g['WAVES'],np.float32); s.ze=g['ze']; from shortkit.noise import fbm
        if 'sea2' in o: bpy.data.objects.remove(o['sea2'])
        def full(p,names): # 整块皮肤的静态数组
            F=Piece(); F.names=names; F.px=float(p.px); F.X,F.Y,F.z,F.Zsk,F.d=[np.asarray(a,np.float32) for a in (p.X,p.Y,p.Z,p.Zsk,p.d)]; F.base,F.base1,F.ct0,F.cr,F.sp=p.col,p.col,p.ct0,p.cr,p.sp; F.nz0=np.clip(.55+.55*fbm(s.T,p.X,p.Y,.55,3,.6,i0=1),.08,1.6).astype(np.float32); z=np.zeros_like(F.X); F.kw=F.kl=F.up=F.dry=z; F.hx,F.hy=p.wx/2,p.wy/2; return F
        def grads(F): Bl=lambda a:cv2.GaussianBlur(a.astype(np.float32),(0,0),.05/F.px,borderType=cv2.BORDER_REFLECT); (F.zy,F.zx),(F.uy,F.ux)=[[g_.astype(np.float32) for g_ in np.gradient(Bl(a),F.px)] for a in (F.Zsk,F.up)]
        s.F0=full(g['P'],s.CORE); s.close(g['P'],s.F0); grads(s.F0); s.F1=None
        if g['PS'] is not None and s.WIDE: s.F1=full(g['PS'],s.RING); grads(s.F1)
        L=s.F1 or s.F0; s.LX,s.LY=L.hx-.05,L.hy-.05; s.last=None
        pc=s.stars.data; n=len(pc.points); s.sr=np.empty(n,np.float32); pc.attributes['radius'].data.foreach_get('value',s.sr); s.sb=np.empty(n,np.float32); pc.attributes['b'].data.foreach_get('value',s.sb); q=np.empty(n*3,np.float32); pc.points.foreach_get('co',q) if hasattr(pc.points[0],'co') else pc.attributes['position'].data.foreach_get('vector',q); s.nr=(np.hypot(q[::3],q[1::3])<.42).astype(np.float32); s.em=[x for x in s.tap.data.materials[0].node_tree.nodes if x.type=='EMISSION'][0]; s.te=s.em.inputs['Strength'].default_value; s.tz=s.tap.location.z
        q=s.shot; f=s.ctx.film; a,b=q['t0'],q['t1']+.5
        for _ in range(50): m=(a+b)/2; a,b=(m,b) if f.width(m)<.155 else (a,m)
        s.tr=a-q['t0']; s.tmp=os.path.join(tempfile.gettempdir(),f'eye_{os.getpid()}.exr')
    def close(s,p,F): # 闭眼的形状。上睑几乎走完全程，下睑只抬一点，合在瞳孔稍下方一道很平缓的弧线上
        X,Y,T,px=F.X,F.Y,s.T,F.px; B=lambda a,m:cv2.GaussianBlur(a.astype(np.float32),(0,0),m/px,borderType=cv2.BORDER_REFLECT); d=F.d; f=sm(d/.28); d=(d*(1-f)+B(d,.24)*f).astype(np.float32); dw=p.dw-F.d+d; dp=np.maximum(d,0); F.d=d   # 睑缘最高处是一小段水平线，算出的距离在那里有台阶，拉伸后会成一道竖痕，先抹平
        u=np.clip(p.XR/2.86,-1,1); y0=p.YR-Y; yu=p.up-y0; yl=p.lo-y0; yc=-y0-.42*(1-u*u)**1.12*(1+.10*u)
        wu=1/(1+np.exp(-np.clip((Y-(yu+yl)/2)/np.minimum(.12,(yu-yl)/12+.004),-40,40))); bd=(-(yu-yc)*np.exp(-(dp/.80)**2)*wu+(yc-yl)*np.exp(-(dp/1.05)**2)*(1-wu)).astype(np.float32); f=sm(d/.16); F.bd=(bd*(1-f)+B(bd,.20)*f).astype(np.float32); F.u2=(u*u).astype(np.float32)
        e=sm((np.abs(X)-2.1)/1.)*np.exp(-((Y+.1)/.75)**2); L=.84+.30*e; wu=B(wu,.10); wu=wu+(1-wu)*e*.7; F.kw=np.exp(-(dp/3.2)**2).astype(np.float32); F.kl=np.exp(-(dp/1.45)**4).astype(np.float32); a=F.Zsk*.24+np.minimum(p.dome,F.Zsk+.65)*.76; c=s.ze(np.hypot(X,Y))+.15-.95*dp**1.5; s.dm=B(np.maximum(a,c)+.14*np.log1p(np.exp(-np.abs(a-c)/.14)),.26); tp=sm((1-np.abs(u))/.16); s.eyed=sm((.42-d)/.20).astype(np.float32); F.reach=(wu*np.exp(-(dp/L)**4)+(1-wu)*np.exp(-(dp/1.)**2)).astype(np.float32); F.rim=(tp*(.034*np.exp(-(dp/.038)**1.4)+.012*np.exp(-(dp/.13)**2))).astype(np.float32); F.inn=np.clip(-d/.10,0,1).astype(np.float32)*.45; F.ends=(1-tp).astype(np.float32)
        def fold(c,w,a,p_): e=dw-c; return a*np.exp(-(np.sqrt(e*e+(.6*w)**2)-.6*w)/(1.1*w))-p_*np.exp(-((e-2.4*w)/(2.*w))**2)-.6*p_*np.exp(-((e+2.2*w)/(1.8*w))**2)
        sp=p.span; h=p.uw*(fold(.72,.085,.046,.020)*sp(.35,2.6,3)+fold(.52,.050,.026,.008)*sp(-.2,2.2,3)+fold(.36,.035,.017,.004)*sp(.3,1.8,3)+fold(.23,.024,.010,.002)*sp(-.3,1.5,3))+p.lw*fold(.46,.07,.014,.006)*sp(.2,1.9,3)   # 主褶原地不动，上睑从褶下滑出来；合拢后褶下还有两道浅褶，绕着眼球的弧度走
        for sg,A in ((1,(-30,-9,13,36)),(-1,(-22,6,27))): # 眼角几道极浅的放射细纹
            for a in A: a=np.radians(a); x=X*sg-2.78; y=Y+(.10 if sg>0 else -.01); l=x*np.cos(a)+y*np.sin(a); v=y*np.cos(a)-x*np.sin(a)-.10*l*l*np.sin(a*3); h=h+.005*np.exp(-(v/(.05+.05*np.clip(l,0,2)))**2)*sm(l/.3)*sm((1.5-l)/1.2)
        yc=Y+F.bd; wr=(.5+.5*np.sin(2*np.pi*(yc*2.3+.10*X*X*.3+.6*T(X*.5,yc,.40,3))))**5*np.clip(.9*T(X*.45,yc*1.5,.62,5)-.10,0,1)*sm((d-.05)/.20)*np.exp(-(dp/.95)**4)*sm((3.0-np.abs(X))/.9); h=h+.0060*wr   # 皮肤松下来时横向的细皱
        z=F.z; sz=np.exp(-(dp/1.9)**4)*sm((d-.05)/.2); m2=.0008*T(X*.8,yc*1.25,6.5,1)+.0005*T(X*.85,yc*1.2,13.,5)+.0011*T(X*.75,yc*1.3,2.9,6); F.fold=(B(h,.7*px)+(z-B(z,.11))*sz*(1-F.reach)-m2*sz*(.35+.65*sm((dp-.2)/.6))).astype(np.float32);      # 皮纹不跟着眼睑拉长：原来的抹平，在合上以后的位置重新长出来
        mg=(.50*tp*np.exp(-(dp/.050)**1.6)+.12*np.exp(-(dp/.45)**2))[...,None]; soft=np.exp(-(dp/1.5)**4)[...,None]; b1=p.base1*(1-soft)+cv2.GaussianBlur(p.base1,(0,0),.28/px)*soft; b1=((b1*(1-.12*wr)[...,None]*(1-mg)+C(.013,.013,.016)*mg)*(1-.30*np.exp(-(dp/.9)**2))[...,None]).astype(np.float32); b1=cv2.GaussianBlur(b1,(0,0),.75); F.up=(.24*(1-wu)*sm((1.15-dp)/.50)).astype(np.float32)
        f=np.maximum(np.clip((dp-.5)/.9,0,1),sm(-d/.03))[...,None]; F.base1=(b1*(1-f)+F.base*f).astype(np.float32)   # 合上以后睑缘不再是一圈黑边；远处的皮肤和睑缘内侧不变
        F.dry=(3.*sm((Y+1.45)/.35)*np.exp(-(dp/1.3)**4)).astype(np.float32)   # 眼角低处不积水；F.up：下睑抬起时把水线往下推
    def set(s,me,k,v): me.attributes[k].data.foreach_set('vector' if k=='col' else 'value',v.astype(np.float32).ravel())
    def water(s,d,lid=0.,ebb=0.): # d: 距样张时刻的秒数；lid：眨眼的程度，皮肤被拉平时水膜变薄，高光随之变柔；ebb：水面已经退下去多少厘米
        c=s.cg; pc=c.px; WL=float(s.WL-ebb+.075*np.sin(2*np.pi*d/5.6)+.03*np.sin(2*np.pi*d/3.3)); wv=(waves(c.X,c.Y,*c.N,s.P,float(d))*s.WV).astype(np.float32); ul=float(sm(lid*2.)); G=lambda a,m:cv2.GaussianBlur(a.astype(np.float32),(0,0),m/pc,borderType=cv2.BORDER_REFLECT); wy,wx=[a.astype(np.float32) for a in np.gradient(wv,pc)]
        dep=WL+wv-c.Zsk-c.up*ul; dpc=np.clip(dep,0,9); q=np.minimum(dpc*2.2*.42,2.2); cz=scatter(((c.X-q*wx-c.X[0,0])/pc).astype(np.float32),((c.Y-q*wy-c.Y[0,0])/pc).astype(np.float32)); cz[[0,-1]]=1; cz[:,[0,-1]]=1; cz=G(cz,.14)
        under=sm((dep/np.clip(np.hypot(wx-c.zx-c.ux*ul,wy-c.zy-c.uy*ul),.12,3.)-c.dry+.012)/.040); gb=G(np.exp(-dpc/.22)*c.nz1*under,.16)*np.float32(.010*s.GLOW); lb,ls=float(sm(lid*1.1)),float(sm(lid*1.5))
        for p in s.pieces: o=p.out; wet_skin(wv,wx,wy,cz,gb,float((p.X[0,0]-c.X[0,0])/pc),float((p.Y[0,0]-c.Y[0,0])/pc),float(p.px/pc),WL,p.Zsk,p.up,ul,p.zx,p.zy,p.ux,p.uy,p.dry,p.d,p.base,p.base1,lb,p.nz0,p.ct0,p.cr,p.sp,p.kw,p.kl,float(lid),ls,o['col'],o['ro'],o['cr'],o['sp'],o['glow'],o['ct'])
        me=s.skin.data; [s.set(me,k,np.concatenate([p.out[k].reshape(-1,3) if k=='col' else p.out[k].ravel() for p in s.pieces])) for k in ('col','ro','cr','sp','glow','ct')]; me.update()
        w=s.wg; sea_top(wv,wx,wy,float((w.X[0,0]-c.X[0,0])/pc),float((w.Y[0,0]-c.Y[0,0])/pc),float(w.px/pc),WL,w.Zsk,w.up,ul,w.zx,w.zy,w.ux,w.uy,w.dry,w.z,w.fd); on=s.wet_any and bool((w.fd>0).any()); s.sea.hide_render=not on; s.plk.hide_render=ebb>.5
        if on: m=s.sea.data; m.vertices.foreach_set('co',np.stack([w.X,w.Y,w.z],-1).astype(np.float32).ravel()); s.set(m,'fd',w.fd); m.update()
    def lid(s,b): # b: 0 睁开，1 闭合。闭合的眼睑是另一张面：平滑的皮肤盖过眼球，撑起一道软弧，两睑相接处只有一条细沟；按 b 从睁开的形状过渡过去
        p=s.p0; X,Y=p.X,p.Y; o=s.F0; y=(Y+p.bd*s.part(b)).astype(np.float32); r=np.hypot(X,y); zn=s.ze(r).astype(np.float32); z=p.z; mu,mv=((X-o.X[0,0])/o.px).astype(np.float32),((y-o.Y[0,0])/o.px).astype(np.float32); a,q=[cv2.remap(k,mu,mv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for k in (s.dm,s.eyed)]; zt=a+.02+.05*np.exp(-(X/2.1)**2-((y+.1)/1.7)**2)-p.rim; inn=p.inn*(1-p.ends*b)
        h=float(sm(b*1.35))*p.reach; z2=z*(1-h)+(zt-inn)*h-p.fold*float(sm(b*1.15)); lim=zn+.05+.05*float(sm(b*1.3))-inn; q=q*(p.d>-.02)*min(1.,b*3);   # 皮肤不许低于角膜
        z2=z2+.06*np.logaddexp(0,(lim-z2)/.06)*q; me=s.skin.data; me.vertices.foreach_set('co',np.concatenate([np.stack([X,y,z2],-1).astype(np.float32).reshape(-1,3),*s.rest[1:]]).ravel()); me.update()
    def part(s,b): return np.clip(b+np.sin(np.pi*b)*(.30*s.p0.u2-.16),0,1)   # 睑裂从两头收拢，中间稍慢，半闭时上睑缘仍是贴着眼球的弧
    def blink(s,t): return float(sm((t-9.2)/.80)*(1-sm((t-10.2)/1.2)))   # 用 0.8 秒合上，第 10 秒合拢，停一瞬，再用 1.2 秒慢慢睁开
    def frame(s,t,w):
        d=t-s.tr; cm=w*100; b=s.blink(t); s.crop(cm); s.water(d,b,s.ebb(t))
        if b>1e-4 or s.last: s.lid(b); s.last=b>1e-4
        s.sc.camera.data.ortho_scale=cm; f=lambda a,p,q:a*(np.sin(d*p)*.6+np.sin(d*q)*.4); g0=float(sm((t-1.)/4.)); dx=f(.028,.83,1.91)*g0+.05*float(g0-sm((t-6.1)/.14)); dy=f(.020,.67,1.43)*g0-.03*float(g0-sm((t-6.1)/.14)); s.iris.location=(dx,dy,0); s.tap.location=(dx*.8,dy*.8,s.tz)     # 注视中的眼睛也有细微的漂移和一两次小跳动
        k=float(np.clip(w/.155,.06,1.)**.72); pc=s.stars.data; pc.attributes['radius'].data.foreach_set('value',s.sr*k); pc.attributes['b'].data.foreach_set('value',s.sb*k**-.9*(1-s.nr*(1-float(sm(t/2.5))))); pc.update_tag(); s.plk.location=(.06*np.sin(d*.5),.05*np.sin(d*.37),0)
        s.em.inputs['Strength'].default_value=s.te*(1+1.2*np.exp(-(max(t,5.)+.5)/1.1)+1.25*float(1-sm((t-5.)/3.6))); s.sc.render.filepath=s.tmp; s.bpy.ops.render.render(write_still=True); from shortkit import grade; im=grade.load(s.tmp)
        a=.33*float(1-sm((t-5.)/3.6)) # 视网膜的光充满瞳孔，到第 5 秒两边对视，之后慢慢收暗；前 5 秒不变，眼底就是由它照亮的（retina.Glow 是同一团光）
        if a>1e-3: X,Y=lens.grid(s.W,s.H,cm); r=np.hypot(X/1.25,Y); T=s.g['T']; m=np.clip(1+.16*T(X,Y,2.6,1)+.13*T(X,Y,7.,2)+.11*T(X,Y,19.,3)+.09*T(X,Y,46.,4),.3,2); im=im*(1+(m-1)*a*1.6)[...,None]+(a*(np.exp(-(r/.60)**2)*.10+np.exp(-(r/.20)**2)*.16+np.exp(-(r/.045)**2)*.9)*m)[...,None]*C(.22,.72,.62)
        import retina; return retina.in_pupil(s,im,t,w)      # 开头几秒，瞳孔里还是上一段那片眼底，由这团光照亮，一直缩小
@njit(fastmath=True,cache=True)
def scatter(a,b):
    h,w=a.shape; o=np.zeros((h,w),np.float32)
    for i in range(h):
        for j in range(w):
            x=min(max(a[i,j],0.),w-1.01); y=min(max(b[i,j],0.),h-1.01); p=int(x); q=int(y); u=x-p; v=y-q; o[q,p]+=(1-u)*(1-v); o[q,p+1]+=u*(1-v); o[q+1,p]+=(1-u)*v; o[q+1,p+1]+=u*v
    return o
make=Eye
