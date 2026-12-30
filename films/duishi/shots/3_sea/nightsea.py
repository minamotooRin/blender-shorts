"""月夜的开阔海面（画面宽 30 米到 2 万米），大迁徙和父岛两段共用。
海浪分成六个波段，每段一张周期贴图，按深水色散关系前进；比两个像素还短的浪不再逐条画，只留下它们对反光的平均效果，所以拉远时不闪烁。
荧光只在水被剪切的地方亮，一共三处来路：浪尖卷破的那一小片（亮一下，在浪背后拖着熄灭）；海流辐合成的窄带（锋面被涡旋卷成弯钩，风在水面排出一行行细纹）；以及动物的尾迹（pelagic.py）。其余的水是暗的。"""
import os, numpy as np, cv2, scipy.fft as sf, taichi as ti
from shortkit import tix, lens, lumen; from shortkit.stage import Shot, fine; from shortkit.tix import v2, v3, v4, sat, ss, mix, noise2, fbm2, fbm2l, rot2
import whale_motion as wm, pelagic
C=lens.C; NB,NT=6,512; BANDS=[(.15,.6,.080,.9,1.),(.6,2.4,.056,.8,1.),(2.4,9.6,.046,.7,1.),(9.6,38.,.044,.6,.9),(38.,110.,.036,2.4,.35),(110.,210.,.020,2.62,.10)]     # 最短、最长波长（米）、坡度均方根、来向（弧度，去向的数学角）、方向散布
LSC=[b[0]*NT/3.2 for b in BANDS]; az,el=np.radians(166),np.radians(50); LX,LY=float(np.cos(el)*np.cos(az)),float(np.cos(el)*np.sin(az)); HX,HY=float(np.cos(az)*.40),float(np.sin(az)*.40); SEA=(.0205,.0815,.157); PW=36.
GX,GY,GD=1408,800,8.; FX,FY=-1727.,572.      # 涡旋位移图：每格 8 米，覆盖 11 公里 × 6.4 公里
def eddies():
    """海里大大小小的涡旋把水搅了一阵以后，每一处的水原先在哪里。锋面画在“原先的位置”上，就自己被卷成弯钩和螺线；涡旋的大小、位置、转向都不规则，没有重复的花样"""
    r=np.random.default_rng(29); X,Y=np.meshgrid((np.arange(GX)+.5-GX/2)*GD,(GY/2-np.arange(GY)-.5)*GD); u=np.zeros((GY,GX),np.float32); v=u.copy()
    for n,lo,hi,sx,sy,w in ((16,520,1150,5200,3000,.9),(46,170,420,4600,2600,1.25),(90,60,150,1900,1100,1.35)):
        for _ in range(n):
            R=np.exp(r.uniform(np.log(lo),np.log(hi))); x,y=r.uniform(-sx,sx),r.uniform(-sy,sy); g=w*r.uniform(.45,1.)*r.choice((-1,1)); j0,j1=[int(np.clip((q)/GD+GX/2,0,GX)) for q in (x-3.2*R,x+3.2*R)]; i0,i1=[int(np.clip(GY/2-q/GD,0,GY)) for q in (y+3.2*R,y-3.2*R)]; dx,dy=X[i0:i1,j0:j1]-x,Y[i0:i1,j0:j1]-y; e=g*np.exp(-(dx*dx+dy*dy)/(2*(.72*R)**2)); u[i0:i1,j0:j1]-=e*dy; v[i0:i1,j0:j1]+=e*dx
    J,I=np.meshgrid(np.arange(GX,dtype=np.float32),np.arange(GY,dtype=np.float32)); a,b=J.copy(),I.copy(); n=26; h=4.6/n/GD
    for _ in range(n): U=cv2.remap(u,a,b,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); V=cv2.remap(v,a,b,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); a-=U*h; b+=V*h
    return np.stack([(a-J)*GD,-(b-I)*GD],-1)
@ti.data_oriented
class NightSea(Shot):
    CUE=(-1.2,1.,3.,5.,7.,9.6,12.1)      # 鱼群一齐转身的时刻（大迁徙开始后的秒数），与配乐对拍（1、3、5、7 秒）
    PATCH=.8      # 母子那一块的清晰度：占画面宽的几成
    def setup(s):
        lumen.init(); W,H=s.W,s.H; s.SS=2 if s.ctx.q>=1 and fine(W,2000) else 1; s.w=ti.Vector.field(3,ti.f32,(NB,NT,NT)); s.vis=ti.field(ti.f32,NB); s.img=ti.Vector.field(3,ti.f32,(H,W)); s.L=ti.field(ti.f32,NB); s.L.from_numpy(np.array(LSC,np.float32)); s.F=[]; r=np.random.default_rng(8)
        for (a,b,rms,di,sp),L in zip(BANDS,LSC):
            kx,ky=np.meshgrid(np.fft.rfftfreq(NT,L/NT)*2*np.pi,np.fft.fftfreq(NT,L/NT)*2*np.pi); k=np.hypot(kx,ky); lam=2*np.pi/np.maximum(k,1e-9); e=np.exp(-((np.log(lam)-.5*np.log(a*b))/(.36*np.log(b/a)))**2)*(k>0); s1=np.sign(np.cos(np.arctan2(ky,kx)-di)); d=np.arctan2(ky,kx)-di; dd=np.arctan2(np.sin(d),np.cos(d)); fwd=np.cos(dd)>=0; dd=np.where(fwd,dd,np.pi-np.abs(dd)); D=np.exp(-(dd/(.25+.75*sp))**2)
            A=sf.rfft2(r.standard_normal((NT,NT)))*np.sqrt(e*D)/np.maximum(k,1e-9); gx=sf.irfft2(1j*kx*A,s=(NT,NT)); gy=sf.irfft2(1j*ky*A,s=(NT,NT)); A*=rms/np.sqrt((gx**2+gy**2).mean()); s.F.append((A.astype(np.complex64),kx,ky,(np.sqrt(9.81*k)*np.where(fwd,1,-1)).astype(np.float32),float(sf.irfft2(A,s=(NT,NT)).std())))
        s.rms=np.array([b[2] for b in BANDS]); s.extra()
        s.old=ti.field(ti.f32,(3,3,NT,NT)); s.und=ti.Vector.field(4,ti.f32,(H,W)); s.st=ti.Vector.field(3,ti.f32,(H,W)); s.dsp=tix.field(eddies(),True); s.T0=s.ctx.film.key['whales']['seconds']; s.life=pelagic.Life(W,H,s.K,s.T0,s.CUE); s.plankton(); s.pat=None; s.sprite=None
    def extra(s): pass
    def bands(s,tau,px):
        o=[]
        for (A,kx,ky,om,_) in s.F: q=A*np.exp(-1j*om*tau).astype(np.complex64); o.append(np.stack([sf.irfft2(1j*kx*q,s=(NT,NT)),-sf.irfft2(1j*ky*q,s=(NT,NT)),sf.irfft2(q,s=(NT,NT))],-1))
        s.w.from_numpy(np.stack(o).astype(np.float32)); s.old.from_numpy(np.stack([np.stack([sf.irfft2(A*np.exp(-1j*om*(tau-d)).astype(np.complex64),s=(NT,NT)) if d else o[b+2][...,2] for d in (0.,1.5,3.4)])/h for b,(A,_,_,om,h) in enumerate(s.F[2:5])]).astype(np.float32)); lg=np.array([np.sqrt(b[0]*b[1]) for b in BANDS]); v=lens.sm(1.8,5.,lg/px); s.vis.from_numpy(v.astype(np.float32)); return float(((s.rms*(1-v))**2).sum())
    @ti.func
    def tile(s,b,X,Y):
        x=X/s.L[b]*NT-.5; y=-Y/s.L[b]*NT-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; c=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); i0=I%NT; i1=(I+1)%NT; j0=J%NT; j1=(J+1)%NT
        return (s.w[b,j0,i0]*(1-a)+s.w[b,j0,i1]*a)*(1-c)+(s.w[b,j1,i0]*(1-a)+s.w[b,j1,i1]*a)*c
    @ti.func
    def slope(s,X,Y,far): # 各波段的坡度与高度；far: 岛屿背浪面涌浪减弱
        g=v3(0.,0.,0.)
        for b in range(NB):
            v=s.vis[b]
            if v>0.: q=s.tile(b,X,Y); q=mix(q,s.tile(b,X*.731+Y*.682+37.,-X*.682+Y*.731+11.)*.9,.5+.5*ti.cast(b<4,ti.f32)*.6) if b<4 else q; g+=q*v*(far if b>=4 else 1.)
        return g
    @ti.func
    def moved(s,X,Y): # 三次样条取位移，贴近看时锋面也没有折角
        x=X/GD+GX/2-.5; y=GY/2-Y/GD-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; b=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); wx=v4((1-a)**3,3*a**3-6*a*a+4,-3*a**3+3*a*a+3*a+1,a**3)/6; wy=v4((1-b)**3,3*b**3-6*b*b+4,-3*b**3+3*b*b+3*b+1,b**3)/6; o=v2(0.,0.)
        for q,p in ti.static(ti.ndrange(4,4)): o+=wy[q]*wx[p]*s.dsp[ti.max(0,ti.min(GY-1,J+q-1)),ti.max(0,ti.min(GX-1,I+p-1))]
        return v2(X,Y)+o
    @ti.func
    def sheet(s,q,f,sd): return noise2(q*f,sd)+.45*noise2(q*f*2.3+3.,sd+1)+.20*noise2(q*f*5.7,sd+2)
    @ti.func
    def front(s,q,qx,qy,f,sd,px0): # 一族锋面：取大尺度起伏的零线，长度单位米。一侧收得较齐，另一侧拖着二三十米的羽毛，里面是一缕一缕的；沿线时有时无
        h=s.sheet(q,f,sd); e=4.; g=v2(s.sheet(q+v2(e,0.),f,sd)-h,s.sheet(q+v2(0.,e),f,sd)-h)/e; gn=g.norm()+1e-9; px=px0*ti.min(ti.sqrt(g.dot(qx)**2+g.dot(qy)**2)/gn,30.); d=h/(gn+f*.45)      # px：涡旋把锋面拉得很细，换算成拉细之前的像素大小，细过一个像素时按面积变淡，不成断点
        d+=7.*noise2(q/31.,sd+5)+2.6*noise2(q/9.,sd+6)*ss(6.,2.,px); w0=2.6+px*.9; w1=15.+px
        st=.35+.65*ss(-.25,.75,noise2(v2(d/3.6,h*3.)+q/47.,sd+7)+.5*noise2(q/5.5,sd+8)*ss(3.,1.,px)); gate=ss(.02,.62,noise2(q*f*.9+9.,sd+3)+.55*noise2(q*f*3.1,sd+4)+.30*noise2(q/58.,sd+9)+.12); return (.50*ti.exp(-(d/w0)**2)*2.6/w0+.50*(ti.exp(-d/w1) if d>0. else ti.exp(d/w0))*15./w1*st)*gate
    @ti.func
    def bent(s,X,Y): q=s.moved(X,Y); return q+30.*v2(noise2(q/118.,57),noise2(q/118.+5.,58))+10.*v2(noise2(q/37.,59),noise2(q/37.+5.,60))
    @ti.func
    def stir(s,X,Y,px,t):
        """水里浮游生物聚在哪里（0 到 1 上下）：锋面两族，加上风在水面排出的细纹。离中心五公里外慢慢淡掉"""
        e=ti.max(px,2.); q=s.bent(X,Y); qx=(s.bent(X+e,Y)-q)/e; qy=(s.bent(X,Y+e)-q)/e; f=s.front(q+v2(FX,FY),qx,qy,1/760.,61,px)+.6*s.front(q+v2(265.,951.),qx,qy,1/310.,81,px)*ss(8.,3.,px)
        q1=rot2(v2(X,Y),-.72); v_=q1[1]+13.*noise2(q1*v2(1/150.,1/70.),71)+5.*noise2(q1*v2(1/44.,1/21.),72); n=noise2(v2(q1[0]/120.+t*.002,v_/13.),73)+.55*noise2(v2(q1[0]/47.,v_/5.5),74); lang=ss(.30,.95,n+.35*noise2(q1/8.,78))*ss(.10,.75,noise2(q1/290.,75)+.6*noise2(q1/85.+4.,76))*ss(3.,.9,px)
        fine=.50+.85*sat(.5+fbm2l(q/7.,77,px/7.,4,.62)*1.4); return v2(f*fine,lang*fine)*ss(5600.,2800.,ti.sqrt(X*X+3.*Y*Y))
    @ti.func
    def hgt(s,b,k,X,Y): # 第 b 个波段在 k 时刻（0 现在，1、2 是一两秒前）的浪高，以标准差为单位；取法与 slope 相同，亮的正是画面里那道浪的浪尖
        x=X/s.L[b+2]*NT-.5; y=-Y/s.L[b+2]*NT-.5; i=ti.floor(x); j=ti.floor(y); a=x-i; c=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); i0=I%NT; i1=(I+1)%NT; j0=J%NT; j1=(J+1)%NT
        return (s.old[b,k,j0,i0]*(1-a)+s.old[b,k,j0,i1]*a)*(1-c)+(s.old[b,k,j1,i0]*(1-a)+s.old[b,k,j1,i1]*a)*c
    @ti.func
    def swell(s,k,X,Y): X2=X*.731+Y*.682+37.; Y2=-X*.682+Y*.731+11.; return .40*(.2*s.hgt(0,k,X,Y)+.72*s.hgt(0,k,X2,Y2))+1.12*(.2*s.hgt(1,k,X,Y)+.72*s.hgt(1,k,X2,Y2))+.36*s.hgt(2,k,X,Y)
    @ti.func
    def crest(s,X,Y,px,t): # 卷破的浪尖：只在阵风扫过的几片里，浪高出近两个标准差的地方碎开一小片，横着浪向拉成细丝，朝前的一侧最亮。一两秒前破过的还留着余光，在浪背后拖成渐暗的一抹
        o=0.; e=.9; D=v2(.988,.15); g=ss(-.05,.60,noise2(rot2(v2(X,Y),-.72)*v2(1/520.,1/230.)+v2(t*.004,0.),91)+.60*noise2(v2(X,Y)/95.,92)+.06)      # D：主浪的去向
        if g>0.:
            u=v2(X*D[1]-Y*D[0],X*D[0]+Y*D[1]); sk=.55+1.1*noise2(v2(u[0]/3.4,u[1]/.75),93)+.7*noise2(v2(u[0]/1.3,u[1]/.33),94)*ss(.5,.15,px); sk=mix(.55,sat(sk),ss(1.2,.35,px))
            for k in ti.static(range(3)): h=s.swell(k,X,Y)+.35*noise2(u*v2(.16,.42),95+k); d=(s.swell(k,X+e*D[0],Y+e*D[1])-h)/e; o=ti.max(o,ss((1.75,1.7,1.65)[k],2.8,h)*ss(.55,-.35,d)*(1.,.42,.16)[k]) if k==0 else ti.max(o,ss((1.75,1.7,1.65)[k],2.8,h)*(1.,.42,.16)[k])
            o*=sk
        return .85*o*g*ss(4.5,1.5,px)
    @ti.kernel
    def stirred(s,px:ti.f32,ox:ti.f32,oy:ti.f32,t:ti.f32): # 每个像素处的水被搅动得多厉害：锋面、风纹、浪尖。海面着色和逐粒的光点都从这里取，两边处处对得上
        for y,x in s.st: X=(x+.5-s.W/2)*px+ox; Y=(s.H/2-y-.5)*px+oy; d=s.stir(X,Y,px,t); s.st[y,x]=v3(d[0],d[1],s.crest(X,Y,px,t))
    @ti.func
    def water(s,X,Y,px,sub,t,plk,far,u,v):
        """一个像素的海面颜色。sub: 看不清的小浪的坡度方差；plk: 荧光的强度；u、v: 这个像素在画面里的位置（0-1），用来取水下的动物"""
        R_=v2(X*.55+Y*.83,-X*.83+Y*.55); gust=.75*fbm2l(R_*v2(.0011,.00026)+v2(t*.005,0.),41,px*.0011,8,.62); q0=v2(X,Y)*.00022; big=.95*fbm2l(q0+.35*v2(noise2(q0*1.7,42),noise2(q0*1.7+5.,43))+v2(0.,t*.0003),44,px*.00022,10,.66); mid=fbm2(v2(X,Y)*.031+3.,47,4)*ss(.58,.10,px); g=s.slope(X,Y,far); gx,gy=g[0],g[1]; sl=gx*gx+gy*gy; F=.050+.55*sat(1-1/ti.sqrt(1+sl+sub)); r=gx*LX*1.6+gy*LY*1.6
        c=v3(SEA[0],SEA[1],SEA[2])*.80*(ti.exp(.50*big+.34*mid)*ti.max(1+2.7*r+.10*g[2]*ss(3.,.3,px),.25))+v3(-.003,.012,.004)*big
        # 水下的动物和它们的荧光：隔着起伏的水面看，轮廓随浪轻轻晃
        k=.8/(px*s.W); q=tix.tex2c(s.und,u-gx*k,v-gy*k*s.W/s.H); c=c*(1-q[3])+v3(q[0],q[1],q[2]); fo=0.
        if plk>0.: # 浪尖和海流带里密得分不清的荧光，看得清的由 lights 逐粒画
            d=tix.tex2c(s.st,u,v); cr=d[2]*sat(.70+.5*mid+2.*(gx*.72+gy*.69)); fo=cr*.55; c+=(v3(.0045,.082,.108)*d[0]+v3(.0025,.044,.066)*d[1]+v3(.014,.235,.275)*cr)*plk*(1-.6*q[3])
        c=c*(1-F)+v3(.13,.23,.42)*(1+2.6*ti.max(ti.min(r,.9),-.35))*((F-.050)*1.2+.008)*(1+.6*gust)+v3(.030,.046,.056)*fo
        # 月光碎点：坡度恰好把月光送进镜头的地方。大尺度上合成一片柔和的光
        s2=.034**2+sub*.42; q1=ti.exp(-((-gx*1.25-HX)**2+(-gy*1.25-HY)**2)/(2*s2)); return c+v3(1.,.94,.85)*q1*.0011/s2*(1+.9*gust)
    # ---------- 逐粒的荧光与动物 ----------
    def plankton(s): r=np.random.default_rng(23); s.NL,s.NP=9,42000; n=s.NL*s.NP; s.pk=(r.uniform(-1,1,n).astype(np.float32),r.uniform(-1,1,n).astype(np.float32),r.uniform(0,1,n).astype(np.float32),np.minimum(r.pareto(1.7,n)*.25+.05,7).astype(np.float32),r.uniform(0,6.28,n).astype(np.float32))
    def lights(s,t,T,tau,fw,o,plk,gain):
        """t：大迁徙的钟；T：母子段的钟；o：海水相对画面的位移。把看得清的浮游生物、动物和尾迹画进水下层 und，返回水面以上的飞沫和雾"""
        W,H=s.W,s.H; px=fw/W; x,y,z,b,p=s.pk; P=[]
        if plk>0:
            for lv in range(s.NL): # 成对数分布的几层：每层覆盖的范围逐级翻倍。一层的边缘进到画面里之前已经淡出，新的一层早就铺满了
                S=26.*2.**lv; a=float(lens.sm(1.02,1.7,S*2/fw)*(1-lens.sm(3.4,8.,S*2/fw)))
                if a<=0: continue
                i=slice(lv*s.NP,(lv+1)*s.NP); X=((x[i]*S-o[0]+S)%(2*S)-S); Y=((y[i]*S-o[1]+S)%(2*S)-S); k=(np.abs(X)<fw*.505)&(np.abs(Y)<fw*.505*H/W); up=np.clip(t*.115+z[i]*1.25-.30,0,1); d=(1-up)*30; P.append(np.stack([X,Y,b[i]*np.exp(-d/13.)*(.65+.35*np.sin(p[i]+t*2.1))*a*(S*2/fw)**.7,d],-1)[k])
            P=np.concatenate(P).astype(np.float32); s.stirred(px,float(o[0]),float(o[1]),tau); n=-len(P)%512; q=np.pad(P,((0,n),(0,0))).reshape(-1,512,4); w=cv2.remap(s.st.to_numpy(),q[...,0]/px+W/2-.5,H/2-.5-q[...,1]/px,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3)[:len(P)]@np.float32([1.35,.75,3.2])+.060; f=P[:,2]*w*plk; k=f>1e-3; P=P[k]; f=f[k]; e=np.exp(-P[:,3]/30.)[:,None]; g=np.zeros((H,W,3),np.float32); lens.stars(g,P[:,0]/px+W/2,H/2-P[:,1]/px,(e*C(.13,.72,.95)+(1-e)*C(.02,.34,.80))*(f*.52*s.K**2)[:,None],np.clip(.60*s.K+P[:,3]*.010/px,.55,2.4*max(s.K,1.)))
        else: g=np.zeros((H,W,3),np.float32)
        D,A,G=s.life.draw(T,fw)
        if G.any(): G=G*.80+lens.blur(G,.45/px)*.55+lens.blur(G,1.6/px)*.42+lens.blur(G,5./px)*.20; g+=G/(1+G.max(-1,keepdims=True)*.70)
        D[...,:3]=D[...,:3]*gain+g*gain; s.und.from_numpy(D); A[...,:3]*=gain; return A
    # ---------- 母子：近处直接用上一段的渲染器，远处换成缩小的定格 ----------
    def whales(s,t):
        """36 米宽的一块画面。返回 (差别, 边框羽化, 底色, 贴身羽化)：底色是离鲸两三米外的水，拟合成一张平缓的二次曲面，差别里就只剩鲸、鱼和搅亮的水"""
        import whales as wh; from shortkit.stage import Ctx
        if s.pat is None:
            c=s.ctx; k=float(os.environ.get('PATCH',s.PATCH)); w=int(s.W*k)//64*64; i=lumen.init; lumen.init=lambda *a:None      # 不要重新初始化显卡，否则已有的数据会失效
            try: s.pat=wh.make(Ctx(c.film,w,w*9//16,c.fps,1. if w<=1300 else .9),c.film.key['whales'])
            finally: lumen.init=i
        im=np.asarray(s.pat.frame(t,PW),np.float32); h,w=im.shape[:2]; X,Y=np.meshgrid((np.arange(w,dtype=np.float32)+.5)/w*2-1,(np.arange(h,dtype=np.float32)+.5)/h*2-1); a=((1-lens.sm(.45,.98,np.abs(X)))*(1-lens.sm(.45,.98,np.abs(Y)))).astype(np.float32)[...,None]
        D=cv2.distanceTransform((cv2.resize((s.pat.att<.5).astype(np.float32),(576,324),interpolation=cv2.INTER_AREA)<.3).astype(np.uint8),cv2.DIST_L2,5)*np.float32(PW/576); d=cv2.resize(D,(64,36),interpolation=cv2.INTER_AREA); q=cv2.resize(im,(64,36),interpolation=cv2.INTER_AREA); l=q.sum(-1); k=lens.sm(1.,3.,d)+1e-4; m=np.average(l,weights=k); k=(k/(1+(np.maximum(l/m-1,0)/.35)**2)).ravel(); f=lambda x,y:np.stack([x*0+1,x,y,x*x,x*y,y*y],-1); x,y=np.meshgrid((np.arange(64)+.5)/32-1,(np.arange(36)+.5)/18-1); M=f(x,y).reshape(-1,6)*k[:,None]; co=np.linalg.lstsq(M,q.reshape(-1,3)*k[:,None],rcond=None)[0]; Lq=(f(X,Y)@co).astype(np.float32); e=cv2.resize(lens.blur(D,.5*576/PW),(w,h),interpolation=cv2.INTER_LINEAR)[...,None]; return im-Lq,a,Lq,1-lens.sm(1.1,5.2,e+1.1*s.life.wk.T(X*18,Y*10.1,.22,1)[...,None])
    def paste(s,out,S,fw,gain=1.):
        """把母子贴进海里：近处用那一块自己的水色，拉远时水色逐渐换成周围的，羽化也从边框收到贴着鲸身的几米，不会留下一块方形的痕迹。
        缩小时底图始终比屏幕像素细四倍以上、逐像素按面积平均，换底图的那一格清晰度不跳；再按大小乘上 seen：画面宽 3200 米起鲸身的反差开始变淡，1.7 万米时恰好为零，此后不画也没有差别。尾迹由 pelagic.py 画，多留半秒"""
        f=pelagic.seen(13.6,fw)
        if f<=0: return out
        W,H=s.W,s.H; E,a,B,u=S; g=float(lens.sm(np.log(30.),np.log(82.),np.log(fw))); a=a*(1-g+g*u); n=max(PW/fw*W/2,12.); Lo=out[max(int(H/2-n*.56),0):int(H/2+n*.56)+1,max(int(W/2-n),0):int(W/2+n)+1].mean((0,1)); q=np.concatenate([(E*gain+B*(1-g)+Lo*g)*a,a],-1).astype(np.float32); k=PW/fw*W/q.shape[1]
        while k<.125 and min(q.shape[:2])>3: q=np.pad(q,((0,q.shape[0]&1),(0,q.shape[1]&1),(0,0))); q=cv2.resize(q,(q.shape[1]//2,q.shape[0]//2),interpolation=cv2.INTER_AREA); k*=2
        h,w=q.shape[:2]; r=int(np.ceil(1/k-1e-6)) if k<1 else 1; hw,hh=min(int(k*w/2)+2,W//2),min(int(k*h/2)+2,H//2); K=k*r; M=np.float32([[K,0,hw*r-K*w/2+(K-1)/2],[0,K,hh*r-K*h/2+(K-1)/2]]); q=cv2.warpAffine(q,M,(hw*2*r,hh*2*r),flags=cv2.INTER_LINEAR); q=cv2.resize(q,(hw*2,hh*2),interpolation=cv2.INTER_AREA) if r>1 else q; o=out[H//2-hh:H//2+hh,W//2-hw:W//2+hw]; o+=(q[...,:3]-o*q[...,3:])*f; return out
