"""月夜的开阔海面（画面宽 30 米到 2 万米），大迁徙和父岛两段共用。
海浪分成六个波段，每段一张周期贴图，按深水色散关系前进；比两个像素还短的浪不再逐条画，只留下它们对反光的平均效果，所以拉远时不闪烁。"""
import os, numpy as np, cv2, scipy.fft as sf, taichi as ti; from numba import njit, prange
from shortkit import tix, lens, lumen; from shortkit.stage import Shot; from shortkit.tix import v2, v3, v4, sat, ss, mix, noise2, fbm2, fbm2l, ridge2, worley2, rot2, rnd2
import whale_motion as wm
C=lens.C; NB,NT=6,512; BANDS=[(.15,.6,.080,.9,1.),(.6,2.4,.056,.8,1.),(2.4,9.6,.046,.7,1.),(9.6,38.,.044,.6,.9),(38.,110.,.036,2.4,.35),(110.,210.,.020,2.62,.10)]     # 最短、最长波长（米）、坡度均方根、来向（弧度，去向的数学角）、方向散布
LSC=[b[0]*NT/3.2 for b in BANDS]; az,el=np.radians(166),np.radians(50); LX,LY=float(np.cos(el)*np.cos(az)),float(np.cos(el)*np.sin(az)); HX,HY=float(np.cos(az)*.40),float(np.sin(az)*.40); SEA=(.0205,.0815,.157)
@ti.data_oriented
class NightSea(Shot):
    FISH=True
    def setup(s):
        lumen.init(); W,H=s.W,s.H; s.SS=2 if s.ctx.q>=1 and W<=2000 else 1; s.w=ti.Vector.field(3,ti.f32,(NB,NT,NT)); s.vis=ti.field(ti.f32,NB); s.img=ti.Vector.field(3,ti.f32,(H,W)); s.L=ti.field(ti.f32,NB); s.L.from_numpy(np.array(LSC,np.float32)); s.F=[]; r=np.random.default_rng(8)
        for (a,b,rms,di,sp),L in zip(BANDS,LSC):
            kx,ky=np.meshgrid(np.fft.rfftfreq(NT,L/NT)*2*np.pi,np.fft.fftfreq(NT,L/NT)*2*np.pi); k=np.hypot(kx,ky); lam=2*np.pi/np.maximum(k,1e-9); e=np.exp(-((np.log(lam)-.5*np.log(a*b))/(.36*np.log(b/a)))**2)*(k>0); s1=np.sign(np.cos(np.arctan2(ky,kx)-di)); d=np.arctan2(ky,kx)-di; dd=np.arctan2(np.sin(d),np.cos(d)); fwd=np.cos(dd)>=0; dd=np.where(fwd,dd,np.pi-np.abs(dd)); D=np.exp(-(dd/(.25+.75*sp))**2)
            A=sf.rfft2(r.standard_normal((NT,NT)))*np.sqrt(e*D)/np.maximum(k,1e-9); gx=sf.irfft2(1j*kx*A,s=(NT,NT)); gy=sf.irfft2(1j*ky*A,s=(NT,NT)); A*=rms/np.sqrt((gx**2+gy**2).mean()); s.F.append((A.astype(np.complex64),kx,ky,(np.sqrt(9.81*k)*np.where(fwd,1,-1)).astype(np.float32)))
        s.rms=np.array([b[2] for b in BANDS]); s.extra()
        if s.FISH: s.schools(); s.plankton()
        s.pat=None; s.sprite=None
    def extra(s): pass
    def bands(s,tau,px):
        o=[]
        for (A,kx,ky,om) in s.F: q=A*np.exp(-1j*om*tau).astype(np.complex64); o.append(np.stack([sf.irfft2(1j*kx*q,s=(NT,NT)),-sf.irfft2(1j*ky*q,s=(NT,NT)),sf.irfft2(q,s=(NT,NT))],-1))
        s.w.from_numpy(np.stack(o).astype(np.float32)); lg=np.array([np.sqrt(b[0]*b[1]) for b in BANDS]); v=lens.sm(1.8,5.,lg/px); s.vis.from_numpy(v.astype(np.float32)); return float(((s.rms*(1-v))**2).sum())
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
    def water(s,X,Y,px,sub,t,plk,far):
        """一个像素的海面颜色。sub: 看不清的小浪的坡度方差；plk: 浮游生物微光的强度"""
        R_=v2(X*.55+Y*.83,-X*.83+Y*.55); gust=.75*fbm2l(R_*v2(.0011,.00026)+v2(t*.005,0.),41,px*.0011,8,.62); q0=v2(X,Y)*.00022; big=.95*fbm2l(q0+.35*v2(noise2(q0*1.7,42),noise2(q0*1.7+5.,43))+v2(0.,t*.0003),44,px*.00022,10,.66); mid=fbm2(v2(X,Y)*.031+3.,47,4)*ss(60.,8.,px*40); g=s.slope(X,Y,far); gx,gy=g[0],g[1]; sl=gx*gx+gy*gy; F=.050+.55*sat(1-1/ti.sqrt(1+sl+sub)); r=gx*LX*1.6+gy*LY*1.6
        c=v3(SEA[0],SEA[1],SEA[2])*.80*(ti.exp(.50*big+.34*mid)*ti.max(1+2.7*r+.10*g[2]*ss(3.,.3,px),.25))+v3(-.003,.012,.004)*big; c=c*(1-F)+v3(.13,.23,.42)*(1+2.6*ti.max(ti.min(r,.9),-.35))*((F-.050)*1.2+.008)*(1+.6*gust)
        # 月光碎点：坡度恰好把月光送进镜头的地方。大尺度上合成一片柔和的光
        s2=.034**2+sub*.42; q=ti.exp(-((-gx*1.25-HX)**2+(-gy*1.25-HY)**2)/(2*s2)); c+=v3(1.,.94,.85)*q*.0011/s2*(1+.9*gust)
        cell=ti.floor(v2(X,Y)/(px*1.0)); h=rnd2(ti.cast(cell[0],ti.i32),ti.cast(cell[1],ti.i32),71)*0.; c+=h
        if plk>0.: # 微光成片：由剪切和聚集决定，成丝成缕
            u=v2(X,Y)*.012; w_=v2(fbm2(u+t*.012,51,3),fbm2(u-t*.010+7.,52,3)); f=ridge2(u*1.3+w_*.55,53,5); p=ss(-.15,.55,fbm2(u*.7+w_*.3+3.,54,4)); c+=(v3(.008,.15,.21)*ti.pow(f,3.)*p*.42+v3(.003,.060,.105)*p*(.25+.75*f)*(.7+.6*mid))*plk
        return c
    # ---------- 鱼群与浮游动物 ----------
    def schools(s):
        r=np.random.default_rng(17); s.sch=[]; tg=np.arange(-6,20,.02); s.cue=np.array([-1.2,1.,3.,5.,7.,9.6,12.1])   # 鱼群一齐转身的时刻，与配乐对拍（1、3、5、7 秒）
        near=((15.5,-6.4,1.25),(-31.,13.5,3.2),(27.,-15.,3.3),(-12.,-9.,1.5))   # 起初画面只有几十米宽，近处另放四小群
        for k in range(38):
            R=52.+9.2*k+14*r.random(); a=k*2.399+.6; th0=r.uniform(0,6.28); w1,w2=r.uniform(.55,.95),r.uniform(1.3,2.1); p1,p2=r.uniform(0,6.28,2); g_=r.uniform(.75,1.45,7)*(-1.)**(np.arange(7)+k)*(r.random(7)<.86); th=th0+(g_*.5*(1+np.tanh((tg[:,None]-s.cue)/.16))).sum(1)+.22*np.sin(w2*tg+p2); v=5.2+1.2*np.sin(.7*tg+p2); x=np.cumsum(v*np.cos(th))*.02; y=np.cumsum(v*np.sin(th))*.02; i0=np.searchsorted(tg,2.+4*r.random()); nr=near[k-34] if k>33 else None; i0=np.searchsorted(tg,nr[2]) if nr else i0; x-=x[i0]; y-=y[i0]; dth=np.abs(np.gradient(th,.02)); n=int(500+900*r.random()**1.5*(1+k/20)) if not nr else 260; kk=.85 if nr else 1.; lag=r.beta(1.3,1.6,n)*(2.4+3.2*r.random())*(.8 if nr else 1.); lat=r.normal(0,1,n)*(1.0+3.0*np.sin(np.pi*np.clip(lag/4.5,0,1)))*1.25*kk; lat+=1.6*np.sin(lag*2.1+p1)+.9*np.sin(lag*5.3+p2); z=np.clip(r.gamma(2.2,3.5,n),1,60)+[0,9,22][k%3]; s.sch.append(dict(c=(R*np.cos(a),R*np.sin(a)*.62) if not nr else nr[:2],tg=tg,x=x,y=y,th=th,k=dth,g=np.abs(g_),lag=lag,lat=lat,z=z,e=np.minimum(r.pareto(1.9,n)*1.1+.18,8)*(.12+.88*np.abs(np.sin(np.pi*lag/lag.max()))**1.3)*(.85 if nr else 1.)*np.exp(-(lat/4.5)**2),j=r.uniform(0,6.28,n)))
    def fish(s,t,fw):
        X=[];Y=[];A=[];Q=[]; n=26
        for c in s.sch:
            if np.hypot(*c['c'])-45>fw*.62: continue
            for q in range(n): # 每条鱼身后留下一小段正在熄灭的光
                a=(q+(c['j']*(7.13+q*3.77))%1)*.049; T=t-c['lag']-a; # 每条鱼的取样时刻错开，光迹连续而不成点阵
                x,y,th,k=[np.interp(T,c['tg'],c[v]) for v in ('x','y','th','k')]; w=c['lat']+.25*np.sin(c['j']+T*6); X.append(c['c'][0]+x-np.sin(th)*w); Y.append(c['c'][1]+y+np.cos(th)*w); u=np.maximum(T+c['lag']*.75+.03-s.cue[:,None],0); fl=(c['g'][:,None]*(1-np.exp(-u/.12))*np.exp(-u/.34)*1.7).sum(0);   # 转身从队首传到队尾，每条鱼的光先亮起再熄灭
                A.append((.10+.42*np.clip(k-.30,0,2.)**1.4+2.1*fl)*c['e']*np.exp(-a/.42)*np.exp(-c['z']/24.)*.32); Q.append(c['z'])
        if not X: return None
        return [np.concatenate(v).astype(np.float32) for v in (X,Y,A,Q)]
    def plankton(s):
        r=np.random.default_rng(23); n=260000; s.pk=(r.uniform(-1,1,n).astype(np.float32),r.uniform(-1,1,n).astype(np.float32),r.uniform(0,1,n).astype(np.float32),np.minimum(r.pareto(1.7,n)*.25+.05,7).astype(np.float32),r.uniform(0,6.28,n).astype(np.float32))
    def lights(s,t,fw,ox,oy,gain):
        """鱼群的闪光和上升的浮游动物。返回线性光"""
        W,H=s.W,s.H; px=fw/W; o=np.zeros((H,W,3),np.float32)
        x,y,z,b,p=s.pk; half=70.
        for lv in range(5): # 成对数分布的几层：每层覆盖的范围逐级翻倍，看不清的一层化进底光
            S=half*2.**lv; a=float(lens.sm(.35,.8,S*2/fw)*(1-lens.sm(2.6,5.5,S*2/fw))); i=slice(lv*52000,(lv+1)*52000)
            if a<=0: continue
            X=((x[i]*S-ox+S)%(2*S)-S); Y=((y[i]*S-oy+S)%(2*S)-S)*.62*1.; up=np.clip((t*.115+z[i]*1.25-.30),0,1); d=(1-up)*42; k=(np.abs(X)<fw/2)&(np.abs(Y)<fw*.3); f=b[i]*np.exp(-d/13.)*(.6+.4*np.sin(p[i]+t*2.1))*np.clip((1.02-(t*.115+z[i]*1.25-.30))/.25+3,0,1); c=np.exp(-d/30.)[:,None]*C(.13,.72,.95)+(1-np.exp(-d/30.))[:,None]*C(.02,.34,.80); lens.stars(o,X[k]/px+W/2,H/2-Y[k]/px,(c*f[:,None]*a*1.15*s.K**2*(S/fw)**1.0)[k],np.clip(.62*s.K+d[k]*.012/px,.55,2.6))
        q=s.fish(t,fw)
        if q is not None:
            X,Y,A,Z=q; k=(np.abs(X)<fw/2+3)&(np.abs(Y)<fw*.3+3); X,Y,A,Z=X[k],Y[k],A[k],Z[k]; e=np.exp(-Z/22.)[:,None]; c=e*C(.16,.86,.95)+(1-e)*C(.015,.38,.85); f=A*(.13/px)**2*1.7; g=np.zeros_like(o); lens.stars(g,X/px+W/2,H/2-Y/px,c*f[:,None],np.clip(.17/px,.55,6)); g=g*.85+lens.blur(g,.5/px)*.55+lens.blur(g,1.8/px)*.42+lens.blur(g,6./px)*.22; o+=g/(1+g.max(-1,keepdims=True)*.60)
        return o*gain
    # ---------- 母子：近处直接用上一段的渲染器，远处换成缩小的定格 ----------
    def whales(s,t,fw):
        import whales as wh; from shortkit.stage import Ctx
        PW=36.
        if s.pat is None:
            c=s.ctx; k=float(os.environ.get('PATCH','.8')); w=int(s.W*k)//16*16; i=lumen.init; lumen.init=lambda *a:None      # 不要重新初始化显卡，否则已有的数据会失效
            try: s.pat=wh.make(Ctx(c.film,w,w*9//16,c.fps,1. if w<=1300 else .9),c.film.key['whales'])
            finally: lumen.init=i
        im=s.pat.frame(t,PW); return im,PW
    def paste(s,out,im,PW,fw,gain=1.):
        """把 36 米宽的鲸群画面缩小、羽化后贴进海里：海色以两边的平均色对齐，只叠加差别"""
        W,H=s.W,s.H; h,w=im.shape[:2]; k=PW/fw*W/w; q=im
        if PW/fw*W<1.5: return out          # 鲸群已经不到两个像素
        while k<.5 and min(q.shape[:2])>3: q=cv2.resize(q,(q.shape[1]//2,q.shape[0]//2),interpolation=cv2.INTER_AREA); k=PW/fw*W/q.shape[1]
        h,w=q.shape[:2]; X,Y=np.meshgrid(np.abs((np.arange(w)+.5)/w*2-1),np.abs((np.arange(h)+.5)/h*2-1)); a=((1-lens.sm(.45,.98,X))*(1-lens.sm(.45,.98,Y))).astype(np.float32); M=np.float32([[k,0,W/2-k*w/2+(k-1)/2],[0,k,H/2-k*h/2+(k-1)/2]]); a=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR)[...,None]; q=cv2.warpAffine(q,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); return out*(1-a)+q*gain*a
