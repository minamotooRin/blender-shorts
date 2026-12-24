"""第 16 段 母与子：月夜的小笠原海面，从天顶正下看，画面宽约 34 米。座头鲸母子贴着水面滑行，翼尖和尾鳍搅动的浮游生物发出蓝绿光。
俯视 + 平行投影 = 每个像素只有一条竖直视线，所以水的折射、吸收、焦散和倒影都能直接算出来，不需要随机采样。
用法 python s16_whales.py 输出.exr 宽 高 [画面宽米]"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, cv2, scipy.fft as sf; from shortkit import lumen; from shortkit.noise import *; from shortkit.raster import *
OUT,W0,H0=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); FW=float(sys.argv[4]) if len(sys.argv)>4 else 28.; e=lambda k,v:float(os.environ.get(k,v)); SS=int(e('SS','2')); W,H=W0*SS,H0*SS; px=FW/W; T=Tex(1024,8,8); rng=np.random.default_rng(4); C=lambda *a:np.array(a,np.float32)
B=lambda a,m:cv2.GaussianBlur(np.asarray(a,np.float32),(0,0),max(m/px,.3)) if m/px<40 else cv2.resize(cv2.GaussianBlur(cv2.resize(np.asarray(a,np.float32),(W//8,H//8),interpolation=cv2.INTER_AREA),(0,0),m/px/8),(W,H),interpolation=cv2.INTER_LINEAR)
x=(np.arange(W)+.5)*px-FW/2; y=H/2*px-(np.arange(H)+.5)*px; X,Y=np.meshgrid(x.astype(np.float32),y.astype(np.float32)); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); I=lambda s,k,v:np.interp(s,k,v)
from scipy.interpolate import PchipInterpolator as PC
# ---------- 座头鲸 ----------
SK=[0,.012,.04,.09,.15,.22,.30,.38,.48,.58,.68,.78,.87,.94,1.]
WK=PC(SK,[.001,.022,.040,.058,.074,.089,.100,.103,.095,.078,.056,.035,.020,.012,.009]); HK=PC(SK,[.001,.012,.022,.034,.047,.062,.074,.078,.073,.061,.046,.032,.021,.014,.008])
def whale(L,pos,head,bend,pec=(62,62),z0=-.6,pitch=0.,fl=0.,seed=0):
    """返回若干 (顶点, 面, 属性)。属性: s, 横向坐标, 部位(0 身体 1 胸鳍 2 尾鳍), 法线预留"""
    cs=lambda s:(lambda a:np.cumsum(np.concatenate([[0],a[1:]*0+1]))*0)(s); S_=np.linspace(0,1.04,600); an=np.radians(head)+np.pi+np.radians(bend)*(S_-.25)*1.0+np.radians(bend*.8)*np.clip(S_-.55,0,1)**1.5*2; cx=np.cumsum(np.cos(an))*L*(S_[1]); cy=np.cumsum(np.sin(an))*L*S_[1]; i0=np.argmin(abs(S_-.35)); cx-=cx[i0]; cy-=cy[i0]
    def fr(s,lat,z): a=I(s,S_,an); return np.stack([pos[0]+I(s,S_,cx)-np.sin(a)*lat*-1*-1,pos[1]+I(s,S_,cy)+np.cos(a)*lat,z],-1)
    zc=lambda s:z0+pitch*(s-.3)*L+fl*np.clip(s-.55,0,1)**2*L
    out=[]; s=np.linspace(0,1,420); t=np.linspace(0,np.pi,150); S,TT=np.meshgrid(s,t,indexing='ij'); w=WK(S)*L; h=HK(S)*L; q=1.12-.30*sm((S-.55)/.3); lat=w*np.sign(np.cos(TT))*np.abs(np.cos(TT))**.92; up=np.abs(np.sin(TT))**q
    top=np.exp(-(lat/(w*.16+1e-6))**2); z=h*up+zc(S)
    z+=top*L*(.0060*np.exp(-((S-.185)/.030)**2)+.0045*np.exp(-((S-.10)/.06)**2)-.0035*np.exp(-((S-.203)/.010)**2)) # 吻部中脊、气孔前的护水脊
    z+=np.exp(-(lat/(.006*L))**2)*L*.020*np.where(S<.665,np.exp(-((S-.665)/.045)**2),np.exp(-((S-.665)/.016)**2)) # 背鳍
    z+=np.exp(-(lat/(.007*L))**2)*L*.0040*np.clip(np.sin((S-.70)*2*np.pi/.030),0,1)*sm((S-.70)/.04)*sm((.93-S)/.05)     # 尾柄上的节突
    r2=np.random.default_rng(3); 
    for sg in (-1,1):
        for sk in np.linspace(.025,.15,8):
            for f in (.45,.80): lk=sg*float(WK(sk))*L*(f+r2.normal(0,.04)); z+=L*.0024*np.exp(-(((S-sk-r2.normal(0,.003))*L)**2+(lat-lk)**2)/(.0052*L)**2)   # 头部的结节
    out.append((fr(S,lat,z).reshape(-1,3),quads(420,150),np.stack([S,lat/L,S*0],-1).reshape(-1,3)))
    for sg,ph in zip((1,-1),pec): # 胸鳍：约三分之一体长，前缘有结节
        t=np.linspace(0,1,220); v=np.linspace(-1,1,40); a=np.radians(ph-30*t**1.3-0*t); dx=np.cumsum(np.cos(a))/220*.315*L; dy=np.cumsum(np.sin(a))/220*.315*L; c=L*.0385*PC([0,.08,.3,.6,.85,1],[.62,.82,1,.86,.52,.05])(t); kn=1+.10*np.clip(np.sin(t*2*np.pi*6.5+.8),-.3,1)*sm(t/.15); V_,TT=np.meshgrid(v,t); cc=c[:,None]*np.where(V_<0,kn[:,None],1.)
        sx=.245*L+dx[:,None]+V_*cc*np.sin(a)[:,None]; ly=float(WK(.25))*L*.80+dy[:,None]-V_*cc*np.cos(a)[:,None]; zz=zc(.25)+.10*HK(.25)*L-.05*L*TT**1.3+.0075*L*np.sqrt(np.clip(1-V_**2,0,1))*(1-.6*TT)
        out.append((fr(sx/L,sg*ly,zz).reshape(-1,3),quads(220,40),np.stack([TT,V_,np.full_like(TT,1.+.2*(sg<0))],-1).reshape(-1,3)))
    for sg in (1,-1): # 尾鳍
        t=np.linspace(0,1,200); v=np.linspace(0,1,40); V_,TT=np.meshgrid(v,t); le=.945+.105*TT**1.25-.022*np.sin(np.pi*TT); te=1.004+.045*np.sin(np.pi*TT**.75)**.8*(1-.55*TT)+.031*TT**2+.0022*T(TT*9+sg,TT*0+seed,1.6,3); te=np.maximum(te,le+.001); sx=le*(1-V_)+te*V_; ly=(.006+.165*TT)*L; zz=zc(1.)+.010*L*(1-TT)*np.sqrt(np.clip(1-(2*V_-1)**2,0,1))+.004*L+.02*L*TT**2*np.sign(fl or 1)
        out.append((fr(sx,sg*ly,zz).reshape(-1,3),quads(200,40),np.stack([TT,V_,np.full_like(TT,2.+.2*(sg<0))],-1).reshape(-1,3)))
    return out,fr,zc
M,mf,mz=whale(13.6,(-.9,-1.4),24,-20,(66,58),z0=-.86,pitch=.018,fl=-.35,seed=1); K_,kf,kz=whale(5.1,(5.75,3.95),38,24,(70,62),z0=-.62,pitch=-.02,fl=.35,seed=5)
if __name__=='__main__':
    R=Raster(W,H,FW,4)
    for who,A_ in ((0.,M),(1.,K_)):
        for P,F,V in A_: R.draw(P,F,np.concatenate([V,np.full((len(V),1),who)],-1))
    # ---------- 鱼群：一群沙丁鱼绕着鲸散开 ----------
    nf=int(e('FISH','2600')); th=rng.uniform(-2.9,-.35,nf); rad=7.6+rng.normal(0,.85,nf)+1.6*np.sin(th*2.2+1); fx,fy=1.6+rad*1.25*np.cos(th)+rng.normal(0,.25,nf),1.6+rad*np.sin(th)*1.0+rng.normal(0,.25,nf); fa=th+np.pi/2+rng.normal(0,.16,nf); fz=-2.2-rng.gamma(2.,.8,nf); fl=rng.uniform(.17,.27,nf)
    t=np.linspace(0,1,9); wd=np.array([.001,.06,.095,.10,.085,.06,.03,.018,.075]); 
    for q in range(nf):
        bend=.10*np.sin(rng.uniform(0,6.28)); px_=(.5-t)*fl[q]; off=bend*fl[q]*(t**2)*1.2; v=np.stack([np.stack([px_,off+wd*fl[q]*sg,wd*0],-1) for sg in (-1,0,1)],1); v[:,1,2]=.045*fl[q]; ca,sa=np.cos(fa[q]),np.sin(fa[q]); P=np.stack([fx[q]+v[...,0]*ca-v[...,1]*sa,fy[q]+v[...,0]*sa+v[...,1]*ca,fz[q]+v[...,2]],-1).reshape(-1,3); R.draw(P,quads(9,3),np.stack([np.repeat(t,3),np.tile([-1.,0,1.],9),np.full(27,5.),np.full(27,rng.random())],-1))
    hit=R.Z>-1e8; Z=np.where(hit,R.Z,-60.).astype(np.float32); s_,l_,part,who=[R.A[...,k] for k in range(4)]; fish=hit&(part>4.5); body=hit&(part<.5); fin=hit&(part>.5)&(part<1.5); fluke=hit&(part>1.5)&(part<4.5)
    # ---------- 海面：风浪谱合成的高度与坡度 ----------
    kx,ky=np.meshgrid(np.fft.rfftfreq(W,px)*2*np.pi,np.fft.fftfreq(H,px)*2*np.pi); k=np.hypot(kx,ky); wa=np.arctan2(ky,kx); r3=np.random.default_rng(12)
    def sea(k0,k1,rms,spread,d0): a=np.where(k>0,np.maximum(k,1e-6)**-1.9,0)*np.exp(-(k0/np.maximum(k,1e-6))**4)*np.exp(-(k/k1)**2)*(np.cos((wa-d0)/1.)**2*spread+1-spread); f=sf.irfft2(sf.rfft2(r3.standard_normal((H,W)),workers=4)*a,s=(H,W),workers=4); return (f/f.std()*rms).astype(np.float32)
    wv=sea(.9,9.,.050,.75,.9)+sea(6.,45.,.0030,.5,.6); 
    ds=np.minimum(np.where(hit,1.,1.),1); wash=np.exp(-np.clip(-(Z-wv),0,9)/.25)*(hit&~fish); Zh=B(np.where(hit&~fish,np.maximum(Z,-1.2),-1.2),.18); wv=wv+.05*np.clip(Zh+.35,0,1); gy,gx=np.gradient(wv,-px,px); dep=np.maximum(wv-Z,0); wet=hit&(Z>wv)                     # wet: 露出水面的背
    # 折射：竖直视线过水面后按坡度偏转
    def look(a,d): u=X-.25*gx*d; v=Y-.25*gy*d; return cv2.remap(a,((u+FW/2)/px-.5).astype(np.float32),((H/2*px-v)/px-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    d1=np.minimum(dep,3.0)*(~wet)
    # 焦散：逐束追踪折射月光，按深度取三层
    def caus(depth): hh=sf.irfft2(sf.rfft2(wv)*np.exp(-(k*.05)**2),s=(H,W)); b_,a_=np.gradient(hh,-px,px); u=X-.25*a_*depth*1.7; v=Y-.25*b_*depth*1.7; o=np.bincount((np.clip(((H/2*px-v)/px).astype(int),0,H-1)*W+np.clip(((u+FW/2)/px).astype(int),0,W-1)).ravel(),minlength=W*H).reshape(H,W); return B(o,.022)
    c1,c2,c3=caus(1.2),caus(3.5),caus(9.); cz=np.where(dep<2.2,c1+(c2-c1)*np.clip(dep/2.2,0,1),c2+(c3-c2)*np.clip((dep-2.2)/5,0,1))
    # ---------- 皮肤 ----------
    LL=np.where(who>.5,5.1,13.6); a=s_*LL; b=l_*LL; sd=np.where(who>.5,3.7,0.); n1=fbm(T,a+sd,b+sd,.35,5,.55,i0=1); n2=ridged(T,a*.35+sd,b,2.2,4,.55,i0=3); n3=fbm(T,a+sd,b,3.,4,.6,i0=5)
    skin=C(.030,.046,.066)[None,None]*(1+.16*n1[...,None]+.07*n3[...,None]); skin=skin+C(.09,.10,.105)*(np.clip(n2-.70,0,1)*.8)[...,None]; skin=np.where((who>.5)[...,None],skin*1.45+C(.008,.010,.011),skin)
    fm=np.clip(.55+.55*fbm(T,s_*4.2+who*3,l_*.45+part*3,.9,4,.55,i0=2)+1.1*(s_-.35)-.25*(l_>.35),0,1); finc=C(.055,.070,.085)*(1-fm[...,None])+C(.62,.66,.66)*fm[...,None]; skin=np.where(fin[...,None],finc,skin); skin=np.where(fluke[...,None],C(.045,.060,.078)*(1+.35*fbm(T,s_*3,l_*1.5+part*3,1.2,4,i0=4))[...,None],skin); skin=np.where(fish[...,None],(C(.10,.17,.20)*(1-np.abs(l_))[...,None]+C(.16,.22,.24)*(.4+who)[...,None]*np.abs(l_)[...,None]),skin); skin=np.clip(skin,.006,1).astype(np.float32)
    # 法线与光照（月光入水后折到 48° 仰角，影子由高度图扫出）
    Zs=np.where(hit,Z,np.nan); Zf=np.where(hit,Z,-6.); Zb=B(Zf,.012)+.0016*np.where(body,n3+1.2*np.clip(.5-n2,0,1),0); ny_,nx_=np.gradient(Zb,-px,px); lim=np.hypot(nx_,ny_); kk=np.minimum(1,2.2/np.maximum(lim,1e-6)); nx_*=kk; ny_*=kk; N_=np.stack([-nx_,-ny_,np.ones_like(nx_)],-1); N_/=np.linalg.norm(N_,axis=-1,keepdims=True); az=np.radians(166); el=np.radians(50); Ld=C(np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)); nl=np.clip(N_@Ld,0,1)
    sh=np.zeros((H,W),np.float32); 
    for q in range(1,26):
        t_=q*.10; M_=np.float32([[1,0,-Ld[0]/Ld[2]*t_/px],[0,1,Ld[1]/Ld[2]*t_/px]]); zz=cv2.warpAffine(Zf,M_,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP if False else cv2.INTER_LINEAR,borderValue=-6.); sh=np.maximum(sh,np.clip((zz-(Zf+t_))/.12,0,1))
    sh=B(sh,.05); ext_=C(.36,.075,.045); dn=np.exp(-ext_*(dep*1.3)[...,None]); upw=np.exp(-ext_*dep[...,None]); sky=C(.34,.62,.95)*(.55+.45*N_[...,2:3]); sun=C(1.55,1.40,1.18)
    lit=skin*((nl*(1-.85*sh)*np.clip(cz,.25,3.6)**.9)[...,None]*sun*e('SUN','1.25')+sky*e('SKYL','.42'))*dn*upw
    # 水体自身的颜色：散射光 + 被浪聚散的光柱
    sha=np.stack([B(cv2.warpAffine(c3,np.float32([[1,0,-Ld[0]/Ld[2]*z_/px],[0,1,Ld[1]/Ld[2]*z_/px]]),(W,H),borderMode=cv2.BORDER_REFLECT),.15+.05*z_) for z_ in (1,4,9)],0).mean(0); big=np.exp(.22*fbm(T,X,Y,.05,3,.5,i0=6)); blk=B(np.where(hit&~fish,1.,0.),.5)
    deep=C(.0045,.040,.085)*(big*(.35+.75*np.clip(sha,.2,3.)))[...,None]+C(.003,.022,.022)*(np.clip(fbm(T,X+3,Y,.035,3,i0=2),0,2))[...,None]; ins=deep*(1-np.exp(-C(.55,.17,.13)*dep[...,None]))*(1-.30*blk[...,None])
    col=np.where(hit[...,None],lit,0)+ins
    np.savez('/tmp/w16.npz',col=col.astype(np.float32),gx=gx,gy=gy) if e('DBG','0') else None
    # ---------- 发光浮游生物：翼尖、尾鳍、体侧被搅动的水 ----------
    acc=np.zeros(W*H,np.float64); acc2=np.zeros(W*H,np.float64)
    def put(xx,yy,w_,layer): 
        ix=((xx+FW/2)/px).astype(int); iy=((H/2*px-yy)/px).astype(int); ok=(ix>=0)&(ix<W)&(iy>=0)&(iy<H); layer+=np.bincount(iy[ok]*W+ix[ok],weights=w_[ok],minlength=W*H)
    def curl(xx,yy,f,i): h_=.02; g=lambda u,v:T(u[None],v[None],f,i)[0]; return (g(xx,yy+h_)-g(xx,yy-h_))/(2*h_*f*6),-(g(xx+h_,yy)-g(xx-h_,yy))/(2*h_*f*6)
    def trail(fr,L,s0,lat0,length,N,wid,amp,b0,z): # 从身体某点向后拖出的尾迹：随时间变宽、打旋、熄灭
        u=rng.random(N)**1.35; ss=s0+u*length/L; j=rng.normal(0,1,N)*(wid*(.18+1.25*u)); p=fr(np.minimum(ss,1.035),lat0+j,np.zeros(N)); ex=np.clip(ss-1.035,0,9)*L; dr=fr(np.array([1.03,1.0]),np.zeros(2),np.zeros(2)); dv=(dr[0]-dr[1])/np.linalg.norm(dr[0]-dr[1]); xx=p[:,0]+dv[0]*ex; yy=p[:,1]+dv[1]*ex
        for f,g_,i in ((.32,1.,1),(.8,.55,2),(2.,.28,3)): a_,b_=curl(xx,yy,f,i); xx=xx+a_*amp*g_*(.15+u*1.5); yy=yy+b_*amp*g_*(.15+u*1.5)
        w_=b0*np.exp(-u*2.3)*np.minimum(rng.pareto(1.7,N)+.2,30); return xx,yy,w_
    scale=W/1920
    for fr,L,zf in ((mf,13.6,1.),(kf,5.1,.8)):
        for sg in (1,-1):
            for q in range(26): f_=q/25; put(*trail(fr,L,.245+f_*.20+.02,sg*(WK(.25)*L*.8+f_*.235*L),L*.55,int(26000*zf*(.35+f_)),.05*L*.35,.55*L/13.6+.12,.55*(.25+f_**2),0),acc)   # 胸鳍后缘
            put(*trail(fr,L,.30,sg*WK(.33)*L*1.02,L*.62,int(150000*zf),.030*L,.35*L/13.6+.08,.40,0),acc)           # 体侧剪切层
            for q in range(14): f_=q/13; put(*trail(fr,L,1.0+.03*f_,sg*(.01+.16*f_)*L,L*.75,int(30000*zf),.030*L,.95*L/13.6+.15,.75*(.35+f_),0),acc)  # 尾鳍尾流
    for q in range(nf): n_=60; u=rng.random(n_); put(fx[q]-np.cos(fa[q])*(fl[q]*.4+u*.9)+rng.normal(0,.02+.05*u),fy[q]-np.sin(fa[q])*(fl[q]*.4+u*.9)+rng.normal(0,.02+.05*u),np.exp(-u*2.5)*.55*np.exp(fz[q]*.12)*rng.pareto(2.,n_),acc)
    N0=int(90000); put(rng.uniform(-FW/2,FW/2,N0),rng.uniform(-H*px/2,H*px/2,N0),np.minimum(rng.pareto(1.5,N0)*.35,14),acc)           # 散布在海里的零星闪光
    acc=(acc.reshape(H,W)*(1/(px/.00859)**2)*.5).astype(np.float32); edge=(B(hit&~fish,.05)*(1-(hit&~fish)))*np.exp(-np.clip(-Zh,0,9)/1.0); crest=np.clip((wv-.105)/.07,0,1)*np.clip(ridged(T,X,Y,1.3,4,.6,i0=4)-.35,0,1)
    acc=acc+edge*np.clip(.6+T(X,Y,.8,3),0,2)*2.2+crest*e('CREST','.35'); acc*=1-.80*(hit&~fish); g1,g2,g3,g4=B(acc,.010),B(acc,.05),B(acc,.20),B(acc,.75); GL=e('GLOW','.085')
    glow=(g1*.60+g2*.55)[...,None]*C(.16,.82,1.05)+(g2*.40+g3*.90)[...,None]*C(.020,.66,.74)+(g4*1.35)[...,None]*C(.004,.26,.55); glow=glow*GL; col=col+glow+np.where(hit[...,None],skin*(g3*1.6+g4*2.2)[...,None]*C(.05,.8,1.05)*GL*2.2,0)
    # ---------- 过水面：折射、天空倒影、月光碎点、白沫、呼出的水雾 ----------
    out=np.stack([look(col[...,c],d1) for c in range(3)],-1); sl=np.hypot(gx,gy); F_=.055+.55*np.clip(1-1/np.sqrt(1+sl**2),0,1)**1.0; skyc=C(.13,.23,.42)*(1+2.6*np.clip(-gx*Ld[0]*-1.6-gy*Ld[1]*-1.6,-.35,.9))[...,None]; out=out*(1-F_[...,None])+skyc*(F_*1.7)[...,None]
    sx,sy=np.cos(az)*.40,np.sin(az)*.40; g5=sea(20.,260.,.0024,.3,.4); q2,q1=np.gradient(g5,-px,px); gl=np.exp(-((-(gx*1.35+q1)-sx)**2+(-(gy*1.35+q2)-sy)**2)/(2*.034**2)); out=out+(gl*1.1+B(gl,.05)*.8)[...,None]*C(1.,.93,.82)*e('GLINT','1.5')
    dry=np.where(wet,1.,0.); dry=B(dry,.020); Zd=B(Zf,.09)+.012*T(X,Y,.9,2); dy_,dx_=np.gradient(Zd,-px,px); Nd=np.stack([-dx_,-dy_,np.ones_like(dx_)],-1); Nd/=np.linalg.norm(Nd,axis=-1,keepdims=True); H_=Nd@((Ld+C(0,0,1))/np.linalg.norm(Ld+C(0,0,1))); sp=np.clip(H_,0,1)**60*.34+np.clip(H_,0,1)**10*.050; dc=skin*(np.clip(Nd@Ld,0,1)[...,None]*sun*1.15+sky*.75)+sp[...,None]*sun*.8+C(.010,.018,.030); out=out*(1-dry[...,None])+dc*dry[...,None]
    line=np.exp(-((Z-wv)/.035)**2)*(hit&~fish); foam=np.clip(B(line,.03)*1.6+B(line,.16)*1.5-.10,0,1.2)*np.clip(ridged(T,X,Y,2.4,5,.62,i0=1)*1.7-.42,0,1)+np.clip(B(line,.45)*2.-.05,0,1)*np.clip(ridged(T,X,Y,1.1,6,.62,i0=2)*2.0-1.0,0,1)*.6; foam=np.clip(foam,0,1); out=out*(1-foam[...,None]*.85)+C(.62,.74,.84)*foam[...,None]*.85
    bh=mf(np.array([.205]),np.array([0.]),np.zeros(1))[0]; u_,v_=X-bh[0]+.9,Y-bh[1]-.35; rr=np.hypot(u_/1.75,v_/1.15); wp=.55*T(X,Y,.35,1)+.30*T(X,Y,.8,2); mist=np.exp(-(np.clip(rr+wp*.30,0,9)/.85)**1.7)*np.clip(.70+.30*fbm(T,X+.35*wp,Y+.2*wp,.42,6,.55,i0=3),0,1.6); mist=np.clip(mist*e('MIST','.34'),0,.92); mlit=.55+.75*np.clip(mist-B(cv2.warpAffine(mist,np.float32([[1,0,.35/px],[0,1,-.08/px]]),(W,H)),.12)+.3,0,1); out=out*(1-mist[...,None])+(C(.52,.64,.78)*mlit[...,None])*mist[...,None]
    out=cv2.resize(out.astype(np.float32),(W0,H0),interpolation=cv2.INTER_AREA); b=np.minimum(out,5); out=out+cv2.GaussianBlur(b,(0,0),W0*.006)*.06+cv2.GaussianBlur(b,(0,0),W0*.03)*.05; lumen.write_exr(OUT,out); print('ok',np.percentile(out,[50,90,99,99.9]))
