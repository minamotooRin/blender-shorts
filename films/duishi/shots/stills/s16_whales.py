"""第 16 段 母与子：月夜的小笠原海面，从天顶正下看，画面宽 28.5 米。座头鲸母子贴着水面滑行，翼尖和尾鳍搅动的浮游生物发出蓝绿光。
俯视 + 平行投影 = 每个像素只有一条竖直视线，所以水的折射、吸收、焦散和倒影都能直接算出来，不需要随机采样。
用法 python s16_whales.py 输出.exr 宽 高 [画面宽米]"""
import sys, os; from pathlib import Path; D=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=shots(D)
import numpy as np, cv2, scipy.fft as sf; from shortkit import lumen; from shortkit.noise import *; from shortkit.raster import *
OUT,W0,H0=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); FW=float(sys.argv[4]) if len(sys.argv)>4 else 28.5; e=lambda k,v:float(os.environ.get(k,v)); SS=int(e('SS','2')); W,H=W0*SS,H0*SS; px=FW/W; T=Tex(1024,8,8); rng=np.random.default_rng(4); C=lambda *a:np.array(a,np.float32)
B=lambda a,m:cv2.GaussianBlur(np.asarray(a,np.float32),(0,0),max(m/px,.3)) if m/px<40 else cv2.resize(cv2.GaussianBlur(cv2.resize(np.asarray(a,np.float32),(W//8,H//8),interpolation=cv2.INTER_AREA),(0,0),m/px/8),(W,H),interpolation=cv2.INTER_LINEAR)
x=(np.arange(W)+.5)*px-FW/2; y=H/2*px-(np.arange(H)+.5)*px; X,Y=np.meshgrid(x.astype(np.float32),y.astype(np.float32)); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); I=lambda s,k,v:np.interp(s,k,v)
import humpback as hb; from numba import njit,prange
M,K_,ms,ks=hb.pair(T)
def wake(masks,FW,H_W,secs=7.5,Np=700000):
    """荧光尾迹：两头鲸沿各自的弧线游来，推开并搅动海水（二维不可压缩流），水的剪切率高的地方点亮浮游生物，光点随水流走并熄灭。"""
    gw,gh=960,int(960*H_W); dx=FW/gw; dt=.035; n=int(secs/dt); kx,ky=np.meshgrid(np.fft.rfftfreq(gw)*2*np.pi,np.fft.fftfreq(gh)*2*np.pi); k2=kx**2+ky**2; k2[0,0]=1; r=np.random.default_rng(2)
    u=np.zeros((gh,gw),np.float32); v=u.copy(); jx,iy=np.meshgrid(np.arange(gw,dtype=np.float32),np.arange(gh,dtype=np.float32)); wx=(jx+.5)*dx-FW/2; wy=(gh/2-iy-.5)*dx
    P=np.zeros((Np,2),np.float32); L=np.zeros(Np,np.float32); ptr=0; ne=Np//n; tb=[Tex(512,8,4)]
    for q in range(n):
        tau=(n-1-q)*dt; full=np.zeros_like(u); bu,bv=np.zeros_like(u),np.zeros_like(u); src=np.zeros_like(u)
        for m,fl,pos,head,spd,Rt in masks:
            be=-spd*tau/Rt; h=np.radians(head); c=(pos[0]-np.sin(h)*Rt,pos[1]+np.cos(h)*Rt); cb,sb=np.cos(be),np.sin(be) # 绕转弯圆心倒转
            cx,cy=(c[0]+FW/2)/dx-.5,gh/2-c[1]/dx-.5; A=np.float32([[cb,sb,cx-cb*cx-sb*cy],[-sb,cb,cy+sb*cx-cb*cy]]); mm=cv2.warpAffine(m,A,(gw,gh)); ff=cv2.warpAffine(fl,A,(gw,gh)); w=spd/Rt; bu+=mm*(-w*(wy-c[1])); bv+=mm*(w*(wx-c[0])); full=np.maximum(full,mm); src+=ff*(.5+.5*np.sin(tau*2*np.pi/3.2)**2)
        a=np.clip(full,0,1); u=u*(1-a)+bu; v=v*(1-a)+bv
        s_=np.minimum(src,1)*.55; h_=q*.05; g=.02; N1=tb[0](wx+h_,wy,.55,q//40%4)-0; gy_,gx_=np.gradient(N1,-dx,dx); u+=s_*gy_*dt*.42; v-=s_*gx_*dt*.42; N2=tb[0](wx-h_,wy+h_,1.4,1+q//25%3); gy_,gx_=np.gradient(N2,-dx,dx); u+=.012*dt*gy_; v-=.012*dt*gx_
        fu,fv=sf.rfft2(u,workers=4),sf.rfft2(-v,workers=4); d=(kx*fu+ky*fv)/k2; d[0,0]=0; vs_=np.exp(-k2*.026); u=sf.irfft2((fu-kx*d)*vs_,s=u.shape,workers=4); v=-sf.irfft2((fv-ky*d)*vs_,s=u.shape,workers=4)
        mx_=jx-u*dt/dx; my_=iy+v*dt/dx; u=cv2.remap(u,mx_.astype(np.float32),my_.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)*.996; v=cv2.remap(v,mx_.astype(np.float32),my_.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)*.996
        uy,ux=np.gradient(u,-dx,dx); vy,vx=np.gradient(v,-dx,dx); sh=np.sqrt(2*ux**2+2*vy**2+(uy+vx)**2); e_=np.clip(sh-1.4,0,9)**1.15*(1-.85*a)*sm(cv2.resize(cv2.GaussianBlur(cv2.resize(full,(240,gh//4)),(0,0),1.1/dx/4),(gw,gh))/.10); 
        pr=np.cumsum(e_.ravel().astype(np.float64)); 
        if pr[-1]>1e-6:
            ix=np.searchsorted(pr,r.random(ne)*pr[-1]); i_,j_=np.unravel_index(np.minimum(ix,e_.size-1),e_.shape); s0=slice(ptr,ptr+ne); P[s0,0]=wx[0,j_]+r.uniform(-.5,.5,ne)*dx; P[s0,1]=wy[i_,0]+r.uniform(-.5,.5,ne)*dx; L[s0]=min(pr[-1]/900.,3.)*np.minimum(r.pareto(1.9,ne)+.25,12)*np.exp(-tau/2.1); ptr+=ne
        adv(P,ptr,u,v,FW,dx,gw,gh,dt)
        if q%4==0: P[:ptr]+=r.normal(0,.010,(ptr,2)).astype(np.float32)
    return P[:ptr],L[:ptr],u,v
@njit(parallel=True,fastmath=True)
def adv(P,n,u,v,FW,dx,gw,gh,dt):
    for i in prange(n):
        x=(P[i,0]+FW/2)/dx-.5; y=gh/2-P[i,1]/dx-.5; a=int(np.floor(x)); b=int(np.floor(y))
        if a<0 or b<0 or a>=gw-1 or b>=gh-1: continue
        f=x-a; g=y-b; P[i,0]+=dt*((u[b,a]*(1-f)+u[b,a+1]*f)*(1-g)+(u[b+1,a]*(1-f)+u[b+1,a+1]*f)*g); P[i,1]+=dt*((v[b,a]*(1-f)+v[b,a+1]*f)*(1-g)+(v[b+1,a]*(1-f)+v[b+1,a+1]*f)*g)
if __name__=='__main__':
    R=Raster(W,H,FW,8)
    for who,A_ in ((0.,M),(1.,K_)):
        for P,F,V,N in A_: R.draw(P,F,np.concatenate([V,N,np.full((len(V),1),who)],-1))
    # ---------- 鱼群：一群沙丁鱼从母鲸背侧绕开 ----------
    nf=int(e('FISH','3000')); th=rng.uniform(-1.75,.55,nf); rad=7.0+rng.normal(0,.95,nf)+1.1*np.sin(th*2.4+1); fx,fy=-1.0+rad*1.30*np.cos(th)+rng.normal(0,.3,nf),1.2+rad*np.sin(th)+rng.normal(0,.3,nf); fa=th+np.pi/2+rng.normal(0,.13,nf); fz=-3.2-rng.gamma(2.,1.1,nf); fl=rng.uniform(.16,.24,nf)
    t=np.linspace(0,1,9); wd=np.array([.001,.045,.070,.075,.064,.045,.024,.014,.060])
    for q in range(nf):
        bend=.09*np.sin(rng.uniform(0,6.28)); px_=(.5-t)*fl[q]; off=bend*fl[q]*(t**2)*1.2; v=np.stack([np.stack([px_,off+wd*fl[q]*sg,wd*0],-1) for sg in (-1,0,1)],1); v[:,1,2]=.045*fl[q]; ca,sa=np.cos(fa[q]),np.sin(fa[q]); P=np.stack([fx[q]+v[...,0]*ca-v[...,1]*sa,fy[q]+v[...,0]*sa+v[...,1]*ca,fz[q]+v[...,2]],-1).reshape(-1,3); a_=np.tile([-1.,0,1.],9); R.draw(P,quads(9,3),np.stack([np.repeat(t,3),a_,np.zeros(27),np.full(27,9.),-sa*a_*.6,ca*a_*.6,np.ones(27),np.full(27,rng.random())],-1))
    hit=R.Z>-1e8; Z=np.where(hit,R.Z,-60.).astype(np.float32); s_,l_,q_=[R.A[...,k] for k in range(3)]; part=np.where(hit,R.A[...,3],-1); who=R.A[...,7]; Ng=R.A[...,4:7]/(np.linalg.norm(R.A[...,4:7],axis=-1,keepdims=True)+1e-9); fish=part>8; ani=hit&~fish; body=hit&(part<.5); dor=hit&(np.abs(part-1)<.5); fin=hit&(part>1.5)&(part<3.5); fluke=hit&(np.abs(part-4)<.5)
# ---------- 海面：风浪谱合成的高度与坡度 ----------
    kx,ky=np.meshgrid(np.fft.rfftfreq(W,px)*2*np.pi,np.fft.fftfreq(H,px)*2*np.pi); k=np.hypot(kx,ky); wa=np.arctan2(ky,kx); r3=np.random.default_rng(12)
    def sea(k0,k1,rms,spread,d0): a=np.where(k>0,np.maximum(k,1e-6)**-1.9,0)*np.exp(-(k0/np.maximum(k,1e-6))**4)*np.exp(-(k/k1)**2)*(np.cos((wa-d0)/1.)**2*spread+1-spread); f=sf.irfft2(sf.rfft2(r3.standard_normal((H,W)),workers=4)*a,s=(H,W),workers=4); return (f/f.std()*rms).astype(np.float32)
    wv=sea(.9,9.,.050,.75,.9)+sea(6.,45.,.0028,.5,.6)
    # 身体贴近水面处推起的涟漪：从轮廓一圈圈荡开，强弱随水流变化
    near=(ani&(Z>-.55)).astype(np.uint8); dist=cv2.distanceTransform(1-near,cv2.DIST_L2,5).astype(np.float32)*px; Zh=B(np.where(ani,np.maximum(Z,-1.2),-1.2),.18); wob=T(X,Y,.35,2)*.9+T(X,Y,.9,4)*.35
    wv=wv+.05*np.clip(Zh+.35,0,1)+.0085*np.cos(2*np.pi*dist/.46+wob*1.6)*np.exp(-dist/1.1)*np.clip(.55+.6*T(X,Y,.22,5),0,1.4)*(dist>0)*sm(dist/.10); gy,gx=np.gradient(wv,-px,px); dep=np.maximum(wv-Z,0); wet=ani&(Z>wv)      # wet: 露出水面的部分
    # 折射：竖直视线过水面后按坡度偏转
    def look(a,d): u=X-.25*gx*d; v=Y-.25*gy*d; return cv2.remap(a,((u+FW/2)/px-.5).astype(np.float32),((H/2*px-v)/px-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    d1=np.minimum(dep,2.2)*(~wet)
    # 焦散：逐束追踪折射月光，按深度取三层
    def caus(depth): hh=sf.irfft2(sf.rfft2(wv)*np.exp(-(k*.05)**2),s=(H,W)); b_,a_=np.gradient(hh,-px,px); u=X-.25*a_*depth*1.7; v=Y-.25*b_*depth*1.7; o=np.bincount((np.clip(((H/2*px-v)/px).astype(int),0,H-1)*W+np.clip(((u+FW/2)/px).astype(int),0,W-1)).ravel(),minlength=W*H).reshape(H,W); return B(o,.022)
    c1,c2,c3=caus(1.2),caus(3.5),caus(9.); cz=np.where(dep<2.2,c1+(c2-c1)*np.clip(dep/2.2,0,1),c2+(c3-c2)*np.clip((dep-2.2)/5,0,1)); cz=1+(cz-1)*sm(dep/.35)
    # ---------- 皮肤：背部石板蓝黑，腹面与喉褶灰白，交界处是不规则的斑驳 ----------
    cf=who>.5; LL=np.where(cf,4.9,13.6); av=np.abs(l_); sd=np.where(cf,3.7,0.); a=s_*LL+sd; b=l_*LL*.42; n1=fbm(T,a,b,.40,5,.55,i0=1); n2=ridged(T,a*.35,b,2.0,4,.55,i0=3); n3=fbm(T,a,b,3.2,4,.6,i0=5); n4=fbm(T,a,b,1.3,5,.6,i0=6)
    edge_=np.interp(s_,[0,.08,.20,.32,.45,.58,.70,.85,1],[.70,.67,.64,.60,.62,.70,.84,1.02,1.2]); wt=sm((av-edge_+.055*n4+.05*n1)/.085)*body
    darkc=C(.026,.040,.058)*(1+.20*n1+.10*n3)[...,None]+C(.030,.036,.040)*(np.clip(n4-.55,0,1.5)*.55+np.clip(n2-.74,0,1)*1.0)[...,None]; darkc=np.where(cf[...,None],darkc*1.5+C(.010,.013,.016),darkc)
    palec=C(.50,.545,.555)*(.80+.13*n1+.07*n3)[...,None]*(1-.42*np.clip(q_,0,1)*body)[...,None]; skin=darkc*(1-wt[...,None])+palec*wt[...,None]
    # 胸鳍：白底带墨色斑块，斑块沿翼展拉长，前缘和翼尖更白；尾鳍：深色，后缘有磨损的浅边
    fs=np.where(cf,2.3,0.)+part*3.1; fm=fbm(T,s_*3.4+fs,l_*.42+fs,1.15,6,.68,i0=2); fw_=sm((.40+.60*fm+.55*np.exp(-(l_/.16)**2)+.50*sm((s_-.62)/.3)-1.25*sm((.30-s_)/.24)-.06)/.80); finc=darkc*(1-fw_[...,None])+C(.40,.455,.48)*(.86+.12*fbm(T,s_*9+fs,l_*2,2.,3,i0=4))[...,None]*fw_[...,None]; skin=np.where(fin[...,None],finc,skin)
    skin=np.where(fluke[...,None],darkc*1.05+C(.10,.115,.12)*(np.clip(fbm(T,s_*4+fs,l_*1.6,1.5,5,.6,i0=4)-.35,0,1.2)*.40+.30*np.exp(-((1-l_)/.05)**2)*(.6+.4*n3)+.10*np.exp(-(l_/.10)**2))[...,None],skin); skin=np.where(dor[...,None],darkc*1.1,skin)
    rs=np.random.default_rng(9); sc=np.zeros((H,W),np.float32)                                                   # 藤壶留下的圆疤与同类划出的细痕
    for A0,cnt,Lw in ((0,130,13.6),(1,20,4.9)):
        for _ in range(cnt):
            s0,l0,r0=rs.beta(1.3,1.9)*.92,rs.uniform(-.85,.85),rs.uniform(.022,.055)*(.6 if A0 else 1); m_=(cf==bool(A0))&body&(np.abs(s_-s0)<.012)&(np.abs(l_-l0)<.03)
            if m_.any(): dd=np.hypot((s_[m_]-s0)*Lw,(l_[m_]-l0)*Lw*.42); sc[m_]=np.maximum(sc[m_],np.exp(-((dd-r0)/(.30*r0))**2)*rs.uniform(.3,1))
    skin=skin+(sc*.13*(1-.7*wt))[...,None]*C(1.,1.02,1.0)
    skin=np.where(fish[...,None],(C(.10,.17,.20)*(1-av)[...,None]+C(.20,.27,.29)*(.35+who)[...,None]*av[...,None]),skin); skin=np.clip(skin,.006,1).astype(np.float32)
    # 法线与光照（月光入水后折到约 50° 仰角，影子由高度图扫出）
    bh_=np.where(ani,.0016*n3+.0028*np.clip(.55-n2,0,1)+.0008*fbm(T,a,b,9.,3,.6,i0=2),0).astype(np.float32); bh_=bh_*(1-.60*B(np.where(wet,1.,0.),.10)); by,bx=np.gradient(bh_,-px,px); lm=np.hypot(bx,by); kk=np.minimum(1,.35/np.maximum(lm,1e-6)); N_=np.where(hit[...,None],Ng,C(0,0,1)); N_=N_-np.stack([bx*kk,by*kk,0*bx],-1)*ani[...,None]; N_/=np.linalg.norm(N_,axis=-1,keepdims=True); az=np.radians(166); el=np.radians(50); Ld=C(np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)); nl=np.clip((N_@Ld+.10)/1.10,0,1)
    Zf=np.where(hit,Z,-9.); sh=np.zeros((H,W),np.float32)
    for q in range(1,30):
        t_=q*.10; M_=np.float32([[1,0,-Ld[0]/Ld[2]*t_/px],[0,1,Ld[1]/Ld[2]*t_/px]]); zz=cv2.warpAffine(Zf,M_,(W,H),flags=cv2.INTER_LINEAR,borderValue=-9.); sh=np.maximum(sh,np.clip((zz-(Zf+t_)-.05)/.16,0,1)*(1-.018*q))
    sh=B(sh,.045); ao=np.clip(1-(B(np.maximum(Zf,Z-1.2),.32)-Z)*.55,.45,1.08); ext_=C(.34,.070,.042); dn=np.exp(-ext_*(dep*1.3)[...,None]); upw=np.exp(-ext_*dep[...,None]); sky=C(.32,.60,.95)*(.50+.50*N_[...,2:3])*ao[...,None]; sun=C(1.55,1.42,1.22)
    lit=skin*((nl*(1-.88*sh)*np.clip(cz,.30,3.2)**.8)[...,None]*sun*e('SUN','1.45')+sky*e('SKYL','.50'))*dn*upw
    # 水体自身的颜色：散射光 + 被浪聚散的光柱
    sha=np.stack([B(cv2.warpAffine(c3,np.float32([[1,0,-Ld[0]/Ld[2]*z_/px],[0,1,Ld[1]/Ld[2]*z_/px]]),(W,H),borderMode=cv2.BORDER_REFLECT),.15+.05*z_) for z_ in (1,4,9)],0).mean(0); big=np.exp(.22*fbm(T,X,Y,.05,3,.5,i0=6)); blk=B(np.where(ani,np.exp(np.clip(Z,-9,0)/3.),0.),.7); sdw=B(cv2.warpAffine(np.where(ani,1.,0.).astype(np.float32),np.float32([[1,0,-Ld[0]/Ld[2]*4./px],[0,1,Ld[1]/Ld[2]*4./px]]),(W,H)),.9)
    deep=C(.0045,.038,.082)*(big*(.35+.75*np.clip(sha,.2,3.)))[...,None]+C(.003,.022,.022)*(np.clip(fbm(T,X+3,Y,.035,3,i0=2),0,2))[...,None]; ins=deep*(1-np.exp(-C(.55,.17,.13)*dep[...,None]))*(1-.25*blk-.30*sdw)[...,None]
    col=np.where(hit[...,None],lit,0)+ins
    # ---------- 发光浮游生物：由尾迹的流体模拟给出 ----------
    def low(m_): return cv2.resize(m_.astype(np.float32),(960,int(960*H/W)),interpolation=cv2.INTER_AREA)
    vis=np.exp(np.clip(Z,-9,0)/2.6); mm_,mc_=low(ani*(~cf)*vis),low(ani*cf*vis); fm_,fc_=low(fluke*(~cf)*1.),low(fluke*cf*1.); pm,pc=ms(np.array([[.30,0,0]]))[0],ks(np.array([[.30,0,0]]))[0]
    Pt,Lt,u_,v_=wake([(mm_,fm_,pm,14.,1.55,-21.),(mc_,fc_,pc,8.,1.65,-12.)],FW,H/W,secs=e('SECS','7.5'))
    if e('DUMP','0'): np.savez('/tmp/wk.npz',Pt=Pt,Lt=Lt,u=u_,v=v_,m=mm_,c=mc_,fm=fm_,fc=fc_,pm=pm,pc=pc); print('wake',len(Lt),np.percentile(Lt,[50,90,99]),np.abs(u_).max()); sys.exit()
    def put(xx,yy,w_): ix=((xx+FW/2)/px).astype(int); iy=((H/2*px-yy)/px).astype(int); ok=(ix>=0)&(ix<W)&(iy>=0)&(iy<H); return np.bincount(iy[ok]*W+ix[ok],weights=w_[ok],minlength=W*H).reshape(H,W).astype(np.float32)
    nrm=(.00859/px)**2; acc=put(Pt[:,0],Pt[:,1],Lt)*nrm; n_=50; u=rng.random((nf,n_)); acc+=put((fx[:,None]-np.cos(fa)[:,None]*(fl[:,None]*.4+u*.7)+rng.normal(0,.015,(nf,n_))).ravel(),(fy[:,None]-np.sin(fa)[:,None]*(fl[:,None]*.4+u*.7)+rng.normal(0,.015,(nf,n_))).ravel(),(np.exp(-u*3.)*np.exp(fz*.22)[:,None]*rng.pareto(2.,(nf,n_))*.22).ravel())*nrm
    N0=70000; acc+=put(rng.uniform(-FW/2,FW/2,N0),rng.uniform(-H*px/2,H*px/2,N0),np.minimum(rng.pareto(1.6,N0)*.22,9))*nrm
    crest=.45+1.15*sm((np.hypot(gx,gy)-.02)/.13); acc*=crest*np.where(ani,np.exp(-np.clip(dep,0,9)*.2)*.16,1.)        # 波纹的坡面上扰动更强，也更亮
    g0,g1,g2,g3,g4=acc,B(acc,.018),B(acc,.07),B(acc,.24),B(acc,.80); GL=e('GLOW','.115')
    glow=(g0*.10+g1*.50)[...,None]*C(.14,.74,.95)+(g2*.85)[...,None]*C(.030,.56,.80)+(g3*1.35)[...,None]*C(.008,.38,.62)+(g4*1.9)[...,None]*C(.002,.17,.42); glow=glow*GL; glow=glow/(1+glow.max(-1,keepdims=True)*.55); col=col+glow+np.where(ani[...,None],skin*(g3*1.6+g4*2.6)[...,None]*C(.04,.62,1.)*GL*2.6,0)
    # ---------- 过水面：折射、天空倒影、月光碎点、水线 ----------
    out=np.stack([look(col[...,c],d1) for c in range(3)],-1); sl=np.hypot(gx,gy); F_=.050+.55*np.clip(1-1/np.sqrt(1+sl**2),0,1); skyc=C(.13,.23,.42)*(1+2.6*np.clip(gx*Ld[0]*1.6+gy*Ld[1]*1.6,-.35,.9))[...,None]; out=out*(1-F_[...,None])+skyc*(F_*1.7)[...,None]
    sx,sy=np.cos(az)*.40,np.sin(az)*.40; g5=sea(20.,260.,.0024,.3,.4); q2,q1=np.gradient(g5,-px,px); gl=np.exp(-((-(gx*1.35+q1)-sx)**2+(-(gy*1.35+q2)-sy)**2)/(2*.034**2))*(1-wet); out=out+(gl*.9+B(gl,.05)*.55)[...,None]*C(1.,.94,.85)*e('GLINT','1.2')
    dry=B(np.where(wet,1.,0.),.018); hv=(Ld+C(0,0,1))/np.linalg.norm(Ld+C(0,0,1)); H_=np.clip(N_@hv,0,1); film=np.clip(.6+.5*T(X,Y,2.2,3),0,1); sp=H_**120*.55*film+H_**22*.075; dc=skin*(nl[...,None]*(1-.88*sh)[...,None]*sun*.95*C(.86,.97,1.10)+sky*.72)+sp[...,None]*C(1.35,1.42,1.45)+C(.35,.55,.85)*(.030*(1-N_[...,2:3])**2+.012); out=out*(1-dry[...,None])+dc*dry[...,None]
    line=np.exp(-((Z-wv)/.022)**2)*ani; foam=np.clip(B(line,.020)*.9,0,1)*np.clip(fbm(T,X,Y,1.6,4,.55,i0=1)*.6+.25,0,1); out=out*(1-foam[...,None]*.38)+C(.45,.66,.80)*foam[...,None]*.38
    out=cv2.resize(out.astype(np.float32),(W0,H0),interpolation=cv2.INTER_AREA); b=np.minimum(out,5); out=out+cv2.GaussianBlur(b,(0,0),W0*.006)*.06+cv2.GaussianBlur(b,(0,0),W0*.03)*.05; lumen.write_exr(OUT,out); print('ok',np.percentile(out,[50,90,99,99.9]))
