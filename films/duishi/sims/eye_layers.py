"""鲸眼的几层底图，供鲸眼、鲸皮、母与子三段逐帧合成（shots/2_whale/gaze.py）。用法 python sims/eye_layers.py 输出.npz [宽] [采样倍率]
眼睑的形状来自软组织模拟（lidsim.py），褶皱再揉开；斑驳与细密的平行皮纹取自一张活体灰鲸的近照（assets/，出处见那里的 README）。
皮肤三层（画面宽 36、13、5.5 厘米），睑裂里透明；眼球两层（6.4、3.2 厘米），不带倒影。月光的倒影、水面的光斑、海水都不在里面，由 gaze.py 逐帧算。"""
import os, sys, time, math; from pathlib import Path; D=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=[*shots(D),str(D/'sims')]
import numpy as np, cv2; from scipy.ndimage import gaussian_filter, map_coordinates; from shortkit.blender import *; from shortkit.noise import *; import eyeskin, gaze, lidsim as ls; from lidsim import bare, ell, sc
C=lambda *a:np.array(a,np.float32); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); T,T4=eyeskin.tex(); ze=lambda r:np.interp(r,np.linspace(0,12,4801),ls.ZQ)
# ---------- 皮肤上的微观起伏（材料坐标，厘米）----------
def cells(n=1536,L=4.,cell=.07,asp=1.7,seed=1):
    from scipy.spatial import cKDTree; g=np.random.default_rng(seed); nx=int(L/(cell*asp)); ny=int(L/cell); a,b=np.meshgrid(np.arange(nx),np.arange(ny)); p=np.stack([((a+.5*(b%2)+g.uniform(-.42,.42,a.shape))/nx)%1*L,((b+g.uniform(-.42,.42,a.shape))/ny)%1*L],-1).reshape(-1,2); q=np.concatenate([p+[i*L,j*L] for i in (-1,0,1) for j in (-1,0,1)]); s=np.array([1/asp,1.]); x=(np.arange(n)+.5)/n*L; X,Y=np.meshgrid(x,x); X2=X+.35*cell*np.sin(2*np.pi*(Y*3/L*4+X/L)); Y2=Y+.3*cell*np.sin(2*np.pi*(X*9/L)); d,_=cKDTree(q*s).query(np.stack([X2,Y2],-1)*s,k=2,workers=-1); e=(d[...,1]-d[...,0])/cell; return (1-np.exp(-(e/.22)**1.3)).astype(np.float32)
CELL=[cells(1536,4.,*k) for k in ((.060,1.9,1),(.150,1.6,2),(.028,1.5,3))]
_P=[cv2.imread(str(D/'assets'/f),0).astype(np.float32)[::-1]/255 for f in ('gray_whale_mottle.png','gray_whale_ridge.png')]; PM=dict(mott=_P[0]*2.2-1.1,ridge=_P[1]*10-5); PM['rs']=cv2.GaussianBlur(PM['ridge'],(0,0),1.7); PM['rh']=PM['ridge']-PM['rs']; PX0,PY0,PPX=-9.2,-6.4,1/120
def tile(im,u,v,L): n=im.shape[0]; return cv2.remap(np.pad(im,((0,2),(0,2)),mode='wrap'),((u/L%1)*n).astype(np.float32),((v/L%1)*n).astype(np.float32),cv2.INTER_LINEAR)
def photo(n,u,v): # 照片只盖住眼睛四周；往外渐渐换成同样浓淡的随机斑驳，不许镜像
    q=cv2.remap(PM[n],((u-PX0)/PPX).astype(np.float32),((v-PY0)/PPX).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101); w=sm((8.9-np.abs(u))/1.6)*sm((6.1-np.abs(v))/1.2); m,d=PM[n].mean(),PM[n].std(); o=(m+d*.8*(T(u,v,.09,2)*.7+T(u,v,.26,5)*.5+T(u,v,.8,3)*.3) if n=='mott' else m); return (q*w+o*(1-w)).astype(np.float32)
def micro(u,v,cv_,cu,px,dm):
    """皮肤细处的起伏（厘米）。照片里认得出的皮纹直接用；比照片更细的，按同样的走向补出来。cv_、cu: 皮肤在两个方向上被压缩到几成；dm: 离睑缘多远"""
    vis=lambda s:float(sm((s/px-1.4)/2.)); s_,t_=ell(u,v); far=sm((s_-sc(t_)-.5)/1.2); fl=v*.93+u*.22+.55*T(u,v,.16,2)+.12*T(u,v,.5,4); co=s_*(1-far)+fl*far
    amp=np.clip(.62+.42*T(u,v,.33,2),.08,1.3); w1=.060*T(u,v,.50,3)+.020*T(u,v,1.5,1)+.008*T(u,v,4.5,5); R=lambda q,p_:1-np.abs(np.sin(np.pi*q))**p_; brk=np.clip(.55+.75*T(u*.7,v*1.5,1.3,6),0,1.2)
    r1=R((co+w1)/.066,.55)*amp*brk; r2=R((co*1.02+w1*1.15+.3)/.031,.7)*np.clip(.5+.6*T(u,v,.7,7),0,1.2); a=tile(CELL[0],u*1.2+w1*2,v*1.2+w1,4.); c=tile(CELL[2],u*1.5+w1,v*1.5,4.); ps,pr=photo('rs',u,v),photo('rh',u,v)*(1-.72*far)
    wp=float(sm((px-.004)/.007)); e1=tile(CELL[0],co*1.35+w1*1.2,t_*np.maximum(s_,.6)*.55*(1-far)+(u*.9-v*.25)*far+w1,4.).astype(np.float32); near=np.exp(-(dm/1.6)**2)
    a=tile(CELL[0],u*.95+w1*1.5,v*1.15+w1,4.); h=.0015*(a-.8)*vis(.06)*np.clip(.75+.45*T(u,v,.5,6),.1,1.3)-.0021*r1*vis(.066)-.0010*r2*vis(.031)+.0016*(e1-.8)*vis(.05)*np.clip(.5+.6*T(u,v,.45,1),.1,1.2)+.0006*(c-.8)*vis(.02)*(1-.6*far)+.0014*ps*(1-.5*near)+.0020*wp*pr
    sq=np.clip(1-cv_,0,.7); lin=lambda f,g,i:(.5+.5*np.sin(2*np.pi*(v*f+1.1*T(u*.5,v,g,i)+.35*T(u,v,g*3,i+1))))**2.2; w=sq*(.022*lin(4.2,.5,2)*np.clip(.45+.8*T(u*.4,v*1.4,.6,1),0,1.3)+.010*lin(9.5,.9,5)*np.clip(.4+.8*T(u*.4,v*1.4,1.1,7),0,1.3)*vis(.1)); sq2=np.clip(1-cu,0,.6); w2=sq2*.018*(.5+.5*np.sin(2*np.pi*(u*7+.8*T(u,v*.5,.6,3))))**2.5
    f=sm(dm/.10); return ((h-w-w2)*f*.6).astype(np.float32),np.clip(.35*r1*vis(.066)+w*40+w2*40-.06*ps+(1-e1)*.25,0,1.5).astype(np.float32)
_D={}
def detail(cm):
    """头侧皮肤原有的细节（刮痕、斑点、皮嵴、肤色），按材料坐标贴上来，与远处的皮肤同源。近景用密的一份"""
    k=(8.,5.76,2600) if cm<7 else (20.,14.4,2600) if cm<20 else (46.,33.,3200)
    if k not in _D: O=bare(lambda:eyeskin.patch(*k,False,eye=False)); _D[k]=dict(z=(O.Z-gaussian_filter(O.Z,.10/O.px)).astype(np.float32),col=O.base1.astype(np.float32),x0=O.x[0],y0=O.y[0],px=O.px)
    D=_D[k]; return lambda n,x,y:cv2.remap(D[n],((x-D['x0'])/D['px']).astype(np.float32),((y-D['y0'])/D['px']).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
def canthus(P,s): # 眼角：两片皮肤在这里收成一点，抹掉网格挤出来的小疙瘩，让它陷进一个浅窝
    m=s.m0; h=s.h; w=np.exp(-((np.abs(s.U)-s.A_-.02)/.30)**2-(s.V/.30)**2); Q=np.concatenate([np.stack([gaussian_filter(G[...,i],.085/h,mode='nearest') for i in range(3)],-1) for G in (P[:m+1],P[m+1:])]); a=sm(w*1.6)[...,None]; P=P*(1-a)+Q*a; P[...,2]-=.085*w; return P
def halves(P,s):
    """上下两片各自向睑裂外延伸：眼角以外接着另一片的皮肤，曲面在那里保持光滑"""
    m=s.m0; a=np.abs(s.u)>s.A_+s.h*.5; k=6; lo,up=P[:m+1].copy(),P[m+1:].copy(); mid=(lo[-1]+up[0])/2; lo[-1,a]=mid[a]; up[0,a]=mid[a]
    el=np.stack([np.where(a[:,None],up[q],2*lo[-1]-lo[-1-q]) for q in range(1,k+1)]); eu=np.stack([np.where(a[:,None],lo[-1-q],2*up[0]-up[q]) for q in range(k,0,-1)]); return np.concatenate([lo,el]),np.concatenate([eu,up]),k
def sample(G,u0,h,v0,us,vs): j,i=np.meshgrid((vs-v0)/h,(us-u0)/h,indexing='ij'); return np.stack([map_coordinates(G[...,q],[j,i],order=3,mode='nearest') for q in range(G.shape[2])],-1)
def cross(a,b): return np.stack([a[...,1]*b[...,2]-a[...,2]*b[...,1],a[...,2]*b[...,0]-a[...,0]*b[...,2],a[...,0]*b[...,1]-a[...,1]*b[...,0]],-1)
def norm(a): return a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-12)
def soften(P,s):
    """把模拟出来的褶皱揉开：离睑缘越远越平顺，只留睑缘上下各一道浅浅的软褶；睑裂也撑圆一些"""
    m=s.m0; h=s.h; d=np.where(np.abs(s.U)<s.A_,np.abs(s.V),np.hypot(np.abs(s.U)-s.A_,s.V)); S1,S2=.16,.85; f=lambda G,q:np.stack([gaussian_filter(G[...,i],q/h,mode='nearest') for i in range(3)],-1)
    # 眼角以外两片是连着的，先接成一整片再揉
    Q=P.copy(); mid=(P[m]+P[m+1])/2; a_=np.abs(s.u)>s.A_; Q[m,a_]=Q[m+1,a_]=mid[a_]; o=[]
    for G in (Q[:m+1],Q[m+1:]): o.append((f(G,S1),f(G,S2)))
    A,B=np.concatenate([o[0][0],o[1][0]]),np.concatenate([o[0][1],o[1][1]]); Fq=f(np.concatenate([Q[:m],mid[None],Q[m+2:]]),S2); W1=np.concatenate([Fq[:m+1],Fq[m:]]); out=sm((np.abs(s.U)-s.A_)/.9)[...,None]; B=B*(1-out)+W1*out; w=sm((d-.15)/1.1)[...,None]; w1=sm((d-.02)/.25)[...,None]; R=(P*(1-w1)+A*w1)*(1-w)+B*w
    x,y=R[...,0].copy(),R[...,1].copy(); r=np.hypot(x,y); g=np.exp(-(r/4.2)**4); X=x*(1-.05*g); Y=y*(1+.10*g); R[...,2]+=(ze(np.hypot(X,Y))-ze(r))*np.exp(-(r/3.0)**6); R[...,0],R[...,1]=X,Y; return R
def skin(P,s,cm,px,asp):
    """两片皮肤（带睑缘的圆边），加上微观起伏。返回顶点、面、属性"""
    lo,up,k=halves(P,s); h=s.h; dt=detail(cm); hx,hy=cm/2+.5,cm*asp/2+.5; V=[];F=[];A={k_:[] for k_ in ('col','ro','ct','cr','nw')}; n0=0; rims=[]
    for G,sg,v0 in ((lo,-1,s.v[0]),(up,1,-k*h)):
        # 只取画面看得见的材料范围
        vis=(np.abs(G[...,0])<hx)&(np.abs(G[...,1])<hy); jj,ii=np.nonzero(vis); u0,u1=s.u[max(ii.min()-2,0)],s.u[min(ii.max()+2,s.M-1)]; vj=v0+np.arange(G.shape[0])*h; a,b=vj[max(jj.min()-2,0)],vj[min(jj.max()+2,len(vj)-1)]
        a,b=(max(a,s.v[0]),0.) if sg<0 else (0.,min(b,s.v[-1])); us=np.arange(u0,u1,px); vs=np.linspace(a,b,int((b-a)/px)+2); p=sample(G,s.u[0],h,v0,us,vs); du=np.gradient(p,us,axis=1); dv=np.gradient(p,vs,axis=0); N=norm(cross(du,dv)); cu=np.linalg.norm(du,axis=-1); cv_=np.linalg.norm(dv,axis=-1); U,W=np.meshgrid(us,vs); dm=np.where(np.abs(U)<s.A_,np.abs(W),np.hypot(np.abs(U)-s.A_,W)); B=lambda q,w:np.stack([gaussian_filter(q[...,i],w/px,mode='nearest') for i in range(q.shape[-1])],-1) if q.ndim==3 else gaussian_filter(q,w/px,mode='nearest')
        cl=s.closed(U,W); mx_,my_=cl[...,0],cl[...,1]; z,line=micro(U.astype(np.float32),W.astype(np.float32),B(cv_,.06),B(cu,.06),px,dm); z=z+dt('z',mx_,my_)*sm(dm/.3)*.25; q=p+N*z[...,None]
        # 睑缘：皮肤厚三毫米，圆圆地转进去，一直到贴住眼球
        e=np.abs(us)<s.A_; row=-1 if sg<0 else 0; t=-sg*norm(dv[row]); nn=N[row]; rho=.10; ph=np.linspace(0,1,int(rho*2.2/px)+4)[1:]; rim=[]; f=sm((s.A_-np.abs(us)+.03)/.95)[:,None]
        for x in ph:
            if x<.62: a_=x/.62*np.pi/2; r_=q[row]+t*rho*np.sin(a_)*f-nn*rho*(1-np.cos(a_))*f
            else: r_=q[row]+t*rho*(1+.10*(x-.62)/.38)*f-nn*(rho+(x-.62)/.38*.16)*f
            rim.append(r_)
        rim=np.stack(rim); r0=np.zeros(len(us)); full=np.concatenate([q,rim]) if sg<0 else np.concatenate([rim[::-1],q]); h_,w_=full.shape[:2]; nr=len(ph)
        # 颜色
        n1=T(U,W,.12,1); n2=T(U*.8,W*1.2,.5,3); n3=T(U,W,1.9,6); alb=np.clip(.38+.10*n1+.05*n2+.02*n3,0,1); mo=photo('mott',U,W); alb=np.clip(.36+.40*mo+.03*n1,0,1); col=eyeskin.ramp(alb,eyeskin.RAMP)*.85+dt('col',mx_,my_)*.15; g_=col.mean(-1,keepdims=True); col=(g_+(col-g_)*.72)*(1+.07*n2+.04*n3)[...,None]*C(1.04,1.,.97); fl=np.clip(T(U*1.1,W*.9,.9,5)*.6+T(U,W,2.6,2)*.5-1.15,0,1)*sm((dm-1.5)/2); col=col*(1+.55*fl)[...,None]; near=np.exp(-(dm/.55)**1.3); col=col*(1-.30*near-.30*np.clip(line,0,1)*(.6+.4*near))[...,None]+C(.010,.0095,.0105)*near[...,None]*.6; band=np.exp(-((dm-.10)/.10)**2)*sm((s.A_-np.abs(U)+.1)/.5); col=col*(1-.45*np.exp(-(dm/.16)**2)*sm((s.A_-np.abs(U)+.3)/.5))[...,None]
        wet=sm(.55+.55*T(U*1.3,W*.7,.35,7)+.35*T(U,W,1.1,2)+.5*near); ro=np.clip(.58-.10*near+.05*n2,.35,.75); cr=np.clip(.42-.08*wet,.3,.5); ct=np.clip(.10+.30*wet,0,1)*.5
        film=B(p,.02)+N*B(z,.014)[...,None]; nw=norm(cross(np.gradient(film,axis=1),np.gradient(film,axis=0)))
        pad=lambda x,c=None:np.concatenate([x,np.repeat(x[-1:] if c is None else np.broadcast_to(np.float32(c),x[-1:].shape),nr,0)]) if sg<0 else np.concatenate([np.repeat(x[:1] if c is None else np.broadcast_to(np.float32(c),x[:1].shape),nr,0),x])
        cj=np.linspace(0,1,nr)[:,None,None]; cm_=(col[row][None]*(1-sm((cj-.25)/.6))+C(.0060,.0054,.0060)*sm((cj-.25)/.6)); col=np.concatenate([col,cm_]) if sg<0 else np.concatenate([cm_[::-1],col])
        cd=np.ones(full.shape[:2]); ic_=[int(np.argmin(np.abs(us-c_))) for c_ in (-s.A_,s.A_)]
        for c_ in ic_: q0=q[row,c_]; cd*=1-.97*np.exp(-(((full[...,0]-q0[0]-np.sign(-q0[0])*.05)/.30)**2+((full[...,1]-q0[1])/.20)**2)**1.5)
        col=col*cd[...,None]
        fn=norm(cross(np.gradient(full,axis=1),np.gradient(full,axis=0))); nwf=np.concatenate([nw,fn[-nr:]]) if sg<0 else np.concatenate([fn[:nr],nw])
        A['col'].append(col.reshape(-1,3)); A['ro'].append(pad(ro).ravel()); A['cr'].append(pad(cr,.40).ravel()); cc=np.clip(np.abs(us)/s.A_,0,1); q_=pad(ct,.12); w0=1-.8*sm((cc-.80)/.14); q_[(-nr if sg<0 else 0):(None if sg<0 else nr)]*=w0; A['ct'].append((q_*cd**2).ravel()); A['nw'].append(nwf.reshape(-1,3)); g=grid_faces(h_,w_); V.append(full.reshape(-1,3)); F.append(g+n0); n0+=h_*w_; rims.append((us,full[-1] if sg<0 else full[0],q[row]+t*rho*f-nn*rho*f,e))
    return np.concatenate(V),np.concatenate(F),{k_:np.concatenate(v) for k_,v in A.items()},rims
# ---------- 眼球 ----------
MA,AL=math.radians(14),math.radians(27); LM=np.array([-math.cos(AL)*math.cos(MA),math.cos(AL)*math.sin(MA),math.sin(AL)])      # 月亮的方向
def eyeball(s,px,dx=0.,dy=0.,sheet=None,P=None):
    RI=2.42; nt=3000; t=np.linspace(0,2*np.pi,nt,endpoint=False); rr=np.linspace(1e-3,3.6,900); v=np.stack([np.outer(rr,np.cos(t)),np.outer(rr,np.sin(t)),np.repeat(ze(rr)[:,None],nt,1)],-1).reshape(-1,3)
    m,n,out=material('cornea'); lp=n('ShaderNodeLightPath'); g_=n('ShaderNodeBsdfGlass',IOR=1.376); g_.inputs['Roughness'].default_value=0.; tr=n('ShaderNodeBsdfTransparent',Color=(.97,.975,.97,1)); mx=n('ShaderNodeMixShader'); n.set(mx,0,n.m('MAXIMUM',n.attr('e'),n.m('MAXIMUM',n.o(lp,'Is Shadow Ray'),n.o(lp,'Is Diffuse Ray')))); n.set(mx,1,g_); n.set(mx,2,tr); n.set(out,'Surface',mx); mesh(s,v,grid_faces(len(rr),nt,True),'cornea',{'e':np.repeat(sm((rr-2.0)/.22),nt)},m)   # 角膜以外的巩膜不再当镜子
    # 虹膜：放射状的纤维一束束盘绕，暗棕；光被角膜折射后聚在背着月亮的一侧
    PA,PB=gaze.PUP[0],gaze.PUP[1]; nr=900; U_,TT=np.meshgrid(np.linspace(0,1,nr),t,indexing='ij'); pr=1/np.sqrt((np.cos(t)/PA)**2+(np.sin(t)/PB)**2)*(1+.008*np.sin(3*t+1)+.005*np.sin(7*t)+.003*np.sin(19*t+2)); RR=pr[None]+(3.45-pr[None])*U_; IX,IY=RR*np.cos(TT),RR*np.sin(TT); un=np.clip((RR-pr[None])/(RI-pr[None]),0,1.8)
    a1=TT/(2*np.pi)*4; w1=.030*T(IX,IY,1.1,2)+.055*T(IX,IY,.45,3)*un+.010*T(IX,IY,3.2,5); f1=ridged(T4,a1*26+w1*8,un*1.1,1.,3,.55,2.,sharp=1.5,i0=1)-.45; f2=ridged(T4,a1*62+w1*18,un*2.4,1.,2,.55,2.,sharp=1.3,i0=3)-.45; cry=np.clip(T(a1*7+.4*w1*8,un*2.6,1.,5)*.8+T(a1*15,un*4.,1.,2)*.5,-1.5,1.5); f3=ridged(T4,a1*150+w1*40,un*3.2,1.,2,.5,2.,sharp=1.2,i0=6)-.45; fib=.55*f1+.10*np.exp(-((un-.30-.03*cry)/.05)**2)
    rampc=lambda t_,st:np.stack([np.interp(t_,[p for p,_ in st],[c[i] for _,c in st]) for i in range(3)],-1)
    ic=rampc(np.clip(un+.022*cry-.05*fib,0,1.7),[(0,(.0008,.0016,.0030)),(.12,(.0020,.0024,.0034)),(.26,(.0120,.0064,.0036)),(.44,(.0225,.0112,.0052)),(.60,(.0165,.0090,.0052)),(.76,(.0075,.0062,.0062)),(.90,(.0030,.0046,.0074)),(1.05,(.0016,.0036,.0068)),(1.7,(.0014,.0034,.0070))])*np.clip(1+.85*fib+.08*cry,.25,2.2)[...,None]
    zf=float(ze(2.15))-.16; Z=np.where(RR<2.2,zf+.05*(1-RR/2.2),ze(RR)-.16); Z=gaussian_filter(Z,(12,0),mode='nearest')+(.020*fib+.012*cry)*sm(un/.12)*sm((1.05-un)/.35)-.05*np.exp(-(un/.03)**2)
    k=1500; g=np.linspace(-3.1,3.1,k); GX,GY=np.meshgrid(g,g); r=np.hypot(GX,GY); e=.004; s_=(ze(r+e)-ze(np.maximum(r-e,0)))/(2*e)/np.maximum(r,1e-6); N_=norm(np.stack([-s_*GX,-s_*GY,np.ones_like(r)],-1)); c1=np.clip(N_@LM,0,1); et=1/1.336; k2=1-et*et*(1-c1*c1); D=-et*LM+(et*c1-np.sqrt(k2))[...,None]*N_; h=ze(r)-zf; q=h/np.maximum(-D[...,2],.05); hx,hy=GX+D[...,0]*q,GY+D[...,1]*q; F0=.02+.98*(1-c1)**5; w=(c1/N_[...,2]*(1-F0)*(r<3.)); b=512; H=np.histogram2d(hy.ravel(),hx.ravel(),bins=b,range=[[-3.1,3.1]]*2,weights=w.ravel())[0]*(b/k)**2; H=gaussian_filter(H,5)
    ca=map_coordinates(H,[(IY+3.1)/6.2*b-.5,(IX+3.1)/6.2*b-.5],order=1,mode='nearest'); dl=(IX*LM[0]+IY*LM[1])/math.hypot(LM[0],LM[1]); bake=np.clip(.85+.35*ca,0,2.)*.7+1.5*np.exp(-((dl+1.25)/1.15)**2)*np.exp(-((np.hypot(IX,IY)-1.75)/.62)**2)
    m0=sheet.m0; e_=np.abs(sheet.u)<sheet.A_; yu=np.interp(IX,P[m0+1,e_,0],P[m0+1,e_,1]); yl=np.interp(IX,P[m0,e_,0],P[m0,e_,1]); bake=bake*(.30+.70*sm((yu-IY+.10)/1.1))*(.45+.55*sm((IY-yl+.05)/.5))      # 上睑投在虹膜上的影子，边缘很软
    m,n,out=material('iris'); b_=n('ShaderNodeBsdfPrincipled',Roughness=.6); b_.inputs['Specular IOR Level'].default_value=.12; m.node_tree.links.new(n.attr('col','Vector'),b_.inputs['Base Color']); b_.inputs['Subsurface Weight'].default_value=.25; b_.inputs['Subsurface Radius'].default_value=(1.,.5,.3); b_.inputs['Subsurface Scale'].default_value=.05; m.node_tree.links.new(n.attr('em','Vector'),b_.inputs['Emission Color']); b_.inputs['Emission Strength'].default_value=2.8; m.cycles.emission_sampling='NONE'; n.set(out,'Surface',b_)
    o=mesh(s,np.stack([IX,IY,Z],-1).reshape(-1,3),grid_faces(nr,nt,True),'iris',{'col':np.clip(ic,.0005,1).reshape(-1,3),'em':(ic*bake[...,None]).reshape(-1,3)},m); o.location=(dx,dy,0)
    # 瞳孔深处的反光膜：离得远，边缘被瞳孔缘柔柔地挡住
    nn=700; g=np.linspace(-1.5,1.5,nn); GX,GY=np.meshgrid(g,g); rg=np.hypot((GX+.06)/1.12,(GY+.03)/.84); cl=fbm(T,GX,GY,.8,4,.5,i0=6); e_=(.16*np.exp(-(rg/.30)**2)+.34*np.exp(-(rg/.62)**2)+.10*np.exp(-(rg/.95)**2))*(1+.10*cl); mix=np.clip(rg/.95+.08*cl,0,1)[...,None]; ec=C(.10,.66,.62)*(1-mix)**2+C(.035,.40,.50)*2*mix*(1-mix)+C(.008,.10,.27)*mix**2; img=image('tap',(ec*e_[...,None]).astype(np.float32))
    m,n,out=material('tap'); ti=n('ShaderNodeTexImage',{'image':img}); tc=n('ShaderNodeTexCoord'); mp=n('ShaderNodeVectorMath',{'operation':'MULTIPLY_ADD'}); m.node_tree.links.new(tc.outputs['Object'],mp.inputs[0]); mp.inputs[1].default_value=(1/3.,1/3.,0); mp.inputs[2].default_value=(.5,.5,0); m.node_tree.links.new(mp.outputs[0],ti.inputs[0]); em=n('ShaderNodeEmission',Color=ti.outputs[0]); em.inputs['Strength'].default_value=.11; n.set(out,'Surface',em); m.cycles.emission_sampling='NONE'; o=mesh(s,[(-1.45,-1.2,0),(1.45,-1.2,0),(1.45,1.2,0),(-1.45,1.2,0)],[(0,1,2,3)],'tapetum',None,m); o.location=(dx*.8,dy*.8,.45)
    m,n,out=material('dark'); b_=n('ShaderNodeBsdfDiffuse'); b_.inputs[0].default_value=(.002,.002,.0025,1); n.set(out,'Surface',b_); mesh(s,[(-5,-5,-.6),(5,-5,-.6),(5,5,-.6),(-5,5,-.6)],[(0,1,2,3)],'back',None,m)
def sky_light(s,mirror):
    hw=2048; hh=hw//2; phi=(.5-(np.arange(hw)+.5)/hw)*2*np.pi; the=((np.arange(hh)+.5)/hh-.5)*np.pi; PH,TH=np.meshgrid(phi,the); x,y,z=np.cos(TH)*np.cos(PH),np.cos(TH)*np.sin(PH),np.sin(TH); cg=x*LM[0]+y*LM[1]+z*LM[2]; ga=np.degrees(np.arccos(np.clip(cg,-1,1))); up=np.clip(z,0,1); on=(z>0)[...,None]
    air=C(.17,.36,.80)*(.60+.9*(1-up)**3)[...,None]*(.75+.35*cg**2)[...,None]*on+C(.05,.22,.32)*.6*(~on)
    refl=((gaze.window(T,x/(1+np.maximum(z,-.2)),y/(1+np.maximum(z,-.2)),0.)[0] if mirror else np.zeros((hh,hw,3),np.float32))*(z>-.2)[...,None]).astype(np.float32); diff=(air*1.5*C(1.02,1.12,1.02)).astype(np.float32); diff=cv2.resize(diff,(1024,512),interpolation=cv2.INTER_AREA)
    w=s.world.node_tree; n=N(w); wo=n('ShaderNodeOutputWorld'); tc=n('ShaderNodeTexCoord'); mx=n('ShaderNodeMixShader'); lp=n('ShaderNodeLightPath'); w.links.new(n.o(lp,'Is Glossy Ray'),mx.inputs[0])
    for i,(nm,im) in enumerate((('diff',diff),('refl',refl))): et=n('ShaderNodeTexEnvironment',{'image':image(nm,im)}); w.links.new(tc.outputs['Generated'],et.inputs[0]); bg=n('ShaderNodeBackground'); w.links.new(et.outputs[0],bg.inputs[0]); w.links.new(bg.outputs[0],mx.inputs[1+i])
    w.links.new(mx.outputs[0],wo.inputs[0]); s.world.cycles.sampling_method='MANUAL'; s.world.cycles.sample_map_resolution=1024
    l=bpy.data.lights.new('moon','SUN'); l.energy=5.2; l.angle=math.radians(48.); l.color=(.80,.95,1.); a=link(s,bpy.data.objects.new('moon',l)); a.rotation_euler=(0,-(math.pi/2-AL),-MA)
def skin_mat():
    m,n,out=material('skin'); b=n('ShaderNodeBsdfPrincipled'); lk=m.node_tree.links; lk.new(n.attr('col','Vector'),b.inputs['Base Color']); n.set(b,'Roughness',n.attr('ro')); b.inputs['Specular IOR Level'].default_value=.28; b.inputs['Subsurface Weight'].default_value=.35; b.inputs['Subsurface Radius'].default_value=(1.,.62,.45); b.inputs['Subsurface Scale'].default_value=.045; n.set(b,'Coat Weight',n.attr('ct')); n.set(b,'Coat Roughness',n.attr('cr')); b.inputs['Coat IOR'].default_value=1.33; lk.new(n.attr('nw','Vector'),b.inputs['Coat Normal']); lp=n('ShaderNodeLightPath'); mx=n('ShaderNodeMixShader'); n.set(mx,0,n.m('MULTIPLY',n.o(lp,'Is Glossy Ray'),n.m('GREATER_THAN',n.o(lp,'Ray Length'),.35))); n.set(mx,1,b); n.set(mx,2,n('ShaderNodeBsdfTransparent')); n.set(out,'Surface',mx); return m   # 角膜里不映出眼睑的硬边，只在贴近处互相映照
def build(P,sheet,cm,W,H,spp,mirror):
    s=reset(); setup(s,W,H,spp,bounces=8,transp=12); s.cycles.adaptive_threshold=.01; px=max(cm/W*1.6,.0016); t=time.time(); v,f,A,rims=skin(P,sheet,cm,px,H/W); print(f'skin {len(v)} {time.time()-t:.1f}s px {px:.4f}',flush=True); mesh(s,v,f,'skin',A,skin_mat())
    eyeball(s,px,sheet=sheet,P=P); sky_light(s,mirror); rc=bpy.data.collections.new('moonlit'); [rc.objects.link(o_) for o_ in s.objects if o_.name=='skin']; s.objects['moon'].light_linking.receiver_collection=rc; bc=bpy.data.collections.new('casters'); [bc.objects.link(o_) for o_ in s.objects if o_.name=='skin']; s.objects['moon'].light_linking.blocker_collection=bc; ortho(s,cm,(0,0,30)); return s
def wide(P,s):
    """画面比模拟的那块皮大：外面接上头侧原来的曲面"""
    ls.far(54.,42.,1080); b=ls.Sheet(s.h,U=(-23.4,23.4),V=(-15.4,16.)); E=P-s.A0; n,m=E.shape[:2]; j=b.m0-s.m0; i=int(round((s.u[0]-b.u[0])/s.h)); Q=b.A.copy(); e=np.minimum(np.minimum(np.arange(n)[:,None],np.arange(n)[::-1,None]),np.minimum(np.arange(m)[None],np.arange(m)[None,::-1]))*s.h; Q[j:j+n,i:i+m]+=E*sm(e/.8)[...,None]; return Q,b
def seam(im,cm): # 抹掉眼角以外上下两片皮相接处的细线
    H,W=im.shape[:2]; c=cm/W
    for j in range(W):
        x=(j+.5-W/2)*c
        if abs(x)<2.72: continue
        i=H/2-.055*x*np.exp(-(x/5.)**4)/c-.5; n=max(int(.03/c),3); a,b=int(round(i))-n,int(round(i))+n; t=np.linspace(0,1,b-a+1)[:,None]; im[a:b+1,j]=im[a-2:a,j].mean(0)*(1-t)+im[b+1:b+3,j].mean(0)*t
    return im
def layer(kind,cm,W,H,spp,P,sheet,tmp):
    s=build(P,sheet,cm,W,H,spp,kind=='skin'); s.render.film_transparent=kind=='skin'; s.render.image_settings.color_mode='RGBA'
    for o in s.objects:
        if kind=='skin' and o.name in ('cornea','iris','tapetum','back'): o.is_holdout=True
        if kind=='eye' and o.name=='skin': o.hide_render=True
    render(s,tmp); im=bpy.data.images.load(tmp); w,h=im.size; a=np.empty(w*h*4,np.float32); im.pixels.foreach_get(a); a=a.reshape(h,w,4)[::-1]; os.remove(tmp); return (seam(a.copy(),cm) if kind=='skin' else a[...,:3]).astype(np.float16)
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve(); W=int(sys.argv[2]) if len(sys.argv)>2 else 2400; q=float(sys.argv[3]) if len(sys.argv)>3 else 1.; ls.far(); s=ls.opened(.05); P=canthus(ls.finish(s),s); soft=soften(P,s); o={}
    for k,kind,cm,w,asp,spp in (('eye_wide','eye',6.4,1.,.5625,32),('eye_core','eye',3.2,1.,.5625,32),('skin_mid','skin',13.,1.,.5625,36),('skin_core','skin',5.5,1.,.5625,40),('skin_wide','skin',36.,.8335,.8,32)):
        p,b=(soft,s) if cm<20 else wide(P,s); p=p if cm<20 else soften(p,b); w=int(W*w)//2*2; o[k]=layer(kind,cm,w,int(round(w*asp/2))*2,max(int(spp*q),4),p,b,str(out.with_suffix('.tmp.exr'))); o[k+'_cm']=cm; print('底图',k,o[k].shape,flush=True)
    np.savez(out,**o)
