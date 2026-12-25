"""第 14 段 鲸的眼睛，画面宽 0.155 m。1 BU = 1 cm。镜头从天顶正下看，月光穿过薄云从画面左侧 27° 高照来，一层薄薄的海水拂过下眼睑。
结构参照座头鲸的水下实拍：睑裂里几乎全是深褐近黑的虹膜，看不到眼白；眼睑厚而光滑，贴着眼球；眼周只有一道大弧褶。
用法 python s14_eye.py 输出.exr 宽 高 采样"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
from shortkit.blender import *; from shortkit.noise import *; import sky, cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
OUT,W,H,SPP=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); ev=lambda k,v:float(os.environ.get(k,v)); Q=ev('Q','1'); C=lambda *a:np.array(a,np.float32); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
FW=ev('FW','15.5'); s=reset(); setup(s,W,H,SPP,bounces=8,transp=12); s.cycles.adaptive_threshold=.008
T=Tex(1024,8,8); T4=Tex(1024,4,8); nx=int(2300*Q); wx,wy=FW*1.10,FW*.5625+1.4; ny=int(nx*wy/wx); x=np.linspace(-wx/2,wx/2,nx); y=np.linspace(-wy/2,wy/2,ny); X,Y=np.meshgrid(x,y); px=wx/nx; r=np.hypot(X,Y); rng=np.random.default_rng(4)
# ---------- 眼球表面：角膜的弧度到虹膜边缘平缓收住，外面接着更平的巩膜 ----------
RI=2.42; q=np.linspace(0,9,9001); slope=np.where(q<1.78,.415*q,.739-.52*sm((q-1.78)/.85)); slope=gaussian_filter(slope,90,mode='nearest'); prof=2.-np.concatenate([[0],np.cumsum((slope[1:]+slope[:-1])/2*(q[1]-q[0]))]); ze=lambda r_:np.interp(r_,q,prof)
# ---------- 睑裂：松弛的杏仁形，上睑盖住虹膜上缘，外眼角略低 ----------
XR=X+.035*T(X,Y,.20,1); YR=Y+.030*T(X,Y,.20,2)+.060*(X/2.8)+.045*(X/2.8)**2
u=np.clip(XR/2.86,-1,1); up=1.60*np.clip(1-np.abs(u)**2.35,0,1)**.80*(1-.06*u); lo=-1.46*np.clip(1-np.abs(u)**2.2,0,1)**.86*(1+.05*u)
inside=(YR<up)&(YR>lo); d=((distance_transform_edt(~inside)-distance_transform_edt(inside))*px).astype(np.float32); d=gaussian_filter(d,.045/px); dp=np.clip(d,0,9); upper=1/(1+np.exp(-YR/.35)); th=np.arctan2(YR*1.6,XR)
# ---------- 皮肤：大弧面，紧致光滑，只有上下各一道主褶 ----------
WL=ev('WL','1.10'); body=1.30+.20*Y+.012*X+.022*T(X,Y,.09,3)+.006*T(X,Y,.22,4); body-=ev('DROP','1.0')*.6*np.log1p(np.exp((-(Y+.05*X+.010*X*X)-2.75)/.6))
dome=body+.80*np.exp(-(X/3.7)**2-((Y-.15)/2.35)**2); w_=.58*(1+.10*T4(th/(2*np.pi)*4,X*0,1.,2)); lip=.46*np.tanh(dp/(w_*.62))**.60; lid=ze(r)+lip-.05*dp; k=np.exp(-(dp/1.05)**2); Z=lid*k+dome*(1-k)
wp=.10*T(X,Y,.13,5)+.035*T(X,Y,.34,6)*np.clip(dp,0,1); dw=d+wp*np.clip(dp,0,1.5); span=lambda a,b_,c_:np.exp(-np.abs((X-a)/b_)**c_)
def crease(c,w,depth,plump): # 一道软褶：细而浅的沟，外侧是饱满的隆起
    e_=dw-c; return -depth*np.exp(-(np.sqrt(e_*e_+(.6*w)**2)-.6*w)/(1.1*w))+plump*np.exp(-((e_-2.6*w)/(2.0*w))**2)+.6*plump*np.exp(-((e_+2.2*w)/(1.8*w))**2)
uw,lw=sm((YR+.75)/1.9),sm((-YR+.35)/1.5); Z+=uw*(crease(1.06+.10*(X/3)**2,.120,.200,.085)*span(-.1,3.9,4))+lw*(crease(.95,.110,.130,.050)*span(.1,2.9,4))
for sg,ln,yo in ((-1,1.7,.10),(1,2.1,-.34)): # 眼角向外延伸的一条细褶
    t=(X*sg-2.75)/ln; yc=yo-.05*sg*0-.16*np.clip(t,0,2)**1.5; Z-=.045*np.exp(-((Y-yc-.03*T(X,Y,.4,2))/.13)**2)*sm(t/.45)*sm((1-t)/.9)*(d>0)
Z=gaussian_filter(Z,.018/px); far=sm((d-.25)/.7); Z+=(.0050*T(X,Y,.42,2)+.0010*T(X,Y,1.1,6))*far
tl=th/(2*np.pi)*4; rl=lambda m_,v_,i_,w0_:sm((w0_-np.abs(T4(tl*m_+.4*wp,v_,1.,i_)))/w0_)                                  # 细皮纹：噪声过零处的细线，宽度可控
fine=np.maximum(rl(4,dw*8.+.45*T(X,Y,.3,3),3,.50),np.maximum(.55*rl(18,dw*1.5+.3*T(X,Y,.3,2),6,.34)*np.clip(.5+.6*T(X,Y,.4,1),0,1),.45*rl(8,dw*15.,1,.55)))
mark=np.zeros_like(Z)                                                                                                                       # 细长的划痕
for _ in range(26):
    cx,cy,a,l,w0=rng.uniform(-8,8),rng.uniform(-4.6,4.8),rng.normal(.45,.28),rng.uniform(.6,4.2),rng.uniform(.004,.009); U=(X-cx)*np.cos(a)+(Y-cy)*np.sin(a); V=-(X-cx)*np.sin(a)+(Y-cy)*np.cos(a)+.035*U*U*rng.normal(0,1.)+.03*np.sin(U*1.7+a)
    mark=np.maximum(mark,np.exp(-.5*(V/w0)**2)*np.clip((l/2-np.abs(U))/(.3*l),0,1)*rng.uniform(.12,.55)*np.clip(.6+.6*T(X,Y,1.6,int(l*9)),0,1))
hair=np.zeros_like(Z)                                                                                                                       # 更细的发丝状擦痕，常常成组平行
for g_ in range(16):
    gx_,gy_,ga_=rng.uniform(-8,8),rng.uniform(-4.6,4.8),rng.normal(.45,.7)
    for _ in range(rng.integers(3,9)):
        cx,cy,a,l,w0=gx_+rng.normal(0,.7),gy_+rng.normal(0,.35),ga_+rng.normal(0,.10),rng.uniform(.3,1.9),rng.uniform(.0035,.006); U=(X-cx)*np.cos(a)+(Y-cy)*np.sin(a); V=-(X-cx)*np.sin(a)+(Y-cy)*np.cos(a)+.05*U*U*rng.normal(0,1.); m_=(np.abs(V)<.04)&(np.abs(U)<l/2); hair[m_]=np.maximum(hair[m_],np.exp(-.5*(V[m_]/w0)**2)*np.clip((l/2-np.abs(U[m_]))/(.35*l),0,1)*rng.uniform(.15,.7))
spot=np.zeros_like(Z)                                                                                                                       # 稀疏的浅色斑点
for _ in range(230):
    cx,cy=(rng.uniform(-8.3,8.3),rng.uniform(-4.9,5.)) if rng.random()<.6 else (rng.normal(-4.6,1.3),rng.normal(2.5,.8)); r0=min(.011*(1+rng.pareto(2.2)),.070); i0,i1,j0,j1=[int(np.clip(v,0,m_)) for v,m_ in (((cy-3*r0+wy/2)/px,ny),((cy+3*r0+wy/2)/px,ny),((cx-3*r0+wx/2)/px,nx),((cx+3*r0+wx/2)/px,nx))]
    if i1-i0<2 or j1-j0<2: continue
    sl=(slice(i0,i1),slice(j0,j1)); spot[sl]=np.maximum(spot[sl],rng.uniform(.10,.62)*sm((1.25-np.hypot(X[sl]-cx,(Y[sl]-cy)*1.12)/r0*(1+.24*T(X[sl],Y[sl],.35/r0,int(r0*999))))/.7))
mark*=far; spot*=far; hair*=far; lines=fine*sm((d-.10)/.4)*(.40+.60*np.exp(-(dp/2.2)**2))*np.clip(.72+.34*T(X,Y,.25,5),.15,1.2); pore=np.clip(-T(X,Y,9.,4)-1.35,0,1)*far; Z=Z+ev('UND','.0105')*fbm(T,X*.8,Y*1.15,.42,3,.36,i0=6)*far*sm((d-.35)/1.2); Zs0=Z.copy(); Z=Z-.0012*lines-.0014*mark+.0012*spot
edge=np.clip(-d/.10,0,1); Z=Z-edge*.55                                                                                                    # 睑缘贴着眼球向内收
# ---------- 海水：一层柔和起伏的薄水，漫过下眼睑 ----------
rw=np.random.default_rng(12); wv=np.zeros_like(Z)
for _ in range(40): lam=2.2*4.5**rw.random(); a_=np.radians(215+rw.normal(0,60)); kk=2*np.pi/lam; wv+=.0036*lam**1.1*np.cos(kk*(X*np.cos(a_)+Y*np.sin(a_))+rw.uniform(0,6.28)+.3*T(X,Y,.12,1))

for _ in range(24): lam=.55*3.**rw.random(); a_=np.radians(215+rw.normal(0,70)); kk=2*np.pi/lam; wv+=.0016*lam**1.2*np.cos(kk*(X*np.cos(a_)+Y*np.sin(a_))+rw.uniform(0,6.28)+.5*T(X,Y,.25,3))*np.clip(.6+.6*T(X,Y,.18,5),0,1.4)
wv*=ev('WAVE','.62'); Zsk=gaussian_filter(np.where(d<.10,np.maximum(Zs0,ze(r)+.2),Zs0),.10/px); dep=WL+wv-Zsk; dpc=np.clip(dep,0,9); _g=np.gradient(gaussian_filter(dep,.05/px),px); sdw=dep/np.clip(np.hypot(*_g),.12,3.); men=.11*np.exp(-dpc/.10); Zw=WL+wv+men; under=sm((sdw+.012)/.040); wetb=np.exp(-np.clip(-dep,0,9)/.30)*(1-under)
def caustic(h,depth):
    gy,gx=np.gradient(gaussian_filter(h,.06/px),px); o=np.zeros_like(h); rs=np.random.default_rng(1)
    for _ in range(4): a=X-depth*.42*gx+rs.uniform(-px,px,X.shape); b=Y-depth*.42*gy+rs.uniform(-px,px,X.shape); o+=np.bincount((np.clip(((b+wy/2)/px).astype(int),0,ny-1)*nx+np.clip(((a+wx/2)/px).astype(int),0,nx-1)).ravel(),minlength=nx*ny).reshape(ny,nx).astype(np.float32)/4
    return gaussian_filter(o,.14/px)
ca=1+under*(np.clip(caustic(WL+wv,dpc*2.2),.4,2.2)-1)*.55+1.5*np.exp(-((sdw-.030)/.013)**2)*(d>.2)*np.clip(.55+.55*fbm(T,X,Y,.55,3,.6,i0=1),.08,1.6)-.40*np.exp(-((sdw-.002)/.014)**2)*(d>.2)     # 末两项：水线弯月面把光聚成一道细亮边
# ---------- 皮肤材质 ----------
broad=fbm(T,X,Y,.10,2,.35,i0=0); mid=fbm(T,X,Y,2.2,4,.65,i0=3); alb=np.clip(.36+.085*broad+.003*mid,0,1); rampc=lambda t,st:np.stack([np.interp(t,[p for p,_ in st],[c[i] for _,c in st]) for i in range(3)],-1)
col=rampc(alb,[(0,(.026,.037,.052)),(.45,(.050,.068,.092)),(.75,(.085,.107,.134)),(1,(.13,.155,.18))])*(1+.10*(1-upper)*np.exp(-(dp/1.6)**2))[...,None]
mg=(.80*np.exp(-(dp/.085)**1.6)+.40*np.exp(-(dp/.55)**2))[...,None]; col=col*(1-mg)+C(.017,.017,.020)*mg; col=col*(1-.42*mark[...,None])+C(.23,.26,.29)*.42*mark[...,None]; col=col*(1-.62*spot[...,None])+C(.27,.30,.32)*.62*spot[...,None]
col=col*(1-.25*lines-.14*pore)[...,None]*(1-.26*hair[...,None])+C(.20,.23,.26)*.26*hair[...,None]; dk=(under*(1-np.exp(-dpc/.62)))[...,None]; col=col*(1-dk+dk*C(.07,.36,.70))*ca[...,None]*(1-.25*wetb)[...,None]
keep=d>-.14; cant=1-np.minimum(1,1.7*np.exp(-((np.abs(X)-3.40)/.85)**2-((Y+.28)/.50)**2)); k=keep.ravel(); f=grid_faces(ny,nx); f=f[k[f].all(1)]
m,n,out=material('skin'); lk=m.node_tree.links; b=n('ShaderNodeBsdfPrincipled'); lk.new(n.attr('col','Vector'),b.inputs['Base Color']); n.set(b,'Roughness',n.attr('ro')); n.set(b,'Specular IOR Level',n.attr('sp')); n.set(b,'Coat Weight',n.attr('ct')); n.set(b,'Coat Roughness',n.attr('cr')); b.inputs['Coat IOR'].default_value=1.5
b.inputs['Subsurface Weight'].default_value=.22; b.inputs['Subsurface Radius'].default_value=(1.,.55,.38); b.inputs['Subsurface Scale'].default_value=.035; b.inputs['Emission Color'].default_value=(.030,.36,.62,1); n.set(b,'Emission Strength',n.attr('glow')); n.set(out,'Surface',b)
# 荧光：只在水贴着皮肤的地方零星几点
pw=(np.exp(-dpc/.30)*np.clip(.35+.6*fbm(T,X,Y,.45,3,.6,i0=5),0,2)**2*(dep>.03)*(d>.3)); gl=gaussian_filter((np.exp(-dpc/.22)*np.clip(.3+.6*fbm(T,X,Y,.30,3,.6,i0=5),0,1.5)*under).astype(np.float32),.16/px)*ev('GLOW','.010')
veil=.0030*(1-np.exp(-dpc/1.2))
mesh(s,np.stack([X,Y,Z],-1).reshape(-1,3),f,'skin',{'col':col.reshape(-1,3),'ro':np.clip(.46-.10*wetb+0*mid,.3,.8).ravel(),'cr':np.clip(ev('CR','.115')+.022*fbm(T,X,Y,.35,3,.5,i0=2)-.06*np.exp(-(dp/.3)**2),.08,.4).ravel(),'glow':(gl+veil*under).ravel(),'sp':(.35*sm((d-.05)/.3)*cant).ravel(),'ct':(cant*ev('COAT','1.0')*sm((d+.02)/.30)*(1-.5*under)).ravel()},m)
# ---------- 水面 ----------
st=2; Zq=Zw[::st,::st]; dq=dep[::st,::st]; fw=grid_faces(*Zq.shape); ok_=((dq>-.12)&(d[::st,::st]>.25)&(Y[::st,::st]<1.)).ravel(); fw=fw[ok_[fw].all(1)]; m,n,out=material('sea'); lp=n('ShaderNodeLightPath'); g_=n('ShaderNodeBsdfGlass',IOR=1.333,Color=(.97,.995,1.,1)); g_.inputs['Roughness'].default_value=0.; tr=n('ShaderNodeBsdfTransparent',Color=(.95,.985,1.,1)); mx=n('ShaderNodeMixShader'); n.set(mx,0,n.m('MAXIMUM',n.o(lp,'Is Shadow Ray'),n.o(lp,'Is Diffuse Ray'))); n.set(mx,1,g_); n.set(mx,2,tr)
g2=n('ShaderNodeBsdfGlossy'); g2.inputs['Roughness'].default_value=.10; g2.inputs['Color'].default_value=(.11,.12,.13,1); ad=n('ShaderNodeAddShader'); n.set(ad,0,mx); n.set(ad,1,g2); m2=n('ShaderNodeMixShader'); n.set(m2,0,n.attr('fd')); n.set(m2,1,n('ShaderNodeBsdfTransparent')); n.set(m2,2,ad); n.set(out,'Surface',m2); mesh(s,np.stack([X[::st,::st],Y[::st,::st],Zq],-1).reshape(-1,3),fw,'sea',{'fd':sm((sdw[::st,::st]+.012)/.026).ravel()},m)
NPL=int(ev('NPL','420')); qi=rng.choice(pw.size,NPL,p=(pw/pw.sum()).ravel()); zz_=Zw.ravel()[qi]-.02-rng.beta(1.2,2.,NPL)*dpc.ravel()[qi]*.9; m,n,out=material('plk'); em=n('ShaderNodeEmission'); m.node_tree.links.new(n.ramp(n.attr('c'),[(0,(.06,.42,.85)),(1,(.16,.72,.80))]),em.inputs[0]); n.set(em,'Strength',n.m('MULTIPLY',n.attr('b'),ev('PLK','.45'))); n.set(out,'Surface',em); m.cycles.emission_sampling='NONE'
points(s,np.stack([X.ravel()[qi],Y.ravel()[qi],zz_],-1),.0024*(1+np.minimum(rng.pareto(2.4,NPL),2.5)),'plankton',{'b':rng.uniform(.25,1,NPL)*(1+np.minimum(rng.pareto(2.2,NPL),4)),'c':rng.random(NPL)},m)
# ---------- 眼球：清澈的角膜，下面是深褐近黑的虹膜，边缘化进深色结膜 ----------
def in_lid(v,f): i=np.clip(((v[:,1]+wy/2)/px).astype(int),0,ny-1); j=np.clip(((v[:,0]+wx/2)/px).astype(int),0,nx-1); return f[(d[i,j]<.16)[f].all(1)]
def disc(r0,r1,nr,nt): t=np.linspace(0,2*np.pi,nt,endpoint=False); return np.meshgrid(t,np.linspace(0,1,nr)),r0,r1
nt=1536; t=np.linspace(0,2*np.pi,nt,endpoint=False); rr=np.linspace(1e-3,3.3,240); v=np.stack([np.outer(rr,np.cos(t)),np.outer(rr,np.sin(t)),np.repeat(ze(rr)[:,None],nt,1)],-1).reshape(-1,3); fc=grid_faces(len(rr),nt,True)
m,n,out=material('cornea'); lp=n('ShaderNodeLightPath'); g_=n('ShaderNodeBsdfGlass',IOR=1.34); g_.inputs['Roughness'].default_value=0.; tr=n('ShaderNodeBsdfTransparent',Color=(.96,.97,.97,1)); mx=n('ShaderNodeMixShader'); n.set(mx,0,n.m('MAXIMUM',n.o(lp,'Is Shadow Ray'),n.o(lp,'Is Diffuse Ray'))); n.set(mx,1,g_); n.set(mx,2,tr); m2=n('ShaderNodeMixShader'); n.set(m2,0,n.attr('a')); n.set(m2,1,tr); n.set(m2,2,mx); n.set(out,'Surface',m2); mesh(s,v,in_lid(v,fc),'cornea',{'a':(1-sm((np.hypot(v[:,0],v[:,1])-1.56)/.36))},m)
PA,PB=ev('PA','1.36'),ev('PB','1.02'); nr=420; UU,TT=np.meshgrid(np.linspace(0,1,nr),t,indexing='ij'); pr=1/np.sqrt((np.cos(t)/PA)**2+(np.sin(t)/PB)**2)*(1+.006*np.sin(3*t+1)+.004*np.sin(7*t)); RR=pr[None]+(3.25-pr[None])*UU; IX,IY=RR*np.cos(TT),RR*np.sin(TT); a1=TT/(2*np.pi); un=np.clip((RR-pr[None])/(RI-pr[None]),0,1.6)
lp4=lambda m_,v_,i_:ridged(T4,a1*4*m_+.05*T(IX,IY,.7,2),v_,1.,3,.5,2.,sharp=1.3,i0=i_); fib=lp4(16,un*.7,1)-.45; blot=fbm(T,IX,IY,.55,4,.5,i0=2); ic=rampc(np.clip(un+.05*blot-.05*fib,0,1.6),[(0,(.0006,.0005,.0005)),(.09,(.0010,.0007,.0006)),(.24,(.0190,.0096,.0050)),(.34,(.0240,.0118,.0058)),(.52,(.0140,.0074,.0044)),(.72,(.0062,.0038,.0028)),(.90,(.0030,.0022,.0020)),(1.05,(.0022,.0019,.0020)),(1.6,(.0022,.0021,.0024))])*(1+(.20*fib+.10*blot)*sm(un/.10)*sm((1.05-un)/.35))[...,None]
ic+=C(.0012,.0028,.0046)*(np.exp(-((RR-RI)/.17)**2)*(.75+.25*np.sin(TT-1.)))[...,None]                                                          # 角膜缘一圈极淡的蓝灰
zf=float(ze(2.15))-.07; Zi=np.where(RR<2.15,zf+.02*(1-RR/2.15),ze(RR)-.07); Zi=gaussian_filter(Zi,(9,0),mode='nearest')+.004*fib*sm(un/.1)*sm((1.-un)/.3)                                         # 瞳孔缘圆润地转进去
v=np.stack([IX,IY,Zi],-1).reshape(-1,3); m,n,out=material('iris'); b=n('ShaderNodeBsdfPrincipled',Roughness=.55); b.inputs['Specular IOR Level'].default_value=.2; n.set(b,'Coat Weight',n.attr('wet')); b.inputs['Coat Roughness'].default_value=.24; b.inputs['Coat IOR'].default_value=1.33; m.node_tree.links.new(n.attr('col','Vector'),b.inputs['Base Color']); b.inputs['Subsurface Weight'].default_value=.3; b.inputs['Subsurface Radius'].default_value=(1.,.5,.3); b.inputs['Subsurface Scale'].default_value=.06; n.set(out,'Surface',b); mesh(s,v,in_lid(v,grid_faces(nr,nt,True)),'iris',{'col':np.clip(ic*C(.98,.84,.74),.0008,1).reshape(-1,3),'wet':(.6*sm((RR-1.9)/.4)).ravel()},m)
# 反光膜：瞳孔很深处透出的一点蓝绿，像深水里的宝石
nn=600; gx=np.linspace(-1.5,1.5,nn); GX,GY=np.meshgrid(gx,gx); rg=np.hypot((GX+.10)/1.05,(GY+.04)/.80); cl=fbm(T,GX,GY,.8,3,.45,i0=6); e_=(.09*np.exp(-(rg/.34)**2)+.36*np.exp(-(rg/.70)**2)+.14*np.exp(-(rg/1.05)**2)+.012)*(1+.12*cl); mix=np.clip(rg/.95+.10*cl,0,1)[...,None]; ec=C(.12,.70,.66)*(1-mix)**2+C(.045,.46,.56)*2*mix*(1-mix)+C(.012,.12,.30)*mix**2; img=image('tap',(ec*e_[...,None]).astype(np.float32))
m,n,out=material('tap'); ti=n('ShaderNodeTexImage',{'image':img}); tc=n('ShaderNodeTexCoord'); mp=n('ShaderNodeVectorMath',{'operation':'MULTIPLY_ADD'}); m.node_tree.links.new(tc.outputs['Object'],mp.inputs[0]); mp.inputs[1].default_value=(1/3.,1/3.,0); mp.inputs[2].default_value=(.5,.5,0); m.node_tree.links.new(mp.outputs[0],ti.inputs[0]); em=n('ShaderNodeEmission',Color=ti.outputs[0]); em.inputs['Strength'].default_value=ev('TAP','.135'); n.set(out,'Surface',em); m.cycles.emission_sampling='NONE'; o=mesh(s,[(-1.4,-1.15,0),(1.4,-1.15,0),(1.4,1.15,0),(-1.4,1.15,0)],[(0,1,2,3)],'tapetum',None,m); o.location=(0,0,.62)
# ---------- 夜空：角膜和水面里的倒影 ----------
hw=2048; hh=hw//2; phi=(.5-(np.arange(hw)+.5)/hw)*2*np.pi; the=((np.arange(hh)+.5)/hh-.5)*np.pi; PH,TH_=np.meshgrid(phi,the); dx_,dy_,dz_=np.cos(TH_)*np.cos(PH),np.cos(TH_)*np.sin(PH),np.sin(TH_); ma=math.radians(14); al=math.radians(27); Lm=np.array([-math.cos(al)*math.cos(ma),math.cos(al)*math.sin(ma),math.sin(al)]); cg=dx_*Lm[0]+dy_*Lm[1]+dz_*Lm[2]; ga=np.degrees(np.arccos(np.clip(cg,-1,1)))
upz=np.clip(dz_,0,1); air=C(.20,.42,.95)*(.55+1.1*(1-upz)**3)[...,None]*(.75+.35*cg**2)[...,None]*(dz_>0)[...,None]+C(.08,.30,.42)*.8*(dz_<=0)[...,None]; cloud=np.exp(.7*fbm(T,dx_*2+3,dy_*2+dz_*3,1.2,5,i0=2)); halo=(np.exp(-(ga/2.2)**2)*150+np.exp(-ga/5.)*3+np.exp(-ga/20.)*.25)*(.55+.45*np.minimum(cloud,2.5)); mc=C(1.,.94,.84)
S=np.roll(sky.make(hw,stars=False)[::-1],int(hw*ev('SKYROT','.62')),1)*(dz_>0)[...,None]; hz=sm((dz_-.03)/.27)[...,None]; ca_=np.degrees(np.arctan2(dy_,-dx_)); al_=np.degrees(np.arcsin(np.clip(dz_,-1,1))); lit=np.exp(-((ca_-16)/52)**2)*np.exp(-((al_-56)/21)**2)*np.clip(.55+.55*fbm(T,dx_*1.6+5,dy_*1.6+dz_*1.2,1.3,5,.55,i0=4),0,2)**1.4   # 被月亮照亮的薄云，给湿润的皮肤和角膜一片柔光
refl=(hz*(lit[...,None]*C(.86,.93,1.)*ev('CLOUD','.18')+S*C(1.05,1.,1.1)*ev('MW','6')+air*ev('AIRG','.16')*(.7+.5*cloud)[...,None]+halo[...,None]*mc*ev('HALO','.45'))).astype(np.float32); diff=(air*ev('FILL','.30')+np.minimum(halo,14)[...,None]*mc*.55).astype(np.float32); diff=cv2.resize(diff,(1024,512),interpolation=cv2.INTER_AREA)
w=s.world.node_tree; n=N(w); wo=n('ShaderNodeOutputWorld'); tc=n('ShaderNodeTexCoord'); mxs=n('ShaderNodeMixShader'); lp=n('ShaderNodeLightPath'); w.links.new(n.o(lp,'Is Glossy Ray'),mxs.inputs[0])
for i_,(nm,im_) in enumerate((('diff',diff),('refl',refl))): et=n('ShaderNodeTexEnvironment',{'image':image(nm,im_)}); w.links.new(tc.outputs['Generated'],et.inputs[0]); bg=n('ShaderNodeBackground'); w.links.new(et.outputs[0],bg.inputs[0]); w.links.new(bg.outputs[0],mxs.inputs[1+i_])
w.links.new(mxs.outputs[0],wo.inputs[0])
# 角膜里的星星：按镜面反射逐颗算出落点（法线是视线与星光的角平分线），不靠随机采样，所以干净细小
rs=np.random.default_rng(8); NS=int(ev('NST','900')); sa=np.arcsin(rs.uniform(.45,1,NS)); sp=rs.uniform(-np.pi,np.pi,NS); sl_=np.tan((np.pi/2-sa)/2); rm=np.interp(sl_,slope[:1700],q[:1700]); mag=np.minimum(.30*(1+rs.pareto(1.5,NS)),7); tt=rs.random(NS); xs,ys=rm*np.cos(sp),rm*np.sin(sp)
m,n,out=material('stars'); em=n('ShaderNodeEmission'); m.node_tree.links.new(n.ramp(n.attr('c'),[(0,(1.,.80,.58)),(.5,(1.,.97,.92)),(1,(.66,.82,1.))]),em.inputs[0]); n.set(em,'Strength',n.m('MULTIPLY',n.attr('b'),ev('STAR','.9'))); n.set(out,'Surface',em); m.cycles.emission_sampling='NONE'; o=points(s,np.stack([xs,ys,ze(np.hypot(xs,ys))+.004],-1),.0026*mag**.28,'stars',{'b':mag**.72,'c':tt},m); o.visible_diffuse=o.visible_glossy=o.visible_transmission=o.visible_shadow=False
# ---------- 月光：薄云把它化开，所以边缘柔和 ----------
l=bpy.data.lights.new('moon','SUN'); l.energy=ev('MOON','8.5'); l.angle=math.radians(ev('MANG','14')); l.color=(1.,.93,.82); a=link(s,bpy.data.objects.new('moon',l)); a.rotation_euler=(0,math.radians(-(90-27)),math.radians(-14)); a.visible_glossy=False
l2=l.copy(); l2.energy=l.energy*ev('SPEC','.70'); l2.angle=math.radians(18); g=link(s,bpy.data.objects.new('moon_spec',l2)); g.rotation_euler=a.rotation_euler; g.visible_diffuse=False; g.visible_transmission=False; l3=l.copy(); l3.energy=l.energy*ev('SHEEN','.50'); l3.angle=math.radians(26); l3.color=(.80,.90,1.); g3=link(s,bpy.data.objects.new('cloud_spec',l3)); g3.rotation_euler=(0,math.radians(-(90-58)),math.radians(-24)); g3.visible_diffuse=False; g3.visible_transmission=False; rc=bpy.data.collections.new('wet'); [rc.objects.link(o_) for o_ in s.objects if o_.name in ('skin','sea')]; rs_=bpy.data.collections.new('skin_only'); [rs_.objects.link(o_) for o_ in s.objects if o_.name=='skin']; g.light_linking.receiver_collection=rs_; g3.light_linking.receiver_collection=rc
ortho(s,FW,(0,0,30)); s.view_settings.exposure=0; print('verts',nx*ny)
if 'BORDER' in os.environ: s.render.use_border=s.render.use_crop_to_border=True; s.render.border_min_x,s.render.border_max_x,s.render.border_min_y,s.render.border_max_y=map(float,os.environ['BORDER'].split(','))   # 只渲一块看细节
render(s,OUT)
