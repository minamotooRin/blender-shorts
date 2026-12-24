"""第 14 段 鲸的眼睛，画面宽 0.16 m。1 BU = 1 cm。镜头从天顶正下看，月光穿过薄云从画面左侧 27° 高照来；鲸刚浮出水面，画面下方还浸在水里，水线扰动处浮游生物发蓝光。
用法 python s14_eye.py 输出.exr 宽 高 采样"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
from shortkit.blender import *; from shortkit.noise import *; import sky, cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter
OUT,W,H,SPP=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); Q=float(os.environ.get('Q','1'))
FW=float(os.environ.get('FW','15.5')); s=reset(); setup(s,W,H,SPP,bounces=8,transp=12); s.cycles.adaptive_threshold=.015
TILT=.23; WL=float(os.environ.get('WL','.10')); T=Tex(1024,8,8); nx=int(2300*Q); wx,wy=FW*1.10,FW*.5625+1.4; ny=int(nx*wy/wx); x=np.linspace(-wx/2,wx/2,nx); y=np.linspace(-wy/2,wy/2,ny); X,Y=np.meshgrid(x,y); px=wx/nx
# ---------- 眼裂轮廓：上睑弧度大，下睑平缓，内外眦不对称 ----------
def lids(x):
    u=np.clip((x+.12)/2.95,-1,1); up=1.72*np.clip(1-np.abs(u)**2.3,0,1)**.80*(1+.10*u); lo=-1.38*np.clip(1-np.abs(u)**2.1,0,1)**.86*(1-.12*u); return up,lo
ang=np.radians(-7); XR,YR=X*np.cos(ang)-Y*np.sin(ang),X*np.sin(ang)+Y*np.cos(ang)
XR=XR+.035*T(X,Y,.6,1); YR=YR+.030*T(X,Y,.6,2)
up,lo=lids(XR); inside=(YR<up)&(YR>lo); d=(distance_transform_edt(~inside)-distance_transform_edt(inside)).astype(np.float32)*px; d=gaussian_filter(d,.035/px)
upper=1/(1+np.exp(-(YR-.12*XR*0)/.25)); th=np.arctan2(YR*1.35,XR)
# ---------- 皮肤高度场 ----------
fold=lambda c,w,a:a*np.exp(-.5*((d-c)/w)**2)
warp=.15*T(X,Y,.16,3)+.030*T(X,Y,.42,4); dw=d+warp*np.clip(d,0,1.4)*np.clip(d,0,1.4)*.8
am=lambda i:np.clip(.62+.55*T(XR,YR*1.3,.28,i),.12,1.25)
bulge=1.15*np.exp(-(np.clip(d,0,9)/2.5)**1.6)
roll=.34*np.sqrt(np.clip(1-((d-.36)/.36)**2,0,1))   # 睑缘圆滚边
g=lambda c,w,a:-a*.80*np.exp(-(np.sqrt((dw-c)**2+(.55*w)**2)-.55*w)/(1.25*w))            # 锐利的褶沟
Z=bulge+roll+upper*(g(.95,.06,.30)*am(1)+g(1.50,.07,.24)*am(2)+g(2.15,.09,.20)*am(3)+g(2.95,.11,.15)*am(4)+g(3.9,.13,.10)*am(5))+(1-upper)*(g(.82,.055,.24)*am(6)+g(1.28,.06,.20)*am(7)+g(1.85,.08,.17)*am(1)+g(2.6,.10,.12)*am(2)+g(3.4,.12,.08)*am(3))
Z+=upper*(.16*np.exp(-((dw-1.27)/.24)**2)+.11*np.exp(-((dw-2.1)/.33)**2))+(1-upper)*(.12*np.exp(-((dw-1.08)/.2)**2)+.09*np.exp(-((dw-1.7)/.26)**2))
corner=np.exp(-((np.abs(XR+.12)-3.3)/1.5)**2)*np.exp(-(YR/1.2)**2) # 眼角放射纹
cr=ridged(T,XR*.55,YR+.10*np.sign(XR)*0+warp,1.6,4,.5,i0=2); Z-=.06*corner*np.clip(cr-.45,0,1)*2.*np.clip(d*3,0,1)
# 同心细纹 + 皮肤微纹理 + 划痕
con=ridged(T,th*.55+warp*.5,dw*2.3+.25*warp,1.3,3,.5,sharp=3.,i0=1); Z-=.026*np.clip(con-.34,0,1)*np.exp(-(d/4.2)**2)*np.clip((d-.40)*3,0,1)
con2=ridged(T,th*1.0+warp,dw*6.5,1.3,2,.5,sharp=3.,i0=4); Z-=.008*np.clip(con2-.3,0,1)*np.clip((d-.15)*3,0,1)
mic=ridged(T,X+warp*.3,Y+warp*.3,3.4,4,.6,i0=4); Z-=.0040*np.clip(mic-.35,0,1)*np.clip((d-.2)*3,0,1); Z+=.0011*fbm(T,X,Y,11.,2,.6,i0=6)
Z+=.035*fbm(T,X,Y,.45,3,.5,i0=5)*np.clip(d-.4,0,1)
rng=np.random.default_rng(4); scar=np.zeros_like(Z)
for _ in range(7):
    cx,cy,a,l,w_=rng.uniform(-8,8),rng.uniform(-4,4),rng.normal(.5,.5),rng.uniform(.5,3.2),rng.uniform(.008,.028); u=(X-cx)*np.cos(a)+(Y-cy)*np.sin(a); v=-(X-cx)*np.sin(a)+(Y-cy)*np.cos(a)+.10*u*u*rng.normal(0,.8)+.05*np.sin(u*2.3+a)
    scar=np.maximum(scar,np.exp(-.5*(v/w_)**2)*(np.abs(u)<l/2)*np.clip((l/2-np.abs(u))*3,0,1)*rng.uniform(.3,1))
scar*=np.clip((d-.7)*2,0,1); Z-=.012*scar
Z+=TILT*(Y-.10*X)*(1-np.exp(-(np.clip(d,0,9)/1.3)**2)); Zdry=Z.copy(); Z=np.where(d<0,Z-6*np.clip(-d,0,1)**.8-0*d,Z)          # 睑缘向内翻折
# 水膜：在凹处积水；水珠
pool=np.clip(gaussian_filter(Z,.09/px)-Z,0,None); wet=gaussian_filter(Z,.022/px)
alb=np.clip(.46+.13*fbm(T,X,Y,.22,3,.42,i0=0)+.045*fbm(T,X,Y,1.6,4,.6,i0=3),0,1)
keep=d>-.45
def grid_mesh():
    v=np.stack([X,Y,Z],-1).reshape(-1,3); f=grid_faces(ny,nx); k=keep.reshape(-1); f=f[k[f].all(1)]; return v,f
v,f=grid_mesh()
# 水面：平静的涌加细碎的波，贴着皮肤处微微爬升
wv=.045*fbm(T,X,Y,.22,3,.5,i0=1)+.010*fbm(T,X,Y,.9,3,.5,i0=4); Zs=gaussian_filter(Z,.10/px); dep=WL+wv-Zs; Zw=WL+wv+.075*np.exp(-np.clip(dep,0,9)/.16)
def caustic(h,depth): # 月光经水面折射后汇聚：逐束追踪再统计落点
    gy,gx=np.gradient(gaussian_filter(h,.05/px),px); k=3; o=np.zeros_like(h); rs=np.random.default_rng(1)
    for _ in range(k):
        a=X-depth*.30*gx*7+rs.uniform(-px,px,X.shape); b=Y-depth*.30*gy*7+rs.uniform(-px,px,X.shape); o+=np.bincount((np.clip(((b+wy/2)/px).astype(int),0,ny-1)*nx+np.clip(((a+wx/2)/px).astype(int),0,nx-1)).ravel(),minlength=nx*ny).reshape(ny,nx).astype(np.float32)/k
    return gaussian_filter(o,.018/px+.4)
cw=.060*T(X,Y,.62,2)+.022*T(X,Y,1.25,3)+.005*T(X,Y,2.6,5); ca=caustic(cw,np.clip(dep,.15,2.2)); under=1/(1+np.exp(-(dep-.02)/.02))
shore=np.exp(-(np.clip(dep,-.05,9)/.16)**1.0)*(dep>-.05); fl=np.clip(ridged(T,X+.4*wv,Y*1.6,.55,4,.55,i0=3)-.42,0,1)*2.2; glow=(shore*(.25+1.3*np.clip(fbm(T,X,Y,.8,4,i0=2)*.5+.35,0,1.5))+.30*fl*np.exp(-np.clip(dep,0,9)/1.1)*(dep>0))
m,n,out=material('skin'); al=n.attr('alb'); sc=n.attr('scar'); rim=n.attr('rim'); lk=m.node_tree.links
def mixc(a,c,f):
    q=n('ShaderNodeMix',{'data_type':'RGBA'}); lk.new(a,q.inputs[6]); q.inputs[7].default_value=(*c,1); lk.new(f,q.inputs[0]); return q.outputs[2]
col=n.ramp(al,[(0,(.020,.029,.040)),(.42,(.046,.062,.080)),(.72,(.095,.115,.135)),(1,(.19,.205,.215))]); col=mixc(col,(.50,.47,.45),n.m('MULTIPLY',sc,.22)); col=mixc(col,(.115,.078,.072),n.attr('warm')); col=mixc(col,(.21,.100,.088),rim)
wt=n('ShaderNodeMix',{'data_type':'RGBA','blend_type':'MULTIPLY'}); lk.new(col,wt.inputs[6]); wt.inputs[7].default_value=(.62,1.12,1.30,1); lk.new(n.attr('und'),wt.inputs[0]); col=wt.outputs[2]
cm=n('ShaderNodeVectorMath',{'operation':'SCALE'}); lk.new(col,cm.inputs[0]); n.set(cm,'Scale',n.attr('ca'))
b=n('ShaderNodeBsdfPrincipled'); lk.new(cm.outputs[0],b.inputs['Base Color']); n.set(b,'Roughness',n.m('ADD',.42,n.m('MULTIPLY',al,.2))); b.inputs['Specular IOR Level'].default_value=.4
b.inputs['Coat Weight'].default_value=1.; n.set(b,'Coat Roughness',n.m('ADD',.045,n.m('MULTIPLY',n.attr('cr'),.17))); b.inputs['Coat IOR'].default_value=1.33; b.inputs['Subsurface Weight'].default_value=float(os.environ.get('SSS','.45')); b.inputs['Subsurface Radius'].default_value=(1.,.42,.26); b.inputs['Subsurface Scale'].default_value=.09
b.inputs['Emission Color'].default_value=(.035,.50,.85,1); n.set(b,'Emission Strength',n.m('MULTIPLY',n.attr('glow'),float(os.environ.get('GLOW','.10'))))
bp=n('ShaderNodeBump'); bp.inputs['Strength'].default_value=.45; bp.inputs['Distance'].default_value=.05; lk.new(n.m('ADD',n.attr('wetdiff'),n.attr('ripple')),bp.inputs['Height']); lk.new(bp.outputs[0],b.inputs['Coat Normal']); n.set(out,'Surface',b)
rp=.30*fbm(T,X,Y,.9,2,.5,i0=2)+.03*fbm(T,X,Y,5.,2,.5,i0=1)
mesh(s,v,f,'skin',{'alb':alb.ravel(),'scar':scar.ravel(),'rim':(np.exp(-(np.clip(d,0,9)/.24)**2)*.75).ravel(),'warm':(np.clip(.16+.30*fbm(T,X,Y,.5,3,i0=5),0,.55)*np.exp(-np.clip(d,0,9)/2.4)).ravel(),'ca':(1+under*(np.clip(ca,.25,5)*.95-.55)).ravel(),'und':under.ravel(),'glow':(glow*under).ravel(),'wetdiff':((wet-Z)*12).ravel(),'ripple':rp.ravel()*.35,'cr':np.clip(.5+.45*fbm(T,X,Y,.7,4,i0=6),0,1).ravel()},m)
# 水体
st=3; Xw,Yw,Zq=X[::st,::st],Y[::st,::st],Zw[::st,::st]; dq=dep[::st,::st]; fw_=grid_faces(*Zq.shape); fw_=fw_[(dq.ravel()[fw_]>-.10).any(1)]; m,n,out=material('sea'); lp=n('ShaderNodeLightPath'); g_=n('ShaderNodeBsdfGlass',IOR=1.333,Color=(.90,.985,1.,1)); g_.inputs['Roughness'].default_value=0.; tr=n('ShaderNodeBsdfTransparent',Color=(.93,.98,1.,1)); mx=n('ShaderNodeMixShader'); sh=n.m('MAXIMUM',n.o(lp,'Is Shadow Ray'),n.o(lp,'Is Diffuse Ray')); n.set(mx,0,sh); n.set(mx,1,g_); n.set(mx,2,tr); n.set(out,'Surface',mx); mesh(s,np.stack([Xw,Yw,Zq],-1).reshape(-1,3),fw_,'sea',None,m)
# 发光的浮游生物：聚在水线和水流剪切处
pw=(glow*np.exp(.9*T(X,Y,1.7,6))*(dep>.03)).ravel().astype(np.float64); q_=rng.choice(pw.size,int(os.environ.get('NPL','3400')),p=pw/pw.sum()); zz_=np.where(True,WL+wv.ravel()[q_]-rng.uniform(.02,1,q_.size)*np.minimum(dep.ravel()[q_],.5)*.9,0); sz=.0036*(1+np.minimum(rng.pareto(2.3,q_.size),5)); br=rng.uniform(.3,1,q_.size)*(1+np.minimum(rng.pareto(2.,q_.size),6))
m,n,out=material('plk'); em=n('ShaderNodeEmission'); m.node_tree.links.new(n.ramp(n.attr('c'),[(0,(.03,.36,1.)),(.6,(.05,.62,.90)),(1,(.16,.95,.72))]),em.inputs[0]); n.set(em,'Strength',n.m('MULTIPLY',n.attr('b'),float(os.environ.get('PLK','2.6')))); n.set(out,'Surface',em); m.cycles.emission_sampling='NONE'; points(s,np.stack([X.ravel()[q_],Y.ravel()[q_],zz_],-1),sz,'plankton',{'b':br,'c':rng.random(q_.size)},m)
# ---------- 眼球 ----------
Zc=2.02  # 角膜顶点高度
def rev(prof,nt=256): # 旋转体
    r,z=prof; t=np.linspace(0,2*np.pi,nt,endpoint=False); v=np.stack([np.outer(r,np.cos(t)),np.outer(r,np.sin(t)),np.repeat(z[:,None],nt,1)],-1).reshape(-1,3); return v,grid_faces(len(r),nt,True)
Rc=1.92; Rs=3.0; rl=1.50
r=np.linspace(1e-3,2.95,190); zc=Zc-Rc+np.sqrt(np.clip(Rc**2-np.minimum(r,1.80)**2,0,None)); zs=Zc-.33-Rs+np.sqrt(np.clip(Rs**2-r**2,0,None))
k=1/(1+np.exp(-(r-1.56)/.11)); zz=gaussian_filter(zc*(1-k)+zs*k,9.,mode='nearest')
vs,fs=rev((r,zz)); m,n,out=material('cornea') # 角膜：薄透明层
lp=n('ShaderNodeLightPath'); g_=n('ShaderNodeBsdfGlass',IOR=1.376); g_.inputs['Roughness'].default_value=0.; tr=n('ShaderNodeBsdfTransparent',Color=(.93,.95,.95,1)); mx=n('ShaderNodeMixShader'); n.set(mx,0,n.o(lp,'Is Shadow Ray')); n.set(mx,1,g_); n.set(mx,2,tr); n.set(out,'Surface',mx)
rr=r; vc_,fc_=rev((rr,zz[:len(rr)])); mesh(s,vc_,fc_,'cornea',None,m)
# 巩膜
q=r>=1.16; ang_=np.linspace(0,2*np.pi,256,endpoint=False); vsc,fsc=rev((r[q],zz[q]-.035-.05*np.clip((1.62-r[q])/.46,0,1))); m,n,out=material('sclera'); sx=vsc[:,0].reshape(1,-1).astype(np.float64); sy=vsc[:,1].reshape(1,-1).astype(np.float64)
vein=np.clip(ridged(T,sx,sy,1.6,4,.6,i0=3)-.5,0,1)[0]*2; rad=np.hypot(sx,sy)[0]
b=n('ShaderNodeBsdfPrincipled',Roughness=.45); b.inputs['Specular IOR Level'].default_value=.3; m.node_tree.links.new(n.ramp(n.attr('v'),[(0,(.030,.026,.028)),(.30,(.085,.066,.058)),(.62,(.24,.185,.155)),(.86,(.40,.33,.29)),(1,(.32,.15,.12))]),b.inputs['Base Color']); b.inputs['Subsurface Weight'].default_value=.4; b.inputs['Subsurface Radius'].default_value=(1.,.4,.25); b.inputs['Subsurface Scale'].default_value=.1; n.set(b,'Alpha',n.attr('a')); n.set(out,'Surface',b)
mesh(s,vsc,fsc,'sclera',{'a':(lambda t:t*t*(3-2*t))(np.clip((rad+.05*T(sx,sy,1.3,2)[0]+.025*T(sx,sy,5.,3)[0]-1.22)/.34,0,1)),'v':np.clip((rad-rl-.10)*1.15+.22*fbm(T,sx,sy,1.2,3)[0]*.6+vein*.35,0,1)},m)
# 眼角里的结膜：湿润的粉褐色软组织，填满眼球与眼睑之间
cj=(inside|(d<.25))&(np.hypot(X,Y)>2.12); Zc_=.62-.10*np.abs(XR)/3+.05*fbm(T,X,Y,1.1,3,i0=2)+.35*np.exp(-(np.clip(-d,0,9)/.16)); m,n,out=material('conj'); b=n('ShaderNodeBsdfPrincipled',Roughness=.4); b.inputs['Base Color'].default_value=(.30,.135,.110,1); b.inputs['Coat Weight'].default_value=.8; b.inputs['Coat Roughness'].default_value=.08; b.inputs['Subsurface Weight'].default_value=.5; b.inputs['Subsurface Radius'].default_value=(1.,.4,.25); b.inputs['Subsurface Scale'].default_value=.12; n.set(out,'Surface',b)
cs_=slice(None,None,2); cf=grid_faces(*X[cs_,cs_].shape); cf=cf[cj[cs_,cs_].ravel()[cf].all(1)]; mesh(s,np.stack([X[cs_,cs_],Y[cs_,cs_],Zc_[cs_,cs_]],-1).reshape(-1,3),cf,'conj',None,m)
# 虹膜：放射状纤维高度场，横向椭圆瞳孔
nt,nr=1500,260; t=np.linspace(0,2*np.pi,nt,endpoint=False); u=np.linspace(0,1,nr); TT,UU=np.meshgrid(t,u); pr=1/np.sqrt((np.cos(t)/.98)**2+(np.sin(t)/.70)**2)*(1+.012*np.sin(9*t+1)+.008*np.sin(23*t)); RR=pr[None]*(1-UU)+(rl+.22)*UU
IX,IY=RR*np.cos(TT),RR*np.sin(TT); a1=TT/(2*np.pi)
def per(fn): kk=np.clip((TT-5.4)/.88,0,1); kk=kk*kk*(3-2*kk); return fn(TT)*(1-kk)+fn(TT-2*np.pi)*kk
fibw=.030*T(IX,IY,1.2,3)+.006*T(IX,IY,4.,4); fib=per(lambda q:ridged(T,(q+fibw*.5)*24.,UU*.55,1.,4,.6,sharp=1.6,i0=1)); cry=per(lambda q:ridged(T,(q+fibw)*4.5,UU*1.5,1.,3,.5,i0=5))
col_=np.exp(-((UU-.24)/.05)**2); Zi=Zc-.66-.31*UU+.10*np.exp(-((UU-.02)/.05)**2)+.055*col_+.055*(fib-.4)*np.clip(UU*8,0,1)+.05*(cry-.4)*np.clip((UU-.2)*3,0,1)
iv=np.stack([IX,IY,Zi],-1).reshape(-1,3); m,n,out=material('iris'); b=n('ShaderNodeBsdfPrincipled',Roughness=.5); b.inputs['Specular IOR Level'].default_value=.25
m.node_tree.links.new(n.ramp(n.attr('t'),[(0,(.030,.016,.010)),(.32,(.15,.075,.030)),(.60,(.36,.20,.080)),(1,(.72,.48,.22))]),b.inputs['Base Color']); n.set(out,'Surface',b)
tone=np.clip(.16+.55*fib*(.55+.6*np.exp(-((UU-.32)/.28)**2))+.22*(cry-.45)-.34*np.clip((UU-.62)/.30,0,1)-.35*np.exp(-(UU/.05)**2)+.12*fbm(T,IX,IY,1.2,3),0,1)
mesh(s,iv,grid_faces(nr,nt,True)[:, ::-1],'iris',{'t':tone.ravel()},m)
# 反光膜：天顶星光沿原路返回，只在瞳孔里看得见
nn=700; gx=np.linspace(-1.9,1.9,nn); GX,GY=np.meshgrid(gx,gx); rg=np.hypot(GX/1.0,GY/.82); cell=ridged(T,GX,GY,9.,3,.6,i0=2); cl=fbm(T,GX,GY,1.1,4,i0=6); ves=np.clip(ridged(T,GX+.1*cl,GY,.75,4,.55,i0=7)-.62,0,1)*2.4
rg2=np.hypot(GX+.10,GY-.06); core=.95*np.exp(-(rg2/.34)**2)+.42*np.exp(-(rg/.80)**2)+.05; e=core*(.80+.16*cl)*(.82+.30*(cell-.4))*(1-.55*np.clip(ves,0,1))
mix_=np.clip(rg/.95+.12*cl,0,1)[...,None]; ec=np.array([.86,1.,.62])*(1-mix_)**2+np.array([.16,.86,.74])*2*mix_*(1-mix_)+np.array([.05,.38,.66])*mix_**2; img=image('tap',(ec*e[...,None]).astype(np.float32))
m,n,out=material('tap'); ti=n('ShaderNodeTexImage',{'image':img}); uvn=n('ShaderNodeTexCoord'); mp=n('ShaderNodeVectorMath',{'operation':'MULTIPLY_ADD'}); m.node_tree.links.new(uvn.outputs['Object'],mp.inputs[0]); mp.inputs[1].default_value=(1/3.8,1/3.8,0); mp.inputs[2].default_value=(.5,.5,0); m.node_tree.links.new(mp.outputs[0],ti.inputs[0])
em=n('ShaderNodeEmission',Color=ti.outputs[0]); em.inputs['Strength'].default_value=float(os.environ.get('TAP','.88')); n.set(out,'Surface',em); o=mesh(s,[(-1.9,-1.9,0),(1.9,-1.9,0),(1.9,1.9,0),(-1.9,1.9,0)],[(0,1,2,3)],'tapetum',None,m); o.location=(0,0,Zc-1.5)
# 泪膜弯月面 + 水珠
m,n,out=material('water'); lp=n('ShaderNodeLightPath'); g_=n('ShaderNodeBsdfGlass',IOR=1.333); g_.inputs['Roughness'].default_value=0.; tr=n('ShaderNodeBsdfTransparent'); mx=n('ShaderNodeMixShader'); n.set(mx,0,n.o(lp,'Is Shadow Ray')); n.set(mx,1,g_); n.set(mx,2,tr); n.set(out,'Surface',mx)
nd=520; pts=[]; 
while len(pts)<nd:
    a,b_=rng.uniform(-wx/2,wx/2),rng.uniform(-wy/2,wy/2); i,j=int((b_+wy/2)/px),int((a+wx/2)/px)
    if 0<=i<ny and 0<=j<nx and d[i,j]>.75: pts.append((a,b_,Z[i,j],min(.022*(1+rng.pareto(1.6)),.17)))
bm_u=14; ph=np.linspace(0,np.pi/2,9); tt=np.linspace(0,2*np.pi,22,endpoint=False); V=[];F=[];base=0
for a,b_,z0,rd in pts:
    el=1+.35*rng.random(); wob=1+.12*np.sin(2*tt+rng.uniform(0,6))+.07*np.sin(3*tt+rng.uniform(0,6)); r_=np.sin(ph[::-1])[:,None]*wob[None]*rd; 
    vv=np.stack([a+r_*np.cos(tt)*el,b_+r_*np.sin(tt),z0-.012+np.repeat((np.cos(ph[::-1])*rd*.55)[:,None],22,1)],-1).reshape(-1,3); V.append(vv); F.append(grid_faces(9,22,True)+base); base+=len(vv)
mesh(s,np.concatenate(V),np.concatenate(F),'drops',None,m)
# ---------- 光 ----------
hw=4096; hh=hw//2; phi=(.5-(np.arange(hw)+.5)/hw)*2*np.pi; the=((np.arange(hh)+.5)/hh-.5)*np.pi; PH,TH_=np.meshgrid(phi,the); dx_,dy_,dz_=np.cos(TH_)*np.cos(PH),np.cos(TH_)*np.sin(PH),np.sin(TH_); ma=math.radians(14); Lm=np.array([-math.cos(math.radians(27))*math.cos(ma),math.cos(math.radians(27))*math.sin(ma),math.sin(math.radians(27))]); cg=dx_*Lm[0]+dy_*Lm[1]+dz_*Lm[2]; ga=np.degrees(np.arccos(np.clip(cg,-1,1)))
up=np.clip(dz_,0,1); air=np.array([.20,.42,.95])*(.55+1.1*(1-up)**3)[...,None]*(.75+.35*cg**2)[...,None]*(dz_>0)[...,None]+np.array([.08,.30,.42])*.8*(dz_<=0)[...,None]
cloud=np.exp(.8*fbm(T,dx_*2+3,dy_*2+dz_*3,1.2,5,i0=2)); halo=(np.exp(-(ga/2.4)**2)*170+np.exp(-ga/7.)*6+np.exp(-ga/24.)*1.0)*(.55+.45*np.minimum(cloud,2.5)); moonc=np.array([1.,.93,.82])
S=np.roll(sky.make(hw,stars=False)[::-1],int(hw*float(os.environ.get('SKYROT','.62'))),1)*(dz_>0)[...,None]; rs=np.random.default_rng(8); st_=np.zeros((hh,hw,3),np.float32)
for _ in range(int(os.environ.get('NST','2600'))):
    b_=math.asin(rs.uniform(.12,1)) if rs.random()<.75 else abs(rs.laplace(0,.3)); a_=rs.uniform(-np.pi,np.pi); iy=int((b_/np.pi+.5)*hh); ix=int((.5-a_/(2*np.pi))*hw)%hw; w_=max(int(2.2/max(math.cos(b_),.08)),2); f_=min(.35*(1+rs.pareto(1.25)),26); t_=rs.uniform(.2,1); xs=(np.arange(ix-w_,ix+w_+1))%hw; ys=np.clip(np.arange(iy-2,iy+3),0,hh-1); st_[ys[:,None],xs[None]]+=np.array([1.2-.45*t_,1.,.65+.6*t_],np.float32)*f_
hz=(lambda t:t*t*(3-2*t))(np.clip((dz_-.03)/.27,0,1))[...,None]; refl=hz*(S*np.array([1.05,1.,1.1])*float(os.environ.get('MW','6'))+st_*float(os.environ.get('STAR','7'))+air*float(os.environ.get('AIRG','.10'))+halo[...,None]*moonc*float(os.environ.get('HALO','.8'))); refl=refl.astype(np.float32); diff=(air*float(os.environ.get('FILL','.62'))+np.minimum(halo,14)[...,None]*moonc*.55).astype(np.float32); diff=cv2.resize(cv2.resize(diff,(512,256),interpolation=cv2.INTER_AREA),(1024,512))
w=s.world.node_tree; n=N(w); wo=n('ShaderNodeOutputWorld'); tc=n('ShaderNodeTexCoord'); mxs=n('ShaderNodeMixShader'); lp=n('ShaderNodeLightPath'); w.links.new(n.o(lp,'Is Glossy Ray'),mxs.inputs[0])
for i_,(nm,im_) in enumerate((('diff',diff),('refl',refl))):
    et=n('ShaderNodeTexEnvironment',{'image':image(nm,im_)}); w.links.new(tc.outputs['Generated'],et.inputs[0]); bg=n('ShaderNodeBackground'); w.links.new(et.outputs[0],bg.inputs[0]); w.links.new(bg.outputs[0],mxs.inputs[1+i_])
w.links.new(mxs.outputs[0],wo.inputs[0])
l=bpy.data.lights.new('moon','SUN'); l.energy=float(os.environ.get('MOON','6.6')); l.angle=math.radians(float(os.environ.get('MANG','9'))); l.color=(1.,.93,.80); lo_=link(s,bpy.data.objects.new('moon',l)); lo_.rotation_euler=(0,math.radians(-(90-27)),math.radians(-14)); lo_.visible_glossy=False
# 只负责皮肤与水面高光的月光；角膜里的月亮来自天空贴图，形状才真实
l2=l.copy(); l2.energy=l.energy*float(os.environ.get('SPEC','1.0')); l2.angle=math.radians(5); lg=link(s,bpy.data.objects.new('moon_spec',l2)); lg.rotation_euler=lo_.rotation_euler; lg.visible_diffuse=False; lg.visible_transmission=False; rc=bpy.data.collections.new('wet'); [rc.objects.link(o_) for o_ in s.objects if o_.name in ('skin','drops','sea','conj')]; lg.light_linking.receiver_collection=rc
ortho(s,FW,(0,0,30)); s.view_settings.exposure=0; print('verts',len(v)); render(s,OUT)
