"""第 14 段 鲸的眼睛，画面宽 0.16 m。1 BU = 1 cm。镜头从天顶正下看，月光来自画面左侧 27° 高。
用法 python s14_eye.py 输出.exr 宽 高 采样"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
from shortkit.blender import *; from shortkit.noise import *; import sky
from scipy.ndimage import distance_transform_edt, gaussian_filter
OUT,W,H,SPP=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); Q=float(os.environ.get('Q','1'))
FW=float(os.environ.get('FW','15.5')); s=reset(); setup(s,W,H,SPP,bounces=8,transp=12); s.cycles.adaptive_threshold=.015
T=Tex(1024,8,8); nx=int(2300*Q); wx,wy=FW*1.06,FW*.53+.5; ny=int(nx*wy/wx); x=np.linspace(-wx/2,wx/2,nx); y=np.linspace(-wy/2,wy/2,ny); X,Y=np.meshgrid(x,y); px=wx/nx
# ---------- 眼裂轮廓：上睑弧度大，下睑平缓，内外眦不对称 ----------
def lids(x):
    u=np.clip((x+.12)/2.95,-1,1); up=1.72*np.clip(1-np.abs(u)**2.3,0,1)**.80*(1+.10*u); lo=-1.38*np.clip(1-np.abs(u)**2.1,0,1)**.86*(1-.12*u); return up,lo
ang=np.radians(-7); XR,YR=X*np.cos(ang)-Y*np.sin(ang),X*np.sin(ang)+Y*np.cos(ang)
XR=XR+.035*T(X,Y,.6,1); YR=YR+.030*T(X,Y,.6,2)
up,lo=lids(XR); inside=(YR<up)&(YR>lo); d=(distance_transform_edt(~inside)-distance_transform_edt(inside)).astype(np.float32)*px; d=gaussian_filter(d,.035/px)
upper=1/(1+np.exp(-(YR-.12*XR*0)/.25)); th=np.arctan2(YR*1.35,XR)
# ---------- 皮肤高度场 ----------
fold=lambda c,w,a:a*np.exp(-.5*((d-c)/w)**2)
warp=.13*T(X,Y,.20,3)+.035*T(X,Y,.55,4)+.007*T(X,Y,1.8,5); dw=d+warp*np.clip(d,0,1.4)*np.clip(d,0,1.4)*.8
am=lambda i:np.clip(.62+.55*T(XR,YR*1.3,.28,i),.12,1.25)
bulge=1.15*np.exp(-(np.clip(d,0,9)/2.5)**1.6)
roll=.34*np.sqrt(np.clip(1-((d-.36)/.36)**2,0,1))   # 睑缘圆滚边
g=lambda c,w,a:-a*np.exp(-np.abs(dw-c)/w)            # 锐利的褶沟
Z=bulge+roll+upper*(g(.95,.06,.30)*am(1)+g(1.50,.07,.24)*am(2)+g(2.15,.09,.20)*am(3)+g(2.95,.11,.15)*am(4)+g(3.9,.13,.10)*am(5))+(1-upper)*(g(.82,.055,.24)*am(6)+g(1.28,.06,.20)*am(7)+g(1.85,.08,.17)*am(1)+g(2.6,.10,.12)*am(2)+g(3.4,.12,.08)*am(3))
Z+=upper*(.16*np.exp(-((dw-1.27)/.24)**2)+.11*np.exp(-((dw-2.1)/.33)**2))+(1-upper)*(.12*np.exp(-((dw-1.08)/.2)**2)+.09*np.exp(-((dw-1.7)/.26)**2))
corner=np.exp(-((np.abs(XR+.12)-3.3)/1.5)**2)*np.exp(-(YR/1.2)**2) # 眼角放射纹
cr=ridged(T,XR*.55,YR+.10*np.sign(XR)*0+warp,1.6,4,.5,i0=2); Z-=.10*corner*np.clip(cr-.45,0,1)*2.*np.clip(d*3,0,1)
# 同心细纹 + 皮肤微纹理 + 划痕
con=ridged(T,th*.55+warp*.5,dw*2.3+.25*warp,1.3,3,.5,sharp=3.,i0=1); Z-=.060*np.clip(con-.34,0,1)*np.exp(-(d/4.2)**2)*np.clip((d-.40)*3,0,1)
con2=ridged(T,th*1.0+warp,dw*6.5,1.3,2,.5,sharp=3.,i0=4); Z-=.013*np.clip(con2-.3,0,1)*np.clip((d-.15)*3,0,1)
mic=ridged(T,X+warp*.3,Y+warp*.3,3.4,4,.6,i0=4); Z-=.0055*np.clip(mic-.35,0,1)*np.clip((d-.2)*3,0,1); Z+=.0011*fbm(T,X,Y,11.,2,.6,i0=6)
Z+=.035*fbm(T,X,Y,.45,3,.5,i0=5)*np.clip(d-.4,0,1)
rng=np.random.default_rng(4); scar=np.zeros_like(Z)
for _ in range(26):
    cx,cy,a,l,w_=rng.uniform(-8,8),rng.uniform(-4,4),rng.normal(.5,.5),rng.uniform(.5,3.2),rng.uniform(.008,.028); u=(X-cx)*np.cos(a)+(Y-cy)*np.sin(a); v=-(X-cx)*np.sin(a)+(Y-cy)*np.cos(a)+.05*u*u*rng.normal(0,.6)
    scar=np.maximum(scar,np.exp(-.5*(v/w_)**2)*(np.abs(u)<l/2)*np.clip((l/2-np.abs(u))*3,0,1)*rng.uniform(.3,1))
scar*=np.clip((d-.7)*2,0,1); Z-=.012*scar
Z=np.where(d<0,Z-6*np.clip(-d,0,1)**.8-0*d,Z)          # 睑缘向内翻折
# 水膜：在凹处积水；水珠
pool=np.clip(gaussian_filter(Z,.09/px)-Z,0,None); wet=gaussian_filter(Z,.022/px)
alb=np.clip(.50+.20*fbm(T,X,Y,.35,4,i0=0)+.10*fbm(T,X,Y,2.,3,i0=3),0,1)
keep=d>-.45
def grid_mesh():
    v=np.stack([X,Y,Z],-1).reshape(-1,3); f=grid_faces(ny,nx); k=keep.reshape(-1); f=f[k[f].all(1)]; return v,f
v,f=grid_mesh()
m,n,out=material('skin'); al=n.attr('alb'); sc=n.attr('scar'); rim=n.attr('rim')
col=n.ramp(al,[(0,(.010,.0125,.016)),(.5,(.026,.030,.036)),(1,(.060,.064,.070))]); c2=n('ShaderNodeMix',{'data_type':'RGBA'}); m.node_tree.links.new(col,c2.inputs[6]); c2.inputs[7].default_value=(.20,.19,.185,1); m.node_tree.links.new(n.m('MULTIPLY',sc,.55),c2.inputs[0])
c3=n('ShaderNodeMix',{'data_type':'RGBA'}); m.node_tree.links.new(c2.outputs[2],c3.inputs[6]); c3.inputs[7].default_value=(.075,.042,.036,1); m.node_tree.links.new(rim,c3.inputs[0])
b=n('ShaderNodeBsdfPrincipled'); m.node_tree.links.new(c3.outputs[2],b.inputs['Base Color']); n.set(b,'Roughness',n.m('ADD',.36,n.m('MULTIPLY',al,.3))); b.inputs['Specular IOR Level'].default_value=.35
b.inputs['Coat Weight'].default_value=1.; n.set(b,'Coat Roughness',n.m('ADD',.045,n.m('MULTIPLY',n.attr('cr'),.22))); b.inputs['Coat IOR'].default_value=1.33; b.inputs['Subsurface Weight'].default_value=.12; b.inputs['Subsurface Radius'].default_value=(.10,.06,.045); b.inputs['Subsurface Scale'].default_value=.6
bp=n('ShaderNodeBump'); bp.inputs['Strength'].default_value=.55; bp.inputs['Distance'].default_value=.05; m.node_tree.links.new(n.m('ADD',n.attr('wetdiff'),n.attr('ripple')),bp.inputs['Height']); m.node_tree.links.new(bp.outputs[0],b.inputs['Coat Normal']); n.set(out,'Surface',b)
rp=.30*fbm(T,X,Y,.9,2,.5,i0=2)+.03*fbm(T,X,Y,5.,2,.5,i0=1)
mesh(s,v,f,'skin',{'alb':alb.ravel(),'scar':scar.ravel(),'rim':(np.exp(-(np.clip(d,0,9)/.20)**2)*.8).ravel(),'wetdiff':((wet-Z)*14).ravel(),'ripple':rp.ravel()*.35,'cr':np.clip(.5+.45*fbm(T,X,Y,.7,4,i0=6),0,1).ravel()},m)
# ---------- 眼球 ----------
Zc=2.02  # 角膜顶点高度
def rev(prof,nt=256): # 旋转体
    r,z=prof; t=np.linspace(0,2*np.pi,nt,endpoint=False); v=np.stack([np.outer(r,np.cos(t)),np.outer(r,np.sin(t)),np.repeat(z[:,None],nt,1)],-1).reshape(-1,3); return v,grid_faces(len(r),nt,True)
Rc=1.92; Rs=3.0; rl=1.50
r=np.linspace(1e-3,2.95,190); zc=Zc-Rc+np.sqrt(np.clip(Rc**2-np.minimum(r,1.80)**2,0,None)); zs=Zc-.33-Rs+np.sqrt(np.clip(Rs**2-r**2,0,None))
k=1/(1+np.exp(-(r-1.52)/.05)); zz=gaussian_filter(zc*(1-k)+zs*k,5.)
vs,fs=rev((r,zz)); m,n,out=material('cornea') # 角膜：薄透明层
lp=n('ShaderNodeLightPath'); g_=n('ShaderNodeBsdfGlass',IOR=1.376); g_.inputs['Roughness'].default_value=0.; tr=n('ShaderNodeBsdfTransparent',Color=(.93,.95,.95,1)); mx=n('ShaderNodeMixShader'); n.set(mx,0,n.o(lp,'Is Shadow Ray')); n.set(mx,1,g_); n.set(mx,2,tr); n.set(out,'Surface',mx)
rr=r[r<rl+.30]; vc_,fc_=rev((rr,zz[:len(rr)])); mesh(s,vc_,fc_,'cornea',None,m)
# 巩膜
q=r>=rl+.015; ang_=np.linspace(0,2*np.pi,256,endpoint=False); vsc,fsc=rev((r[q],zz[q]-.006-.10*np.exp(-((r[q]-rl-.015)/.045)))); m,n,out=material('sclera'); sx=vsc[:,0].reshape(1,-1).astype(np.float64); sy=vsc[:,1].reshape(1,-1).astype(np.float64)
vein=np.clip(ridged(T,sx,sy,1.6,4,.6,i0=3)-.5,0,1)[0]*2; rad=np.hypot(sx,sy)[0]
b=n('ShaderNodeBsdfPrincipled',Roughness=.45); b.inputs['Specular IOR Level'].default_value=.3; m.node_tree.links.new(n.ramp(n.attr('v'),[(0,(.010,.006,.005)),(.30,(.030,.018,.013)),(.62,(.12,.078,.058)),(.86,(.21,.15,.12)),(1,(.17,.055,.040))]),b.inputs['Base Color']); b.inputs['Coat Weight'].default_value=.6; b.inputs['Coat Roughness'].default_value=.06; n.set(out,'Surface',b)
mesh(s,vsc,fsc,'sclera',{'v':np.clip((rad-rl-.10)*1.15+.22*fbm(T,sx,sy,1.2,3)[0]*.6+vein*.35,0,1)},m)
# 虹膜：放射状纤维高度场，横向椭圆瞳孔
nt,nr=1500,260; t=np.linspace(0,2*np.pi,nt,endpoint=False); u=np.linspace(0,1,nr); TT,UU=np.meshgrid(t,u); pr=1/np.sqrt((np.cos(t)/.98)**2+(np.sin(t)/.70)**2)*(1+.012*np.sin(9*t+1)+.008*np.sin(23*t)); RR=pr[None]*(1-UU)+(rl+.22)*UU
IX,IY=RR*np.cos(TT),RR*np.sin(TT); a1=TT/(2*np.pi)
def per(fn): kk=np.clip((TT-5.4)/.88,0,1); kk=kk*kk*(3-2*kk); return fn(TT)*(1-kk)+fn(TT-2*np.pi)*kk
fibw=.030*T(IX,IY,1.2,3)+.006*T(IX,IY,4.,4); fib=per(lambda q:ridged(T,(q+fibw*.5)*24.,UU*.55,1.,4,.6,sharp=1.6,i0=1)); cry=per(lambda q:ridged(T,(q+fibw)*4.5,UU*1.5,1.,3,.5,i0=5))
col_=np.exp(-((UU-.24)/.05)**2); Zi=Zc-.66-.31*UU+.10*np.exp(-((UU-.02)/.05)**2)+.055*col_+.055*(fib-.4)*np.clip(UU*8,0,1)+.05*(cry-.4)*np.clip((UU-.2)*3,0,1)
iv=np.stack([IX,IY,Zi],-1).reshape(-1,3); m,n,out=material('iris'); b=n('ShaderNodeBsdfPrincipled',Roughness=.5); b.inputs['Specular IOR Level'].default_value=.25
m.node_tree.links.new(n.ramp(n.attr('t'),[(0,(.012,.007,.004)),(.35,(.070,.036,.016)),(.62,(.19,.105,.045)),(1,(.42,.27,.13))]),b.inputs['Base Color']); n.set(out,'Surface',b)
tone=np.clip(.16+.55*fib*(.55+.6*np.exp(-((UU-.32)/.28)**2))+.22*(cry-.45)-1.1*np.clip((UU-.66)/.20,0,1)-.35*np.exp(-(UU/.05)**2)+.12*fbm(T,IX,IY,1.2,3),0,1)
mesh(s,iv,grid_faces(nr,nt,True)[:, ::-1],'iris',{'t':tone.ravel()},m)
# 反光膜：天顶星光沿原路返回，只在瞳孔里看得见
nn=700; gx=np.linspace(-1.9,1.9,nn); GX,GY=np.meshgrid(gx,gx); rg=np.hypot(GX/1.0,GY/.82); cell=ridged(T,GX,GY,9.,3,.6,i0=2); cl=fbm(T,GX,GY,1.1,4,i0=6); ves=np.clip(ridged(T,GX+.1*cl,GY,.75,4,.55,i0=7)-.62,0,1)*2.4
rg2=np.hypot(GX+.10,GY-.06); core=.95*np.exp(-(rg2/.34)**2)+.42*np.exp(-(rg/.80)**2)+.05; e=core*(.80+.16*cl)*(.82+.30*(cell-.4))*(1-.55*np.clip(ves,0,1))
mix_=np.clip(rg/.95+.12*cl,0,1)[...,None]; ec=np.array([.62,1.,.80])*(1-mix_)+np.array([.06,.42,.62])*mix_; img=image('tap',(ec*e[...,None]).astype(np.float32))
m,n,out=material('tap'); ti=n('ShaderNodeTexImage',{'image':img}); uvn=n('ShaderNodeTexCoord'); mp=n('ShaderNodeVectorMath',{'operation':'MULTIPLY_ADD'}); m.node_tree.links.new(uvn.outputs['Object'],mp.inputs[0]); mp.inputs[1].default_value=(1/3.8,1/3.8,0); mp.inputs[2].default_value=(.5,.5,0); m.node_tree.links.new(mp.outputs[0],ti.inputs[0])
em=n('ShaderNodeEmission',Color=ti.outputs[0]); em.inputs['Strength'].default_value=float(os.environ.get('TAP','.62')); n.set(out,'Surface',em); o=mesh(s,[(-1.9,-1.9,0),(1.9,-1.9,0),(1.9,1.9,0),(-1.9,1.9,0)],[(0,1,2,3)],'tapetum',None,m); o.location=(0,0,Zc-1.5)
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
S=sky.make(4096); simg=image('sky',S[::-1]); w=s.world.node_tree; n=N(w); wo=n('ShaderNodeOutputWorld'); bg=n('ShaderNodeBackground'); et=n('ShaderNodeTexEnvironment',{'image':simg}); tc=n('ShaderNodeTexCoord'); mp=n('ShaderNodeMapping'); w.links.new(tc.outputs['Generated'],mp.inputs[0]); mp.inputs['Rotation'].default_value=(0,0,math.radians(float(os.environ.get('SKYROT','200')))); w.links.new(mp.outputs[0],et.inputs[0]); w.links.new(et.outputs[0],bg.inputs[0]); bg.inputs[1].default_value=float(os.environ.get('SKY','1.5')); w.links.new(bg.outputs[0],wo.inputs[0])
l=bpy.data.lights.new('moon','SUN'); l.energy=float(os.environ.get('MOON','6.0')); l.angle=math.radians(1.2); l.color=(.86,.93,1.); lo_=link(s,bpy.data.objects.new('moon',l)); lo_.rotation_euler=(0,math.radians(-(90-27)),math.radians(-14))
ortho(s,FW,(0,0,30)); s.view_settings.exposure=0; print('verts',len(v)); render(s,OUT)
