"""第 14 段 鲸的眼睛，画面宽 0.155 m。1 BU = 1 cm。镜头从天顶正下看，月光穿过薄云从画面左侧 27° 高照来，一层薄薄的海水拂过下眼睑。
结构参照座头鲸的水下实拍：睑裂里几乎全是深褐近黑的虹膜，看不到眼白；眼睑厚而松，褶子从眼后绕到眼前。皮肤的起伏和肤色在 eyeskin.py，鲸皮、母子两段用的也是它。
画面放宽到 20 厘米以上时，外圈另有一块粗一些的皮肤，与细的缝成一张网。
用法 python s14_eye.py 输出.exr 宽 高 采样"""
import sys, os; from pathlib import Path; D=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=shots(D)
from shortkit.blender import *; from shortkit.noise import *; import sky, cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
OUT,W,H,SPP=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); ev=lambda k,v:float(os.environ.get(k,v)); Q=ev('Q','1'); C=lambda *a:np.array(a,np.float32); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
FW=ev('FW','15.5'); s=reset(); setup(s,W,H,SPP,bounces=8,transp=12); s.cycles.adaptive_threshold=.008
import eyeskin as es; from eyeskin import ze,q,slope,RI
T,T4=es.tex(); YOUNG=bool(ev('YOUNG','0')); CW,CH=ev('CW','18')*1.10,ev('CW','18')*.5625+1.4; SW,SH=54.,44.; P=es.patch(CW,CH,int(2300*Q),YOUNG); globals().update({k:v for k,v in vars(P).items() if k not in('col','T','T4')})
wide=FW>18.5 or 'SKIRT' in os.environ; PS=es.patch(SW,SH,int(ev('SQ','1700')),YOUNG) if wide else None      # 外圈
if wide: # 细网格的边上慢慢过渡成粗网格的样子，再缝成一张网
    e_=np.minimum(P.wx/2-np.abs(X),P.wy/2-np.abs(Y)); k_=1-sm((e_-.12)/.8); mu,mv=((X-PS.X[0,0])/PS.px).astype(np.float32),((Y-PS.Y[0,0])/PS.px).astype(np.float32)
    for n_ in ('Z','Zsk','col','base1','cr','ct0','sp'): a_=getattr(P,n_).astype(np.float32); b_=cv2.remap(getattr(PS,n_).astype(np.float32),mu,mv,cv2.INTER_LINEAR); w0=k_ if a_.ndim==2 else k_[...,None]; setattr(P,n_,(a_*(1-w0)+b_*w0).astype(np.float32))
    Z,Zsk=P.Z,P.Zsk
rampc=lambda t,st:np.stack([np.interp(t,[p for p,_ in st],[c[i] for _,c in st]) for i in range(3)],-1); WL=ev('WL','1.10'); rng=np.random.default_rng(4)
# ---------- 海水：一层柔和起伏的薄水，漫过下眼睑 ----------
rw=np.random.default_rng(12); WAVES=[]                                      # 每列小波：波数x 波数y 相位 振幅 频率 组别
for g_,cnt in ((0,40),(1,24)):
    for _ in range(cnt): lam=2.2*4.5**rw.random() if g_==0 else .55*3.**rw.random(); a_=np.radians(215+rw.normal(0,60 if g_==0 else 70)); kk=2*np.pi/lam; WAVES.append((kk*np.cos(a_),kk*np.sin(a_),rw.uniform(0,6.28),.0036*lam**1.1 if g_==0 else .0016*lam**1.2,.11*np.sqrt(981*kk+72*kk**3),g_))
def swell(X,Y,t=0.):
    a=b=0.; n1,n2=.3*T(X,Y,.12,1),.5*T(X,Y,.25,3)
    for kx,ky,ph,A,om,g_ in WAVES:
        c=A*np.cos(kx*X+ky*Y+ph-om*t+(n1 if g_==0 else n2))
        if g_==0: a=a+c
        else: b=b+c
    return ((a+b*np.clip(.6+.6*T(X,Y,.18,5),0,1.4))*ev('WAVE','.62')).astype(np.float32)
def caustic(o,h,depth):
    px=o.px; gy,gx=np.gradient(gaussian_filter(h,.06/px),px); z=np.zeros_like(h); rs=np.random.default_rng(1)
    for _ in range(4): a=o.X-depth*.42*gx+rs.uniform(-px,px,o.X.shape); b=o.Y-depth*.42*gy+rs.uniform(-px,px,o.X.shape); z+=np.bincount((np.clip(((b+o.wy/2)/px).astype(int),0,o.ny-1)*o.nx+np.clip(((a+o.wx/2)/px).astype(int),0,o.nx-1)).ravel(),minlength=o.nx*o.ny).reshape(o.ny,o.nx).astype(np.float32)/4
    return gaussian_filter(z,.14/px)
def soak(o,t=0.): # 水漫过这块皮肤之后的颜色、水膜和荧光
    o.wv=swell(o.X,o.Y,t); o.dep=dep=WL+o.wv-o.Zsk; dpc=np.clip(dep,0,9); g_=np.gradient(gaussian_filter(dep,.05/o.px),o.px); o.sdw=sdw=dep/np.clip(np.hypot(*g_),.12,3.); o.Zw=WL+o.wv+.11*np.exp(-dpc/.10); un=sm((sdw+.012)/.040); wetb=np.exp(-np.clip(-dep,0,9)/.30)*(1-un)
    ca=1+un*(np.clip(caustic(o,WL+o.wv,dpc*2.2),.4,2.2)-1)*.55+(1.5*np.exp(-((sdw-.030)/.013)**2)*np.clip(.55+.55*fbm(T,o.X,o.Y,.55,3,.6,i0=1),.08,1.6)-.40*np.exp(-((sdw-.002)/.014)**2))*(o.d>.2)     # 末两项：水线弯月面把光聚成一道细亮边
    dk=(un*(1-np.exp(-dpc/.80)))[...,None]; col=o.col*(1-dk+dk*C(.07,.36,.70))*ca[...,None]*(1-.25*wetb)[...,None]; gl=gaussian_filter((np.exp(-dpc/.22)*np.clip(.3+.6*fbm(T,o.X,o.Y,.30,3,.6,i0=5),0,1.5)*un).astype(np.float32),.16/o.px)*ev('GLOW','.010')
    o.dpc=dpc; return {'col':col.reshape(-1,3),'ro':np.clip(.46-.10*wetb,.3,.8).ravel(),'cr':o.cr.ravel(),'glow':(gl+.0030*(1-np.exp(-dpc/1.2))*un).ravel(),'sp':o.sp.ravel(),'ct':(o.ct0*(1-.5*un)).ravel()}
# ---------- 皮肤材质 ----------
m,n,out=material('skin'); lk=m.node_tree.links; b=n('ShaderNodeBsdfPrincipled'); lk.new(n.attr('col','Vector'),b.inputs['Base Color']); n.set(b,'Roughness',n.attr('ro')); n.set(b,'Specular IOR Level',n.attr('sp')); n.set(b,'Coat Weight',n.attr('ct')); n.set(b,'Coat Roughness',n.attr('cr')); b.inputs['Coat IOR'].default_value=1.5
b.inputs['Subsurface Weight'].default_value=.22; b.inputs['Subsurface Radius'].default_value=(1.,.55,.38); b.inputs['Subsurface Scale'].default_value=.035; b.inputs['Emission Color'].default_value=(.030,.36,.62,1); n.set(b,'Emission Strength',n.attr('glow')); n.set(out,'Surface',b); m.cycles.emission_sampling='NONE'
def fill(m,v,quads,tris,attrs): # 往空网格里填顶点、四边形和三角形
    n4,n3=len(quads),0 if tris is None else len(tris); lp=np.concatenate([quads.ravel(),tris.ravel()]) if n3 else quads.ravel(); m.vertices.add(len(v)); m.vertices.foreach_set('co',np.asarray(v,np.float32).ravel()); m.loops.add(len(lp)); m.loops.foreach_set('vertex_index',lp.astype(np.int32)); m.polygons.add(n4+n3); m.polygons.foreach_set('loop_start',np.concatenate([np.arange(n4)*4,n4*4+np.arange(n3)*3]).astype(np.int32)); m.polygons.foreach_set('use_smooth',np.ones(n4+n3,bool))
    for k_,v_ in attrs.items(): a=m.attributes.new(k_,'FLOAT_VECTOR' if k_=='col' else 'FLOAT','POINT'); v_ is not None and a.data.foreach_set('vector' if k_=='col' else 'value',np.asarray(v_,np.float32).ravel())
    m.update(calc_edges=True); return m
def cut(o,k): f=grid_faces(o.ny,o.nx); return f[k.ravel()[f].all(1)]
at=soak(P); vs=[np.stack([X,Y,Z],-1).reshape(-1,3)]; fs=cut(P,d>-.14); tris=None
if wide: a2=soak(PS); at={k_:np.concatenate([at[k_],a2[k_]]) for k_ in at}; vs.append(np.stack([PS.X,PS.Y,PS.Z],-1).reshape(-1,3)); q4,tris=es.sew(P.x,P.y,PS.x,PS.y); fs=np.concatenate([fs,q4])
me_=fill(bpy.data.meshes.new('skin'),np.concatenate(vs),fs,tris,at); me_.materials.append(m); link(s,bpy.data.objects.new('skin',me_))
# ---------- 水面 ----------
m,n,out=material('sea'); lp=n('ShaderNodeLightPath'); g_=n('ShaderNodeBsdfGlass',IOR=1.333,Color=(.97,.995,1.,1)); g_.inputs['Roughness'].default_value=0.; tr=n('ShaderNodeBsdfTransparent',Color=(.95,.985,1.,1)); mx=n('ShaderNodeMixShader'); n.set(mx,0,n.m('MAXIMUM',n.o(lp,'Is Shadow Ray'),n.o(lp,'Is Diffuse Ray'))); n.set(mx,1,g_); n.set(mx,2,tr)
g2=n('ShaderNodeBsdfGlossy'); g2.inputs['Roughness'].default_value=.10; g2.inputs['Color'].default_value=(.11,.12,.13,1); ad=n('ShaderNodeAddShader'); n.set(ad,0,mx); n.set(ad,1,g2); m2=n('ShaderNodeMixShader'); n.set(m2,0,n.attr('fd')); n.set(m2,1,n('ShaderNodeBsdfTransparent')); n.set(m2,2,ad); n.set(out,'Surface',m2); seamat=m
def sea(o,st,name): h=lambda a:a[::st,::st]; f=grid_faces(*h(o.X).shape); k=((h(o.dep)>-.12)&(h(o.d)>.25)).ravel(); f=f[k[f].all(1)]; len(f) and mesh(s,np.stack([h(o.X),h(o.Y),h(o.Zw)],-1).reshape(-1,3),f,name,{'fd':sm((h(o.sdw)+.012)/.026).ravel()},m)
sea(P,2,'sea')
if wide: sea(PS,1,'sea2')
# 荧光：只在水贴着皮肤的地方零星几点
pw=np.exp(-P.dpc/.30)*np.clip(.35+.6*fbm(T,X,Y,.45,3,.6,i0=5),0,2)**2*(P.dep>.03)*(d>.3)
NPL=int(ev('NPL','420')); qi=rng.choice(pw.size,NPL,p=((pw+1e-12)/(pw+1e-12).sum()).ravel()); zz_=P.Zw.ravel()[qi]-.02-rng.beta(1.2,2.,NPL)*P.dpc.ravel()[qi]*.9; m,n,out=material('plk'); em=n('ShaderNodeEmission'); m.node_tree.links.new(n.ramp(n.attr('c'),[(0,(.06,.42,.85)),(1,(.16,.72,.80))]),em.inputs[0]); n.set(em,'Strength',n.m('MULTIPLY',n.attr('b'),ev('PLK','.45'))); n.set(out,'Surface',em); m.cycles.emission_sampling='NONE'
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
refl=(hz*(lit[...,None]*C(.86,.93,1.)*ev('CLOUD','.18')+S*sm((dz_-.22)/.36)[...,None]*C(1.05,1.,1.1)*ev('MW','6')+air*ev('AIRG','.16')*(.7+.5*cloud)[...,None]+halo[...,None]*mc*ev('HALO','.45'))).astype(np.float32); diff=(air*ev('FILL','.30')+np.minimum(halo,14)[...,None]*mc*.55).astype(np.float32); diff=cv2.resize(diff,(1024,512),interpolation=cv2.INTER_AREA)
w=s.world.node_tree; n=N(w); wo=n('ShaderNodeOutputWorld'); tc=n('ShaderNodeTexCoord'); mxs=n('ShaderNodeMixShader'); lp=n('ShaderNodeLightPath'); w.links.new(n.o(lp,'Is Glossy Ray'),mxs.inputs[0])
for i_,(nm,im_) in enumerate((('diff',diff),('refl',refl))): et=n('ShaderNodeTexEnvironment',{'image':image(nm,im_)}); w.links.new(tc.outputs['Generated'],et.inputs[0]); bg=n('ShaderNodeBackground'); w.links.new(et.outputs[0],bg.inputs[0]); w.links.new(bg.outputs[0],mxs.inputs[1+i_])
w.links.new(mxs.outputs[0],wo.inputs[0])
# 角膜里的星星：按镜面反射逐颗算出落点（法线是视线与星光的角平分线），不靠随机采样，所以干净细小
rs=np.random.default_rng(8); NS=int(ev('NST','900')); sa=np.arcsin(rs.uniform(.45,1,NS)); sp=rs.uniform(-np.pi,np.pi,NS); sl_=np.tan((np.pi/2-sa)/2); rm=np.interp(sl_,slope[:1700],q[:1700]); mag=np.minimum(.30*(1+rs.pareto(1.5,NS)),7); tt=rs.random(NS); xs,ys=rm*np.cos(sp),rm*np.sin(sp)
m,n,out=material('stars'); em=n('ShaderNodeEmission'); m.node_tree.links.new(n.ramp(n.attr('c'),[(0,(1.,.80,.58)),(.5,(1.,.97,.92)),(1,(.66,.82,1.))]),em.inputs[0]); n.set(em,'Strength',n.m('MULTIPLY',n.attr('b'),ev('STAR','.9'))); n.set(out,'Surface',em); m.cycles.emission_sampling='NONE'; o=points(s,np.stack([xs,ys,ze(np.hypot(xs,ys))+.004],-1),.0026*mag**.28,'stars',{'b':mag**.72,'c':tt},m); o.visible_diffuse=o.visible_glossy=o.visible_transmission=o.visible_shadow=False
# ---------- 月光：薄云把它化开，所以边缘柔和 ----------
l=bpy.data.lights.new('moon','SUN'); l.energy=ev('MOON','8.5'); l.angle=math.radians(ev('MANG','14')); l.color=(1.,.93,.82); a=link(s,bpy.data.objects.new('moon',l)); a.rotation_euler=(0,math.radians(-(90-27)),math.radians(-14)); a.visible_glossy=False
l2=l.copy(); l2.energy=l.energy*ev('SPEC','.52'); l2.angle=math.radians(18); g=link(s,bpy.data.objects.new('moon_spec',l2)); g.rotation_euler=a.rotation_euler; g.visible_diffuse=False; g.visible_transmission=False; l3=l.copy(); l3.energy=l.energy*ev('SHEEN','.50'); l3.angle=math.radians(26); l3.color=(.80,.90,1.); g3=link(s,bpy.data.objects.new('cloud_spec',l3)); g3.rotation_euler=(0,math.radians(-(90-58)),math.radians(-24)); g3.visible_diffuse=False; g3.visible_transmission=False; rc=bpy.data.collections.new('wet'); [rc.objects.link(o_) for o_ in s.objects if o_.name in ('skin','sea','sea2')]; rs_=bpy.data.collections.new('skin_only'); [rs_.objects.link(o_) for o_ in s.objects if o_.name =='skin']; g.light_linking.receiver_collection=rs_; g3.light_linking.receiver_collection=rc
ortho(s,FW,(0,0,30)); s.view_settings.exposure=0; print('verts',nx*ny+(PS.nx*PS.ny if wide else 0))
if 'BORDER' in os.environ: s.render.use_border=s.render.use_crop_to_border=True; s.render.border_min_x,s.render.border_max_x,s.render.border_min_y,s.render.border_max_y=map(float,os.environ['BORDER'].split(','))   # 只渲一块看细节
render(s,OUT)
