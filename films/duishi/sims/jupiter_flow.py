"""木星云顶：按实测的纬向急流剖面推动示踪物，加上大红斑、白卵和切变区里的小涡旋，反复拉伸折叠出丝缕与涡卷。
若 data/ 里有卡西尼全球图 jupiter_PIA07782.jpg 或 .tif，就直接用真实影像，不再模拟。
用法 python jupiter_flow.py 输出.npy [宽]"""
import sys,os,glob; import numpy as np, cv2; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','..'))
O=sys.argv[1]; W=int(sys.argv[2]) if len(sys.argv)>2 else 4096; H=W//2; D=os.environ.get('SHORTS_DATA') or os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data')
f=glob.glob(D+'/jupiter_PIA07782.*')
if f:
    a=cv2.imread(f[0])[...,::-1]; a=cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255; m=a.max(-1)<.03; prof=np.array([a[i][~m[i]].mean(0) if (~m[i]).any() else np.nan*np.zeros(3) for i in range(H)]); ok=~np.isnan(prof[:,0]); prof=np.stack([np.interp(np.arange(H),np.where(ok)[0],prof[ok,c]) for c in range(3)],-1); a=np.where(m[...,None],prof[:,None],a); a=a**2.2; np.save(O,(np.sqrt(np.clip(a,0,1))*255).astype(np.uint8)); print('真实影像',f[0]); sys.exit()
import taichi as ti; from shortkit import lumen; from shortkit.tix import *; lumen.init()
lat=np.linspace(90,-90,H,endpoint=False)-90/H; rng=np.random.default_rng(8)
wl=np.array([-90,-75,-68,-64,-60,-56,-53,-49,-46,-43,-40,-36.5,-33,-29.5,-27,-24,-19.5,-16,-12,-7,-3,0,3,7,10,14,17.5,20.5,23.7,27.5,31.5,35,39,42.5,45,48,52,56,60,66,72,90]); wu=np.array([0,5,12,-3,25,-2,28,2,34,0,32,-4,30,-18,25,30,-58,-15,40,140,90,75,90,110,30,0,-28,15,145,20,-28,22,-6,28,0,26,2,20,0,14,4,0])
u0=np.interp(lat,wl,wu).astype(np.float32); u0=cv2.GaussianBlur(u0[:,None],(1,0),0,sigmaX=.1,sigmaY=W/900).ravel() if False else np.convolve(np.pad(u0,8,'edge'),np.hanning(17)/np.hanning(17).sum(),'valid').astype(np.float32)
cl=np.array([-90,-70,-60,-54,-48,-43,-38,-33.5,-30,-27,-23,-20.5,-18,-14,-11,-7.5,-6,-2,0,3,6.5,8.5,12,16,18.5,20.5,23,25.5,28,31,35,39,43,48,54,62,72,90]); br=np.array([.42,.46,.52,.60,.50,.62,.52,.72,.55,.86,.92,.84,.42,.50,.36,.46,.84,.93,.84,.95,.90,.40,.30,.36,.44,.88,.94,.60,.44,.72,.80,.58,.70,.54,.60,.50,.45,.42]); rd=np.array([.25,.28,.30,.34,.40,.30,.42,.25,.45,.22,.18,.30,.70,.62,.82,.60,.26,.16,.22,.16,.26,.78,.92,.80,.66,.24,.12,.50,.62,.30,.24,.38,.28,.36,.30,.26,.22,.20])
b0=np.stack([np.interp(lat,cl,br),np.interp(lat,cl,rd)],-1).astype(np.float32)
V=[(-22.3,0,8.6,5.0,1.,2.6)]; V+=[(-33.2+rng.normal(0,.3),30+i*24+rng.normal(0,4),2.1,1.6,1.,.9) for i in range(9)]; V+=[(-40.7+rng.normal(0,.3),rng.uniform(-180,180),1.5,1.2,1.,.6) for i in range(12)]; V+=[(15.5,rng.uniform(-180,180),3.2,1.2,-1.,.6) for i in range(7)]; V+=[(rng.choice([-52,-57,-62,46,52,58,64])+rng.normal(0,1.5),rng.uniform(-180,180),rng.uniform(1.,2.4),rng.uniform(.9,1.7),rng.choice([1.,1.,-1.]),.6) for i in range(70)]
V=np.array(V,np.float32); V[:,4]*=np.where(V[:,0]<0,-1,1)  # 反气旋：南半球逆时针
u=ti.field(ti.f32,H); u.from_numpy(u0); base=ti.Vector.field(2,ti.f32,H); base.from_numpy(b0); a=ti.Vector.field(2,ti.f32,(H,W)); b=ti.Vector.field(2,ti.f32,(H,W)); vt=ti.field(ti.f32,V.shape); vt.from_numpy(V); shr=ti.field(ti.f32,H); shr.from_numpy(np.clip(np.abs(np.gradient(u0))*(H/1536)*1.0/1.6,0.30,1.3).astype(np.float32)); psi=ti.field(ti.f32,(H,W)); edge=ti.field(ti.f32,H); edge.from_numpy((np.exp(-((np.abs(lat)-7.5)/3.)**2)*.9+.55*np.exp(-((np.abs(lat)-18)/4.)**2)+.45*(np.abs(lat)>24)*(np.abs(lat)<70)).astype(np.float32))
@ti.kernel
def stream(T:ti.f32):
    for j,i in psi:
        la=90-(j+.5)*180/H; lo=(i+.5)*360/W-180; p=v3(ti.cos(la*.0174533)*ti.cos(lo*.0174533),ti.cos(la*.0174533)*ti.sin(lo*.0174533),ti.sin(la*.0174533)); A=shr[j]*(1.+.9*ss(35.,60.,ti.abs(la))); q=noise3(p*9.+v3(0,0,T),3)*3.4+noise3(p*21.+v3(0,0,T*1.7),4)*1.7+noise3(p*47.+v3(0,0,T*2.6),5)*.75; r=q*A*.55
        w=ti.exp(-((lo+22-0.)/17.)**2-((la+16.5)/4.)**2); r+=w*(noise3(p*26.+v3(0,0,T*2.),6)*3.6+noise3(p*55.+v3(0,0,T*3.),7)*1.6)   # 大红斑西北侧的湍流尾迹
        for k in range(vt.shape[0]):
            dy=(la-vt[k,0])/vt[k,3]; dx=lo-vt[k,1]; dx-=360*ti.floor(dx/360+.5); dx/=vt[k,2]
            if dx*dx+dy*dy<9: r+=vt[k,4]*vt[k,5]*vt[k,3]*1.25*ti.exp(-(dx*dx+dy*dy)*.9)
        psi[j,i]=r
@ti.func
def cub(f,x,y):
    i=ti.floor(x); j=ti.floor(y); fx=x-i; fy=y-j; I=ti.cast(i,ti.i32); J=ti.cast(j,ti.i32); wx=v4(-.5*fx+fx*fx-.5*fx**3,1-2.5*fx*fx+1.5*fx**3,.5*fx+2*fx*fx-1.5*fx**3,-.5*fx*fx+.5*fx**3); wy=v4(-.5*fy+fy*fy-.5*fy**3,1-2.5*fy*fy+1.5*fy**3,.5*fy+2*fy*fy-1.5*fy**3,-.5*fy*fy+.5*fy**3); r=v2(0.,0.)
    for q,p in ti.static(ti.ndrange(4,4)): r+=wx[p]*wy[q]*f[ti.max(ti.min(J+q-1,H-1),0),((I+p-1)%W+W)%W]
    return r
@ti.kernel
def step(dt:ti.f32,rel:ti.f32,T:ti.f32):
    for j,i in b:
        jm,jp=ti.max(j-1,0),ti.min(j+1,H-1); c=ti.max(ti.cos((90-(j+.5)*180/H)*.0174533),.12); k=W/3072.; un=(psi[jm,i]-psi[jp,i])*.5*k*W/360.*.85; vn=(psi[j,(i+1)%W]-psi[j,(i-1+W)%W])*.5*k*W/360.*.85/c; un=(u[j]*.012*k+un*-1.*1.)/c   # 像素/步
        la=90-(j+.5)*180/H; lo=(i+.5)*6.2831853/W; q=v3(ti.cos(la*.0174533)*ti.cos(lo),ti.cos(la*.0174533)*ti.sin(lo),ti.sin(la*.0174533)*1.6); m=edge[j]; g=j+(m*(1.5*noise3(q*7.+v3(0,0,T),21)+1.0*noise3(q*17.+v3(0,0,T),22)+.6*noise3(q*41.+v3(0,0,T),23))+m*m*.5*(ti.cos(lo*11+2.*noise3(q*2.,24))-.3))*H/180.; g=ti.max(ti.min(g,H-1.001),0.); jj=ti.cast(g,ti.i32); bs=base[jj]*(1-g+jj)+base[ti.min(jj+1,H-1)]*(g-jj)   # 带与区的边界本来就犬牙交错：把目标剖面沿纬向推来推去，再交给急流去拉丝
        x=i-(un)*dt; y=j+vn*dt; b[j,i]=cub(a,x,y)*(1-rel)+bs*rel
    for I in ti.grouped(a): a[I]=b[I]
@ti.kernel
def start():
    for j,i in a:
        la=90-(j+.5)*180/H; p=v2((i+.5)*360/W*.12,la*.45); a[j,i]=base[j]+v2(.11,.10)*noise2(p,1)+v2(.08,.06)*noise2(p*3.1,2)
@ti.kernel
def paint(T:ti.f32): # 持续注入细小的浓淡，保住对比
    for j,i in a:
        la=90-(j+.5)*180/H; lo=(i+.5)*360/W; p=v3(lo*.35,la*1.1,T); n=noise3(p*1.7,12); m=noise3(p*4.3,13); a[j,i]+=(v2(.012,.010)*noise3(p*.5,14)+v2(.007,.005)*n+v2(.003,.002)*m)*(.6+shr[j])
start()
N=int(os.environ.get('N','420'))
for q in range(N):
    if q%6==0: stream(q*.012)
    step(1.,.0028,q*.004)
    if q%4==0: paint(q*.03)
z=a.to_numpy(); z[...,0]=np.maximum(z[...,0],cv2.GaussianBlur(z[...,0],(0,0),W/260)-.24); z[...,0]=np.minimum(z[...,0],cv2.GaussianBlur(z[...,0],(0,0),W/260)+.26); la=lat[:,None];   # 卷曲处偶尔拉出的极暗、极亮细痕压回去
lo=(np.arange(W)+.5)/W*360-180; sm=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
e=np.sqrt((lo/7.6)**2+((la+22.3)/4.6)**2); g=sm((1.05-e)/.22)
from shortkit.noise import Tex,fbm   # 大红斑内部：沿旋涡拉长的丝缕，外圈深、中心浅
j0,j1=np.where(np.abs(lat+22.3)<8)[0][[0,-1]]; i0,i1=int((-14+180)/360*W),int((14+180)/360*W); sl=(slice(j0,j1),slice(i0,i1)); xx,yy=np.broadcast_to(lo/7.6,(H,W))[sl],np.broadcast_to((la+22.3)/4.6,(H,W))[sl]; ee=e[sl]; th=np.arctan2(yy,xx)+2.6*ee**1.5; Tt=Tex(512,8,4); f=fbm(Tt,ee*2.2+3+.35*np.cos(th),.35*np.sin(th)+ee*.2,2.2,5,.62)*.5+fbm(Tt,xx*.9+.3*np.cos(th*2),yy*.9+.3*np.sin(th*2),2.6,4,.55,i0=2)*.35
b_=.70+.10*f-.13*np.exp(-((ee-.78)/.16)**2)+.06*np.exp(-(ee/.35)**2); r_=.98+.10*f+.16*np.exp(-((ee-.70)/.22)**2); G_=g[sl]*.93; z[sl+(0,)]=z[sl+(0,)]*(1-G_)+b_*G_; z[sl+(1,)]=z[sl+(1,)]*(1-G_)+r_*G_; ring=np.exp(-((e-1.22)/.15)**2); z[...,0]+=.14*ring; z[...,1]-=.10*ring
for v in V[1:]:
    d=(lo-v[1]+180)%360-180; e2=np.sqrt((d/v[2])**2+((la-v[0])/v[3])**2); g=sm((1.-e2)/.5)*(.55 if v[4]*np.sign(v[0])>0 else -.35)*min(v[5]/.9,1); z[...,0]+=g*.32; z[...,1]-=np.abs(g)*.22
# 赤道区北缘的蓝灰热斑，和从那里斜着甩进赤道区的一缕缕暗羽；赤道上再有一条断续的淡灰带
Tw=Tex(1024,8,31); J=np.where(np.abs(la[:,0])<13)[0]; J=slice(J[0],J[-1]+1); Lx,Ly=np.broadcast_to(lo,(H,W))[J],np.broadcast_to(la,(H,W))[J]; wx=fbm(Tw,Lx/360*32,Ly*.30,1.,4,.42); wy=fbm(Tw,Lx/360*32+.37,Ly*.30+.61,1.,4,.42); X_=Lx+wx*1.5; Y_=Ly+wy*.45; dk=np.zeros(Lx.shape,np.float32); hot=np.zeros(Lx.shape,np.float32)
for i in range(12):
    c=-180+30*i+rng.normal(0,5.); g=rng.uniform(.45,1.); sw=rng.uniform(2.2,3.4); dy=np.clip(8.2-Y_,0,None); xc=c-sw*dy**1.12+rng.uniform(-1,1); d=(X_-xc+180)%360-180; w=.9+.42*dy; dk+=g*np.exp(-(d/w)**2)*sm((8.6-Y_)/1.6)*np.exp(-(dy/rng.uniform(4.,7.5))**2); e_=((X_-c+180)%360-180)/rng.uniform(4.5,7.); hot+=g*np.exp(-e_**2-((Y_-7.6)/.95)**2)
eb=np.exp(-((Y_+.6)/1.1)**2)*np.clip(.35+1.6*wx,0,1)*.45; w0=np.clip((z[J,:,0]-.34)/.4,0,1); z[J,:,0]-=(np.minimum(dk,1.2)*.33+hot*.24+eb*.17)*w0; z[J,:,1]-=hot*.45*w0-eb*.10
B,Rr=np.clip(z[...,0],.06,1.15)[...,None],np.clip(z[...,1],0,1.35)[...,None]; pol=sm((np.abs(la)-44)/22)[...,None]*np.ones((1,W,1))
c=np.array([.92,.87,.78])*(1-Rr)+np.array([.78,.46,.25])*Rr; c=c*(1-pol*.55)+np.array([.62,.66,.68])*pol*.55; a_=np.clip(B**1.35*c,0,1); np.save(O,(np.sqrt(a_)*255).astype(np.uint8)); print('木星',a_.shape,a_.mean((0,1)))
