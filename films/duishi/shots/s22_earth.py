"""第 22 段 地球：2027-04-14 22:54 日本时间，从父岛天顶方向看整个半球。北在上，月光从西边照来，北极圈内已是白昼。
陆地颜色用 NASA Blue Marble，地形用晕渲图（随 basemap-data 安装），城市灯光用 NASA Black Marble 2016 真实夜景（放在 data/，取法见 docs/data.md）；云由球面流场卷出，不代表当天真实天气。
用法 python s22_earth.py 输出.exr 宽 高 [画面宽/地球直径]"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, cv2, importlib.util; from shortkit import lumen; from shortkit.noise import *
OUT,W0,H0=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); FW=float(sys.argv[4]) if len(sys.argv)>4 else 1.90; e=lambda k,v:float(os.environ.get(k,v)); SS=int(e('SS','2')); W,H=W0*SS,H0*SS; px=2*FW/W; T=Tex(1024,8,8); rng=np.random.default_rng(6); C=lambda *a:np.array(a,np.float32); K=W/1920
B=lambda a,s:cv2.GaussianBlur(np.asarray(a,np.float32),(0,0),max(s*K,.3)); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); rad=np.radians
def vec(lat,lon): lat,lon=rad(lat),rad(lon); return np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
c0=vec(27.05,142.15); east=vec(0,142.15+90); north=np.cross(c0,east)
def toward(az,alt): return np.cos(rad(alt))*(np.sin(rad(az))*east+np.cos(rad(az))*north)+np.sin(rad(alt))*c0
sun=vec(9.45,180-15*(13+54/60)); moon=toward(280,27)
x=(np.arange(W)+.5)*px-FW+e('CX','0'); y=H/2*px-(np.arange(H)+.5)*px+e('CY','0'); X,Y=np.meshgrid(x,y); r2=X*X+Y*Y; on=r2<1; zc=np.sqrt(np.clip(1-r2,0,1)); P=(X[...,None]*east+Y[...,None]*north+zc[...,None]*c0); lat=np.arcsin(np.clip(P[...,2],-1,1)); lon=np.arctan2(P[...,1],P[...,0])
base=list(importlib.util.find_spec('mpl_toolkits.basemap_data').submodule_search_locations)[0]
def eq(a,la,lo): h,w=a.shape[:2]; return cv2.remap(a,(((lo/(2*np.pi)+.5)%1)*w-.5).astype(np.float32),((.5-la/np.pi)*h-.5).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
bm=cv2.imread(base+'/bmng.jpg')[...,::-1].astype(np.float32)/255; bm=bm**2.2; tp=cv2.imread(base+'/shadedrelief.jpg',0).astype(np.float32)/255
S=eq(bm,lat,lon); seaE=(((bm[...,2]>bm[...,0]*1.35)&(bm.sum(-1)<.16))|((bm[...,2]>bm[...,0]*1.6)&(bm[...,2]>bm[...,1]*.92))).astype(np.float32); sea=np.clip(eq(cv2.GaussianBlur(seaE,(0,0),.7),lat,lon),0,1); re=eq(tp,lat,lon)
# 四月的北冰洋海冰：底图里的冰是一块直边的补丁，这里按纬度加噪声重画边缘和冰缝
_a,_b=P@east*3+5,P@north*3+7; _q=np.degrees(lat)-(71.5+2.6*fbm(T,P[...,0],P[...,1],2.2,5,.6,i0=2)); icy=(S.min(-1)>.30)&(np.degrees(lat)>64); wat=np.clip(np.maximum(sea,icy),0,1)*(lat>rad(62)); ice=sm(_q/1.6+.5)*(1-.75*np.clip(ridged(T,P[...,0],P[...,1],9.,4,.6,i0=5)-.62,0,1)*2.2*sm((78-_q-71)/4)); wat=B(wat,1.); S=S*(1-wat[...,None])+wat[...,None]*(ice[...,None]*C(.62,.68,.74)+(1-ice[...,None])*C(.004,.012,.030)); sea=np.clip(sea*(1-wat)+wat*(1-ice),0,1)
# ---------- 云：在球面上把噪声沿急流和气旋倒着平流，拉出丝缕与涡旋 ----------
def flow(Q):
    la=np.arcsin(np.clip(Q[...,2],-1,1)); d=np.degrees(la); ze=np.stack([-Q[...,1],Q[...,0],0*la],-1); u=.55*np.exp(-((np.abs(d)-42)/13)**2)-.22*np.exp(-(d/14)**2); V=ze*u[...,None]
    for (a,o,s,g) in CYC: c=vec(a,o); w=np.clip(Q@c,-1,1); q=np.exp(-(1-w)/(s*s)); V+=np.cross(c,Q)*(g*q/s)[...,None]
    return V
CYC=[(44,160,.13,1.05),(52,118,.12,.75),(38,190,.15,.95),(57,178,.10,.8),(33,129,.07,.55),(9,137,.085,1.15),(-38,120,.13,-1.),(-45,165,.14,-1.),(-12,150,.06,-.7),(63,140,.10,.7),(24,170,.16,-.45)]
st=2; Q=P[::st,::st].copy(); m_=on[::st,::st]; Q0=Q.copy()
for _ in range(16): Q=Q-flow(Q)*.036; Q/=np.linalg.norm(Q,axis=-1,keepdims=True)+1e-9
def n3(Q,f,o,i,g=.55): a,b,c=Q[...,0],Q[...,1],Q[...,2]; w=np.abs(Q)**3; w/=w.sum(-1,keepdims=True)+1e-9; return fbm(T,b,c,f,o,g,i0=i)*w[...,0]+fbm(T,a+3,c,f,o,g,i0=i+1)*w[...,1]+fbm(T,a,b+5,f,o,g,i0=i+2)*w[...,2]
d0=np.degrees(np.arcsin(np.clip(Q0[...,2],-1,1))); cov=.62*np.exp(-((d0-6)/7)**2)+.80*np.exp(-((np.abs(d0)-50)/15)**2)-.55*np.exp(-((np.abs(d0)-23)/9)**2)+.10
wrp=Q+.10*np.stack([n3(Q,1.6,3,0),n3(Q,1.6,3,3),n3(Q,1.6,3,5)],-1); big=n3(wrp,1.7,5,1,.6); fin=n3(Q+.03*np.stack([n3(Q0,7.,3,1),n3(Q0,7.,3,4),n3(Q0,7.,3,6)],-1),7.,7,2,.68); cu=n3(Q0+.02*np.stack([n3(Q0,8.,2,1)]*3,-1),26.,5,4,.6); den=cov+.75*big+.55*fin
for (a,o,s,g) in CYC: w=np.clip(Q0@vec(a,o),-1,1); a_=np.arccos(w)/s; den+=.75*np.exp(-(a_/1.1)**2)-1.3*np.exp(-(a_/.10)**2)*(s<.1)
for a,o,s,g in [(35.6,137.6,.060,1.5),(39.8,141.0,.050,1.1),(33.,131.,.05,.8)]: den-=g*np.exp(-(np.arccos(np.clip(Q0@vec(a,o),-1,1))/s)**2)   # 春季移动性高压停在日本上空，列岛大部分晴朗
ci=n3(Q+.05*np.stack([fin,big,fin],-1),13.,5,1,.62); clo=np.clip((den-.30)/2.0,0,1)**.85*np.clip(.80+.13*cu+.17*ci,.12,1.25)+.40*sm((cu-.35+.5*cov+.2*big)/1.3)*sm((den+.75)/1.1)+.16*sm((den+.25)/1.2)*np.clip(.5+.6*ci,0,1); clo=cv2.resize(np.clip(clo,0,1).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC); clo=np.clip(clo,0,1)*on
cg=B(clo,1.)
gy,gx=np.gradient(cg*.9+0*re,-1.,1.); gyr,gxr=np.gradient(B(re,.8),-1.,1.)
def relief(L): lx,ly=L@east,L@north; q=np.hypot(lx,ly)+1e-6; return np.clip(-(gx*lx+gy*ly)/q*2.6,-1,1),np.clip((-(gxr*lx+gyr*ly)/q)*4,-1,1)
# ---------- 光照：太阳与月亮 ----------
muS,muM=P@sun,P@moon; cs,ls=relief(sun); cm,lm=relief(moon)
def tw(mu): return sm((mu+.02)/.30)
red=np.exp(-C(.045,.115,.27)*(1/(np.clip(mu:=muS,0,1)+.055))[...,None]*.62)  # 掠射的阳光变红
land=S*C(1.15,1.10,1.0)*1.9+C(.004,.005,.006); oce=C(.012,.050,.105)+S*C(.55,.55,.22)/(1+5*S.sum(-1,keepdims=True))   # 浅海只比深海略亮，不留硬边
alb=land*(1-sea[...,None])+oce*sea[...,None]; ca=C(.92,.94,.98)
cshS=B(cv2.warpAffine(cg,np.float32([[1,0,-(sun@east)*3*K],[0,1,(sun@north)*3*K]]),(W,H)),1.2)
def shade(mu,c_,l_,tint): a=(alb*(1+.9*l_*(1-sea))[...,None])*(np.clip(mu,0,1)*1.)[...,None]*(1-.55*cshS)[...,None]; b=ca*(np.clip(mu,0,1)**.75*(.82+.80*c_))[...,None]; o=np.clip(clo*1.05,0,1)[...,None]; return (a*(1-o)+b*o)*tint
day=shade(muS,cs,ls,red*C(1.25,1.16,1.05))*e('SUN','1.35'); night=shade(muM,cm,lm,C(.60,.80,1.10))*e('MOON','.155'); amb=(alb*.9*(1-clo[...,None])+ca*clo[...,None]*.5)*C(.10,.17,.30)*e('AMB','.08')*on[...,None]
hv=moon+c0; hv/=np.linalg.norm(hv); sp=np.clip(P@hv,0,1); rough=np.exp((sp-1)/.22)*.010; night+=(rough*sea*(1-clo)**1.5)[...,None]*C(.55,.76,1.)*e('MGL','1.')   # 月光照在有风浪的海面上：不成镜面亮斑，只剩一层极淡、极宽的泛光; hs=sun+c0; hs/=np.linalg.norm(hs); day+=(np.exp((np.clip(P@hs,0,1)-1)/.03)*sea*(1-clo))[...,None]*C(1.,.8,.55)*.5*(muS>0)[...,None]
rgb=(day+night+amb)*on[...,None]
# ---------- 城市灯光：NASA Black Marble 2016（VIIRS 昼夜波段）的真实夜景 ----------
PL={'父岛':(27.05,142.15),'东京':(35.68,139.69),'北京':(39.9,116.4),'加尔各答':(22.6,88.4),'德里':(28.6,77.2),'孟买':(19.1,72.9),'悉尼':(-33.9,151.2),'北极点':(89.9,0.)}; print('太阳高度角',{k:round(float(np.degrees(np.arcsin(vec(*v)@sun))),1) for k,v in PL.items()})
DATA=os.environ.get('SHORTS_DATA',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
def night_lights(km): # km: 每个像素覆盖的公里数，先按它预滤波，缩小时才不会闪烁
    for nm in ('BlackMarble_2016_3km_gray_geo.tif','BlackMarble_2016_3km_gray.jpg','BlackMarble_2016_01deg_gray_geo.tif','BlackMarble_2016_01deg_gray.jpg'):
        f=os.path.join(DATA,nm)
        if os.path.exists(f): break
    else: sys.exit('缺少夜景数据：请把 NASA 的 BlackMarble_2016_3km_gray.jpg 放进 '+os.path.abspath(DATA)+'，下载页见 docs/data.md')
    a=cv2.imread(f,cv2.IMREAD_UNCHANGED); a=a[...,:3].max(-1) if a.ndim==3 else a; print('夜景数据',nm,a.shape); a=a.astype(np.float32)/np.iinfo(a.dtype).max; a=np.clip((a-.016)/.984,0,1)**e('NGAM','1.5')   # 去掉压缩底噪；指数越小，公路和村镇的暗光越明显
    k=km/(40075./a.shape[1]); return cv2.GaussianBlur(a,(0,0),.42*k) if k>.8 else a
LI=np.clip(eq(night_lights(px*6371),lat,lon),0,1)*on
sunalt=np.degrees(np.arcsin(np.clip(muS,-1,1))); nt=sm((-6.-sunalt)/12.); LI=LI*nt      # 民用暮光结束（太阳在地平线下 6 度）才开始亮，越过航海暮光，到天文暮光结束（18 度）全亮，其余严格为零
Td=np.exp(-(clo/.20)**1.35); under=LI*(1-Td)                                           # 云越厚，直射光点透得越少，剩下的在云里散开
haze=(B(under,3.2)*.55+B(under,8.)*.35)*np.clip(clo*1.5,0,1)*.42+B(LI*Td,5.)*.045      # 云底透出的暖光，加上晴空里很淡的大气散射
warmth=np.clip(LI*3.,0,1)[...,None]; tc=lambda v,k:k*(1-np.exp(-v/k)); cty=tc(LI*Td*e('LGAIN','9'),6.)[...,None]*(C(1.,.62,.30)*(1-warmth)+C(1.,.80,.56)*warmth)+tc(haze*e('LGAIN','9'),1.6)[...,None]*C(1.,.56,.26); cty*=nt[...,None]; rgb+=cty*e('CITY','.30')
print('太阳高于 -6 度处的灯光最大值',float(cty[(sunalt>-6)&on].max()),'夜间区灯光最大值',float(cty[(sunalt<-18)&on].max()))
# ---------- 雷暴 ----------
for (a_,o_) in ((8,136),(5,148),(-4,141),(24,114),(3,118),(-9,128)):
    v=vec(a_+rng.normal(0,1.2),o_+rng.normal(0,1.2)); u=np.hypot(X-v@east,Y-v@north); rgb+=(np.exp(-(u/.011)**2)*1.1+np.exp(-u/.018)*.30)[...,None]*C(.62,.74,1.)*(clo*.9+.1)[...,None]*rng.uniform(.3,.8)
# ---------- 大气：瑞利散射、晨昏线、气辉与极光 ----------
rr=np.sqrt(r2); h_=(rr-1)*6371
slant=np.where(on,1/(zc+.045),0)/22.; airD=sm((muS+.10)/.35); hz=np.exp(-np.clip(h_,0,900)/11.)*(~on)+on*(np.clip(slant,0,1)**1.05)
Pn=P/np.maximum(np.linalg.norm(P,axis=-1,keepdims=True),1e-6); mS=Pn@sun; mM=Pn@moon; dayl=sm((mS+.13)/.36); mo_=sm((mM+.1)/.5)
blue=C(.20,.46,1.05)*dayl[...,None]*1.15; dusk=np.exp(-((mS+.035)/.055)**2)[...,None]*C(1.15,.46,.18)*.55+np.exp(-((mS+.13)/.07)**2)[...,None]*C(.20,.22,.62)*.35
rgb+=hz[...,None]*(blue+dusk*np.where(on,.10+.90*sm((rr-.93)/.07),1)[...,None])*e('AIR','1.0')+(on*(.040+.16*np.clip(slant,0,1)))[...,None]*(blue*.9+dusk*.18)+hz[...,None]*C(.055,.13,.28)*(.25+mo_)[...,None]*.8
nig=1-sm((mS+.18)/.25); wav=.80+.35*T(np.arctan2(Y,X)*3.2,rr*0+1.,1.4,3); shell=lambda h0,w: (lambda b:np.where(rr<1+h0,1/np.sqrt(np.maximum((1+h0)**2-r2,(w*1.)**2)),0)*w)(0)
ag=np.exp(-np.abs(h_-92)/9.)*.85+np.where(h_<92,.16*np.exp(-np.clip(92-h_,0,2000)/260.)*(rr>.93),0); ar=np.exp(-((h_-255)/70)**2)*.16
rgb+=(ag*nig*wav)[...,None]*C(.34,.86,.42)*e('GLOWG','.15')+(ar*nig)[...,None]*C(.80,.20,.16)*.16
mp=vec(80.7,-72.7); ml=np.degrees(np.arcsin(np.clip(Pn@mp,-1,1))); lon=(lon-rad(142)+np.pi)%(2*np.pi)-np.pi; oval=np.exp(-((ml-(67.5+.8*T(lon*2.2,lat*0,1.2,2)))/1.25)**2)*(.45+.75*np.clip(ridged(T,lon*7,lat*2.5,1.4,4,.6,i0=2),0,1)**1.6); rgb+=(oval*nig*on)[...,None]*(C(.12,.95,.42)+C(.35,.05,.30)*np.clip((ml-68.4)/2,0,1)[...,None])*e('AUR','.34')
# ---------- 背景：南银极方向的恒星与星系 ----------
N=int(5200*(FW/1.9)**0); sx,sy=rng.integers(0,W,N),rng.integers(0,H,N); sb=np.zeros((H,W,3),np.float32); t=rng.random(N)[:,None]; np.add.at(sb,(sy,sx),((C(1.15,.85,.60)*(1-t)+C(.70,.88,1.25)*t)*np.minimum(rng.pareto(1.25,N)*.16+.05,14)[:,None]).astype(np.float32)); sb=(cv2.GaussianBlur(sb,(0,0),.55*K)*1.1+cv2.GaussianBlur(sb,(0,0),1.5*K)*.7)*K*K; rgb+=sb*np.where(h_>30,1,0)[...,None]*e('STAR','.9')+C(.0016,.0021,.0040)
out=cv2.resize(rgb.astype(np.float32),(W0,H0),interpolation=cv2.INTER_AREA); b=np.minimum(out,4); out=out+cv2.GaussianBlur(b,(0,0),W0*.008)*.07+cv2.GaussianBlur(b,(0,0),W0*.04)*.05; lumen.write_exr(OUT,out); print('ok',np.percentile(out,[50,90,99]))
