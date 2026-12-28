"""父岛：画面宽 600 米到 2 万米。地形是真实高程，月亮在西边 27 度高，浪在岸礁外碎成白线，二见湾边亮着几点灯。鲸在岛的西南方约 5 公里，始终在画面中心。
Isles 是一组可复用的着色函数，海的纹理一段也用它画小笠原群岛。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, tix; from shortkit.tix import v2, v3, v4, sat, ss, mix, noise2, fbm2, fbm2l, ridge2, worley2, tex2c
import nightsea, pelagic, whale_motion as wm
LOOK={'island':[[0,{'ev':.65,'contrast':1.15,'sat':1.}],[9.3,{'ev':.95,'contrast':1.14,'sat':1.}]]}
SIMS={'isles':{'script':'sims/isles.py','args':['{cache}/chichijima_dem.npz','{cache}/isles.npz'],'makes':'isles.npz','needs':['chichijima_dem']},'chichijima_dem':{'script':'tools/fetch_terrain.py','args':[],'makes':'chichijima_dem.npz'},'whale_wake':{'script':'sims/whale_wake.py','args':['{cache}/whale_wake.npz'],'makes':'whale_wake.npz','deps':['shots/stills/s16_whales.py','shots/2_whale/humpback.py','shots/2_whale/whale_motion.py']}}
C=lens.C
# 岸边的灯：二见港和大村的街灯、码头，扇浦、小曲、奥村各几盏（相对鲸的位置，米）
def lamps():
    r=np.random.default_rng(3); o=[]; f=lambda la,lo:((lo-142.15)*111320*np.cos(np.radians(27.05)),(la-27.05)*110850)
    for la,lo,n,s in ((27.0945,142.1915,95,190),(27.0925,142.1960,30,120),(27.0965,142.2010,26,110),(27.0760,142.2130,16,120),(27.0800,142.2060,12,90),(27.0905,142.1880,7,60)):
        x,y=f(la,lo); o+=[(x+r.normal(0,s),y+r.normal(0,s*.7),min(r.pareto(1.8)*.6+.35,5),r.random()) for _ in range(n)]
    return np.array(o,np.float32)
@ti.data_oriented
class Isles:
    def isles_setup(s,cache,near=True):
        z=np.load(cache/'isles.npz'); s.N1=tix.field(z['near'],True) if near else None; s.N2=tix.field(z['near2'],True) if near else None; s.G1=tuple(float(v) for v in z['near_g']); s.f1=tix.field(cv2.resize(z['far'],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),True); s.f2=tix.field(cv2.resize(z['far2'],None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),True); s.G2=tuple(float(v) for v in z['far_g'])
    @ti.func
    def isle_maps(s,x,y): # 近处用 8.5 米的地形，16 公里外换成 136 米的
        a=v4(9999.,0.,.45,1.); b=v4(0.,0.,0.,4000.); u=(x-s.G1[0])/(s.G1[2]*3840); v=(s.G1[1]-y)/(s.G1[2]*3840)
        if u>.001 and u<.999 and v>.001 and v<.999: a=tex2c(s.N1,u,v); b=tex2c(s.N2,u,v)
        else:
            u=(x-s.G2[0])/(s.G2[2]*5120); v=(s.G2[1]-y)/(s.G2[2]*5120)
            if u>0 and u<1 and v>0 and v<1: a=tex2c(s.f1,u,v); b=tex2c(s.f2,u,v)
        return a,b
    @ti.func
    def isle(s,x,y,px,t):
        """返回 陆地颜色(rgb)与覆盖率，以及 (碎浪, 浅水, 涌浪遮蔽, 到岸距离)"""
        a,b=s.isle_maps(x,y); D=a[0]; q=v2(x,y); land=v4(0.,0.,0.,0.); sea=v4(0.,0.,b[1],D)
        if D<2500.:
            D+=9.*fbm2l(q/46.,81,px/46.,4)*ss(400.,0.,ti.abs(D))+2.5*noise2(q/9.,85)*ss(5.,1.5,px)
            ex=b[0]
            if D<0.:
                h=a[1]; sl=b[2]; can=worley2(q/11.+.3*v2(noise2(q/23.,1),noise2(q/23.,2)),91)[0]; w_=ss(9.,2.5,px); m=fbm2l(q/160.,83,px/160.,6); g2=fbm2l(q/640.,88,px/640.,5); forest=v3(.0125,.0225,.0150)*(1+.45*m)+v3(.010,.010,.003)*ss(-.1,.5,g2); rock=v3(.120,.108,.092)*(1+.35*m); sand=v3(.30,.285,.25)
                cl=ss(.55,1.05,sl+.18*m)*ss(-260.,-25.,D); be=ss(.16,.05,sl)*ss(-42.,-8.,D)*ss(16.,6.,h); c=mix(mix(forest,rock,cl),sand,be); lam=a[2]*(1+.30*m); lam*=mix(1.,.55+.75*sat(1-can[0]*1.15)+.25*(can[2]-.5),w_*(1-cl)*(1-be)); c=c*(lam*v3(1.45,1.45,1.42)*2.0+v3(.26,.52,1.0)*.50*a[3]*(.8+.3*m)); land=v4(c[0],c[1],c[2],ss(1.,-6.,D-px*.2))
            # 碎浪：涌浪从外海一道道靠近，在礁盘边缘和岸线上碎开
            if D>-14.:
                al=fbm2l(q/210.,95,px/210.,4); br=60+75*sat(.5+al)+40*(1-ex); lam_=26+.32*ti.min(D,400.); ph=D/lam_+t*.105+1.1*al+.35*noise2(q/70.,96); cr=ph-ti.floor(ph); li=ti.exp(-((cr-.5)/(.10+.12*ss(40.,0.,D)))**2); fine=.45+.9*sat(.5+fbm2l(q/15.,97,px/15.,5,.65)); env=ss(-10.,2.,D)*ss(br*1.6,br*.5,D)*(.10+1.05*ex*ex)*ss(-.55,.25,al+.5*noise2(q/330.+t*.004,98)); wash=ss(-12.,0.,D)*ss(34.,6.,D)*(.35+.65*ex); sea[0]=sat((li*env*1.15+wash*(.55+.45*ti.sin(t*.66+al*9)))*fine)
                sea[1]=ss(460.,20.,D+90*al)*(.35+.65*sat(.55+fbm2l(q/85.,99,px/85.,5)))
        return land,sea
@ti.data_oriented
class Island(nightsea.NightSea,Isles):
    PATCH=.36
    def extra(s): # 村落的灯：第 5 秒亮起第一盏，隔 0.55、1.2 秒再各亮一盏，随后整个湾边陆续亮起；与配乐对拍
        s.isles_setup(s.ctx.cache); s.lm=lamps(); r=np.random.default_rng(4); s.on=7.7+1.4*r.random(len(s.lm))**1.3; s.first=np.zeros(len(s.lm),bool)
        for a,b,t0 in ((151,167,6.2),(167,179,6.9),(0,95,7.5)): i=a+int(np.argmax(s.lm[a:b,2])); s.on[i]=t0; s.first[i]=True
    @ti.kernel
    def sea(s,px:ti.f32,ox:ti.f32,oy:ti.f32,sub:ti.f32,t:ti.f32,plk:ti.f32,gain:ti.f32):
        for y,x in s.img:
            a=v3(0.,0.,0.); p=px/s.SS
            for sy in range(s.SS):
                for sx in range(s.SS):
                    u=x+(sx+.5)/s.SS; v=y+(sy+.5)/s.SS; X=u*px-px*s.W/2; Y=px*s.H/2-v*px; L,S=s.isle(X,Y,p,t); far=1-.85*ss(.05,.6,S[2]); c=s.water(X+ox,Y+oy,p,sub*(1-.6*S[2]),t,plk*(1-L[3]),far,u/s.W,v/s.H)*gain
                    # 涌浪绕过岛屿：靠近岸时波峰逐渐与岸线平行
                    if S[3]<900.: ph=S[3]/(80+.05*S[3])*6.283+t*.66+2.2*fbm2(v2(X,Y)/520.,77,2); c*=1+.11*ti.cos(ph)*ss(900.,150.,S[3])*ss(30.,8.,p)*ss(.45,.05,S[2])*ss(-.2,.35,noise2(v2(X,Y)/420.,78))
                    c=mix(c,v3(.018,.155,.175)*gain,S[1]*.72); c+=v3(.62,.72,.80)*S[0]*.62; c=mix(c,v3(L[0],L[1],L[2]),L[3]); a+=c
            s.img[y,x]=a/(s.SS*s.SS)
    def frame(s,t,w):
        px=w/s.W; W,H=s.W,s.H; m=s.ctx.film.key['migration']['seconds']; tau=1.6*(m+t)+6.4*float(np.where(t<1,0,np.where(t<3,(t-1)**2/4,t-2)))      # 与上一段套合的时候浪同速，随后才加快
        sub=s.bands(tau,px/s.SS); lw=np.log(w); gain=float(1-.45*lens.sm(np.log(900.),np.log(1.8e4),lw)); plk=float(1-lens.sm(np.log(1200.),np.log(9e3),lw)); T=s.T0+m+t; o=pelagic.off(T)-pelagic.off(wm.tref(s.ctx.film))
        A=s.lights(m+t,T,tau,w,o,plk,1.); s.sea(px,float(o[0]),float(o[1]),sub,tau,plk,gain); out=s.img.to_numpy(); q=T-max(t,0)+float(np.clip(t,0,3)-np.clip(t,0,3)**3/9*(1-np.clip(t,0,3)/6))      # 母子的动作在头三秒里慢慢停住：那时鲸只剩几个像素，之后就用同一张
        if s.sprite is None or abs(s.sprite[0]-q)>1e-4: s.sprite=(q,s.whales(q))
        out=s.paste(out,s.sprite[1],w,gain); out=out*(1-A[...,3:])+A[...,:3]*gain
        x,y=s.lm[:,0]/px+W/2,H/2-s.lm[:,1]/px; k=(x>-20)&(x<W+20)&(y>-20)&(y<H+20)&(t>=s.on-1e-4)
        if k.any(): # 灯：钠灯橙、荧光灯微绿，灯前地面映出一小片暖光。光斑至少 0.6 像素，低清预览时再细就会落进像素缝里，一闪一闪
            c=s.lm[k,3:4]; c=C(1.,.62,.28)*(c<.6)+C(1.,.88,.66)*((c>=.6)&(c<.88))+C(.74,1.,.86)*(c>=.88); A=s.lm[k,2:3]*np.minimum((9./px)**.9,7.)*3.2*(1+s.first[k]*(1.2+4.*np.exp(-np.maximum(t-s.on[k],0)/.9)))[:,None]; o=np.zeros_like(out); lens.stars(o,x[k],y[k],c*A,max(.6*max(s.K,1.),1.6/px)); out+=o+lens.blur(o,14/px)*.55+lens.blur(o,45/px)*.35
        b=np.minimum(out,5); return (out+lens.blur(b,W*.006)*.06+lens.blur(b,W*.03)*.05).astype(np.float32)
make=Island
