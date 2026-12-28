"""我们周围两亿多秒差距内真实存在的大结构：星系团、连着它们的纤维、宇宙长城和几个空洞的位置，供 nbody.py 当作初始条件里的约束。
位置来自各星系团的赤经、赤纬和红移，换成片中的坐标：太阳在原点，镜头从北银极方向往下看，x 向右、y 向上、z 朝镜头，单位 Mpc（共动，与 nbody.py 同一组宇宙学参数）。
这张表只定下“哪里密、哪里空”，其余的细节仍由随机涨落和引力自己长出来，所以画面是受约束的模拟，不是逐个星系的巡天图。
运行 python nearby.py 会把受约束的初始条件校准几轮：先低分辨率演化一遍，看每个星系团实际落在哪里，再把初始位置反着挪过去；结果写进 nearby_start.json。"""
import json,subprocess,sys,os; from pathlib import Path; import numpy as np
HERE=Path(__file__).resolve().parent; BOX=500.; MID=np.array([0.,-20.,85.])      # 盒子边长；盒子中心在片中坐标里的位置，这样连牧夫座空洞的远侧也装得下
_g=np.linspace(0,.2,20001); _e=1/np.sqrt(.3111*(1+_g)**3+.6889); _d=np.r_[0,np.cumsum((_e[1:]+_e[:-1])/2)]*_g[1]*299792.458/67.66
def film(ra,dec,z=None,d=None):
    """赤道坐标（度）加红移或距离（Mpc）→ 片中坐标"""
    ra,dec,ag,dg,ln=np.radians([ra,dec,192.85948,27.12825,122.93192]); d=np.interp(z,_g,_d) if d is None else d
    b=np.arcsin(np.sin(dec)*np.sin(dg)+np.cos(dec)*np.cos(dg)*np.cos(ra-ag)); l=ln-np.arctan2(np.cos(dec)*np.sin(ra-ag),np.sin(dec)*np.cos(dg)-np.cos(dec)*np.sin(dg)*np.cos(ra-ag))
    a=l-np.radians(32.89); return np.array([d*np.cos(b)*np.cos(a),d*np.cos(b)*np.sin(a),d*np.sin(b)])
# 名称：赤经、赤纬、红移（负数表示直接给距离，Mpc）、富度（1 为室女座一级，3 为后发座一级）
C={'virgo':(187.706,12.391,-16.5,1.),'fornax':(54.62,-35.45,-19.,.35),'centaurus':(192.2,-41.31,.0114,1.1),'hydra':(159.18,-27.53,.0126,1.1),'antlia':(157.5,-35.3,.0093,.5),'norma':(243.59,-60.87,.0157,2.2),'a3565':(204.2,-33.97,.0123,.6),'a3574':(207.3,-30.3,.0160,.8),'pavo':(304.6,-70.86,.0133,.8),'a3581':(211.87,-27.02,.0230,.8),'a3656':(300.1,-38.5,.0190,.7),
 'perseus':(49.95,41.51,.0179,2.6),'awm7':(43.63,41.58,.0172,1.2),'a347':(36.45,41.87,.0184,.8),'a262':(28.19,36.15,.0163,1.),'n507':(20.92,33.26,.0165,.8),'n383':(16.85,32.41,.0170,.7),'pegasus':(350.13,8.2,.0142,.6),'a194':(21.44,-1.4,.0180,.7),'cancer':(125.3,21.,.0161,.6),'a569':(107.29,48.62,.0201,.7),'a400':(44.42,6.01,.0244,.8),'a539':(79.15,6.44,.0284,1.),'a2634':(354.62,27.03,.0314,1.4),'a2666':(357.75,27.15,.0268,.7),'a496':(68.4,-13.25,.0329,1.6),'oph':(258.11,-23.36,.0280,2.4),'a2877':(17.5,-45.9,.0247,1.),'a4038':(356.9,-28.1,.0300,1.),
 'coma':(194.953,27.981,-100.,3.2),'a1367':(176.12,19.84,.0220,2.),'a779':(139.95,33.77,.0225,1.),'mkw4':(181.1,1.9,.0200,.7),'a1185':(167.7,28.68,.0325,1.),'a1228':(170.4,34.3,.0352,.9),'a1314':(173.7,49.07,.0335,1.),'a634':(123.6,58.,.0270,.7),'a576':(110.35,55.74,.0389,1.3),'a2162':(243.1,29.5,.0322,.8),'a2197':(247.04,40.9,.0308,1.4),'a2199':(247.15,39.55,.0302,2.2),'a2147':(240.57,15.9,.0350,2.2),'a2151':(241.31,17.75,.0366,2.),'a2152':(241.34,16.45,.0410,1.3),'a2052':(229.19,7.02,.0355,1.6),'a2063':(230.76,8.64,.0349,1.4),'mkw8':(220.2,3.5,.0270,.8),'a1983':(223.2,16.7,.0436,1.),
 'a3558':(202.,-31.5,.0480,3.4),'a3562':(203.4,-31.67,.0490,2.),'a3556':(201.,-31.67,.0479,1.6),'a3528':(193.6,-29.,.0530,1.8),'a3571':(206.87,-32.86,.0391,2.6),'a1736':(201.7,-27.1,.0458,1.8),'a3532':(194.3,-30.37,.0554,1.4)}
# 沿着这些次序，星系连成纤维。宇宙长城的脊线就是 A779 → A1367 → 后发座 → A2199 → 武仙座团
RIDGE=[(1.05,'a779 a1185 a1367 coma a2162 a2199 a2197'),(1.05,'a2199 a2162 a2151 a2147 a2063 a2052'),(.8,'a634 a779'),(.7,'mkw4 a1367'),(.8,'coma a1228 a1314'),(.7,'mkw8 a2052'),(.7,'a634 a576'),(1.1,'virgo centaurus norma pavo'),(.9,'antlia hydra centaurus a3574 a3581'),(.8,'centaurus a3565 a3574'),(1.1,'a569 perseus awm7 a347 a262 n507 n383 pegasus'),(.8,'n383 a194 a400'),(.7,'perseus a400 a539'),(.7,'pavo a3656'),(.9,'pegasus a2634 a2666'),(.7,'norma oph'),(1.1,'a3581 a3571 a1736 a3558 a3562 a3528 a3532'),(.7,'a3571 a2052')]
VOID=[((222.5,46.,-221.),2.6,42.),((279.5,18.,-24.),1.5,15.),((55.,20.,.0140),1.4,20.),((192.,28.,-55.),1.3,20.),((247.,14.,.0240),1.4,24.),((195.,-5.,.0150),1.1,16.)]      # 牧夫座空洞、本地空洞、金牛座空洞、银河与后发座之间、武仙座空洞、室女座团背后。圆心、深浅、高斯半径
P={k:film(r,d,**({'d':-z} if z<0 else {'z':z})) for k,(r,d,z,_) in C.items()}; V=[(film(r,d,**({'d':-z} if z<0 else {'z':z})),a,s) for (r,d,z),a,s in VOID]
def start(): f=HERE/'nearby_start.json'; j=json.load(open(f)) if f.exists() else {}; return {k:np.array(j.get(k,p.tolist())) for k,p in P.items()}
def deep(x,y):
    """长城这张面在 (x,y) 处离我们多深（朝镜头的坐标）：由墙上各团的位置平滑插出来；往右上方一路抬到牧夫座空洞的深度，好让空洞露出来"""
    a=np.zeros(np.broadcast(x,y).shape); n=a.copy()+1e-9
    for k in 'coma a1367 a779 a1185 a1228 a2162 a2197 a2199 a2147 a2151 a2063 a2052 mkw4 a3558 a3571 a1736 a576'.split(): p=P[k]; w=np.exp(-((x-p[0])**2+(y-p[1])**2)/(2*26.**2))+1e-4; a+=w*p[2]; n+=w
    a/=n; b=V[0][0]; e=lambda t:(lambda u:u*u*(3-2*u))(np.clip(t,0,1)); return a+(b[2]-a)*e((50-np.hypot((x-b[0]),(y-b[1]-10)))/18)
def field(N,L=BOX):
    """今天的线性密度（未塌缩时的值），加进 nbody.py 的随机场"""
    q=(((np.arange(N)+.5)/N-.5)*L).astype(np.float32); x,y,z=np.meshgrid(q+MID[0],q+MID[1],q+MID[2],indexing='ij',sparse=True); o=np.zeros((N,N,N),np.float32); S=start(); h=lambda t:np.exp(-.5*t*t)
    def bump(p,a,s): # 只算圆心附近的一小块
        nonlocal o; i=[slice(max(int((p[k]-MID[k]+L/2-3.6*s)/L*N),0),min(int((p[k]-MID[k]+L/2+3.6*s)/L*N)+2,N)) for k in range(3)]; o[i[0],i[1],i[2]]+=a*np.exp(-((x[i[0]]-p[0])**2+(y[:,i[1]]-p[1])**2+(z[:,:,i[2]]-p[2])**2)/(2*s*s))
    for k,(_,_,_,r) in C.items(): bump(S[k],3.6+.5*min(r,3.4),4.3+1.0*r**.75)
    d=deep(x[...,0],y[...,0])[...,None]; edge=1/(1+np.exp((np.abs(x-22)-112)/9))*1/(1+np.exp((np.abs(y-9-.10*x)-46)/8)); lump=1+.35*np.sin(x/15.+y/27.+.6)*np.sin(y/13.-x/39.); o=o+((2.4*lump*h((z-d)/6.)-1.0*h((z-d-25)/13)-1.0*h((z-d+25)/13))*edge).astype(np.float32)      # 长城：一张厚约十来兆秒差距的薄片，几乎正对着镜头
    r=np.zeros_like(o)
    for a,w in RIDGE:
        w=w.split()
        for i,j in zip(w,w[1:]): # 两团之间略弯的一段纤维，沿途疏密不匀
            A,B=S[i],S[j]; n=np.linalg.norm(B-A); m=max(int(n/3.),2); rr=np.random.default_rng(abs(hash_(i+j))); c=np.cross(B-A,rr.normal(size=3)); c/=np.linalg.norm(c); f=rr.uniform(-.10,.10)*n
            for t in np.linspace(0,1,m+1)[1:-1]: p=A+(B-A)*t+c*f*np.sin(np.pi*t); s=4.9; k=[slice(max(int((p[q]-MID[q]+L/2-3.2*s)/L*N),0),min(int((p[q]-MID[q]+L/2+3.2*s)/L*N)+2,N)) for q in range(3)]; g=2.5*a*(1+.3*np.sin(t*n/6+len(i)))*np.exp(-((x[k[0]]-p[0])**2+(y[:,k[1]]-p[1])**2+(z[:,:,k[2]]-p[2])**2)/(2*s*s)); r[k[0],k[1],k[2]]=np.maximum(r[k[0],k[1],k[2]],g)
    o+=r
    for p,a,s in V: bump(p,-a,s)
    return (o-o.mean()).astype(np.float32)
def hash_(s): return int.from_bytes(s.encode(),'little')%(2**31)
if __name__=='__main__':
    out=Path(sys.argv[1]); it=int(sys.argv[2]) if len(sys.argv)>2 else 4; N=160
    for n in range(it):
        subprocess.run([sys.executable,str(HERE/'nbody.py'),str(N),str(N*3//2),str(BOX),'16','23',str(out),'near'],check=True,stdout=subprocess.DEVNULL); z=np.load(out); X=z['pos']-BOX/2+MID; dn=z['dens']; q=(((np.arange(N)+.5)/N-.5)*BOX); S=start(); miss={}
        Q=np.stack(np.meshgrid(q+MID[0],q+MID[1],q+MID[2],indexing='ij'),-1).reshape(-1,3)
        for k,p in P.items(): # 初始时在这个团里的粒子，今天到了哪里
            i=np.where(((Q-S[k])**2).sum(1)<5.5**2)[0]; e=X[i]; e=S[k]+(lambda v:v-BOX*np.round(v/BOX))(e-S[k]); w=dn[i]; j=np.argsort(-w)[:max(len(i)//3,8)]; c=np.median(e[j],0); miss[k]=c-p; S[k]=S[k]-(.8,.7,.5,.4,.4,.4)[min(n,5)]*(c-p)
        json.dump({k:np.round(v,2).tolist() for k,v in S.items()},open(HERE/'nearby_start.json','w'),indent=0); m={k:float(np.hypot(v[0],v[1])) for k,v in miss.items()}; print('第',n+1,'轮：画面上平均差 %.1f Mpc，最大'%np.mean(list(m.values())),sorted(((round(v,1),k) for k,v in m.items()),reverse=True)[:6],flush=True)
