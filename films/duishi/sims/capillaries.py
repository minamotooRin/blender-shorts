"""视网膜血管网，单位微米，原点是全片的视线中心，视神经乳头在 (2600,-1250)。动脉、静脉从乳头出发按默里定律分叉，末端接进毛细血管网（泰森多边形的边）。
用法 python capillaries.py 输出.npz。每行：两端 x y z r，两端路程，编号，类型(0 毛细 1 动脉 2 静脉)"""
import sys, numpy as np; from scipy.spatial import Voronoi
g=np.random.default_rng(41); O=np.array([2600.,-1250.]); S=[]; occ=[]
def tree(p,a,r,s,kind,bid,dep=0,rp=0.):
    L=r*g.uniform(18,36)+260; st=14.; w=0.; a0=a; cv=g.normal(0,.0022)
    for i in range(max(int(L/st),4)):
        w=.90*w+g.normal(0,.0085+.10/r); a+=w+cv; a+=.030*np.sin(a0-a)+.0040*np.sin(np.arctan2(p[1]-O[1],p[0]-O[0])-a)*min(r/30,1); q=p+st*np.array([np.cos(a),np.sin(a)]); ra,rb=[r+max(rp-r,0)*np.exp(-(i+e)/2.2) for e in (0,1)]; S.append((*p,10+.12*ra,ra,*q,10+.12*rb,rb,s,s+st,bid,kind)); p,s=q,s+st; r*=.9988
        if abs(p[0])>5900 or abs(p[1])>3500: return
        if r>14 and g.random()<.0075: # 侧枝
            sd=g.choice([-1,1]); tree(p,a+sd*g.uniform(.8,1.35),max(r*g.uniform(.25,.5),6.5),s,kind,g.integers(1,9999),dep+1)
    if r<6.2 or dep>26: return
    f=g.uniform(.58,.90); r1,r2=r*f**(1/3),r*(1-f)**(1/3); sp=g.uniform(.55,1.0); sd=g.choice([-1,1]); tree(p,a+sd*sp*(1-f)*1.1,r1,s,kind,bid,dep+1,r); tree(p,a-sd*sp*f*1.1,r2,s,kind,g.integers(1,9999),dep+1,r*.8)
for k in range(5):
    b=np.pi*.86+(k-2)*.62; tree(O+60*np.array([np.cos(b),np.sin(b)]),b+g.normal(0,.12),g.uniform(48,64),0.,1,k+1); tree(O+60*np.array([np.cos(b+.30),np.sin(b+.30)]),b+.30+g.normal(0,.12),g.uniform(62,84),0.,2,k+21)
n=5200; q=np.stack([g.uniform(-5700,5700,n),g.uniform(-3300,3300,n)],-1); V=Voronoi(q)
E=[]
for a,b in V.ridge_vertices:
    if a<0 or b<0: continue
    p0,p1=V.vertices[a],V.vertices[b]; L=np.hypot(*(p1-p0))
    if L>700 or L<4 or min(abs(p0[0]),abs(p1[0]))>5800 or min(abs(p0[1]),abs(p1[1]))>3400 or np.hypot(*(p0-O))<760: continue
    E.append((a,b))
cid=100000
for a,b in E: # 每条边弯一点，按边给编号与流向
    p0,p1=V.vertices[a],V.vertices[b]; L=np.hypot(*(p1-p0)); m=max(int(L/14),2); t=np.linspace(0,1,m+1); e=(p1-p0)/L; nn=np.array([-e[1],e[0]]); bow=g.normal(0,.10)*L*np.sin(np.pi*t)+g.normal(0,.04)*L*np.sin(2*np.pi*t); P=p0+e*(t*L)[:,None]+nn*bow[:,None]; z=2+3*np.sin(np.pi*t)*g.normal(); s0=g.uniform(0,1e4); r=g.uniform(3.3,4.6); sg=1 if g.random()<.5 else -1; cid+=1; s=s0+sg*t*L
    for i in range(m): S.append((*P[i],z[i],r,*P[i+1],z[i+1],r,s[i],s[i+1],cid,0))
np.savez_compressed(sys.argv[1],seg=np.array(S,np.float32)); print('段',len(S),'毛细血管',cid-100000)
