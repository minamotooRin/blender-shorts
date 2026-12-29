"""没有边的弦网。弦有多大，取决于用多长的时间去看它；换一个尺度去看，看到的还是同一种东西，只是更大。
所以网不是一块：离中心越远，绸越长、网眼越大，与到中心的距离成正比，永远铺到画外。画面缩到哪里，边上进来的都是大的，中间退去的都是细的。
织法隔几个数量级换一种，所以看得出走过了几层：细网，几条粗索撑开的大网眼，大环套大环，最后收成三条绸索，也就是三个夸克之间的场。
已知的物理里，弦和夸克之间隔着十几个数量级，那里有什么没有人知道；这几层织法是构图，不是理论结论。
画法：在（到中心距离的对数，方位角）这张平面上铺一张网，再卷起来。这个变换保角，所以每一处都不走样，只是越往外越大。"""
import numpy as np; from scipy.spatial import Voronoi; from scipy.spatial.transform import Rotation as Ro; from shortkit import lens
R0=48.      # 原来那块网到多远为止（以 strings.U 为单位），往外换成一直铺出去的这一张
WR=150.      # 画面再宽，就把网缩回到这个宽度来画：成像的参数不变，弦在画面里的样子也就不变
ARM=np.radians([97.,207.,-24.])      # 三条绸索的方向，就是三个夸克的方向
CELL=(1.40,1.8,2.6,4.2,5.2,7.0),(.50,.55,.85,1.15,1.45,1.45)      # 网眼多大：（到中心距离的常用对数，占这个距离的几分之几）
RING,ROPE,END=(6.1,8.3),(8.1,9.8),13.      # 大环相扣的一层；三条绸索从哪里开始、到哪里织满；织到哪里为止（都是常用对数）
PITCH=2.9      # 三股绞得多紧
sm=lens.sm; LN=np.log(10)
def lay(s,g,u,h,z,a,dz,b,arc,m,big,lit=1.,j=-1):
    """沿着一条条中心线铺绸。u、h：距离的对数和方位角；z：纵深；a：走向；dz：纵深的坡度；b：第几股；arc：沿线走了多远；m：粗细；big：一匹绸有多长。除了角度，都以到中心的距离为 1"""
    n=len(u); w=.068*m; k=PITCH/np.sqrt(m); ph=k*arc+b*2*np.pi/3; o=w*np.cos(ph)+g.normal(size=n)*.014*m; u,h=u-np.sin(a)*o,h+np.cos(a)*o; R=np.exp(u); q=np.zeros((n,4,4)); q[:,0]=np.stack([R*np.cos(h),R*np.sin(h),R*(z+w*np.sin(ph)+g.normal(size=n)*.014*m),R*big*g.uniform(.034,.066,n)],1)
    q[:,1]=(Ro.from_euler('z',(h+a-np.arctan(k*w*np.sin(ph))+g.normal(size=n)*.03)[:,None])*Ro.from_euler('y',-np.arctan(dz+k*w*np.cos(ph))[:,None])*Ro.from_euler('x',g.uniform(0,6.28,(n,1)))).as_quat()
    q[:,2,0]=g.choice([x for x in s.long if x not in s.sk],n); q[:,2,1]=g.random(n)*20; q[:,2,3]=g.random(n); q[:,3]=[.27,.42,.0085,.85]; q[:,3,3]*=lit; q[:,2,2]=j; return q
def dust(s,g,u,h,z,sd,lit,j=-1): # 短闭弦，疏疏落落散在近旁
    n=len(u); u,h=u+g.normal(size=n)*sd,h+g.normal(size=n)*sd; R=np.exp(u); q=np.zeros((n,4,4)); q[:,0]=np.stack([R*np.cos(h),R*np.sin(h),R*(z+g.normal(size=n)*sd),R*(.005+.020*g.random(n)**2.5)],1); q[:,1]=Ro.random(n,random_state=g).as_quat(); q[:,2,0]=s.nr+g.integers(0,len(s.RINGS),n); q[:,2,1]=g.random(n)*20; q[:,2,3]=g.random(n); q[:,3]=[.30,.36,.012,.8]; q[:,3,3]*=lit; q[:,2,2]=j; return q
SEED=37      # 从一百多个里挑的：一路上疏密最匀，亮度没有忽高忽低
def build(s):
    g=np.random.default_rng(SEED); O=[]; l0,l1=CELL[0][0]*LN,ROPE[1]*LN; cell=lambda u:np.interp(u/LN,*CELL)
    P=np.zeros((0,2))      # 空洞的中心：互相隔开大约一个网眼
    for x in np.stack([g.uniform(l0-1,l1+2,60000),g.uniform(0,2*np.pi,60000)],1):
        d=np.abs(P-x); d[:,1]=np.minimum(d[:,1],2*np.pi-d[:,1])
        if not len(P) or (d**2).sum(1).min()>(.86*cell(x[0]))**2: P=np.r_[P,[x]]
    V=Voronoi(np.concatenate([P+[0,k*2*np.pi] for k in (-1,0,1)])); E=np.array([r for r in V.ridge_vertices if -1 not in r]); A,B=V.vertices[E[:,0]],V.vertices[E[:,1]]; m=(A+B)[:,1]/2; k=(m>=0)&(m<2*np.pi)&(np.minimum(A,B)[:,0]>l0-.5)&(np.maximum(A,B)[:,0]<l1+1); E,A,B=E[k],A[k],B[k]
    zv=lambda X:.34*np.sin(X[:,0]*2.3+3*np.sin(X[:,1]))*np.cos(2*X[:,1]+X[:,0]); za,zb=zv(A),zv(B); d=B-A; L=np.linalg.norm(d,axis=1); c=cell((A+B)[:,0]/2); W=.10+.90*g.random(len(L))**1.8; M=(A+B)[:,0]/2/LN
    ring=sm(RING[0]-.25,RING[0]+.25,M)*(1-sm(RING[1]-.3,RING[1]+.2,M)); rope=sm(*ROPE,M); W*=(1-.97*ring)*(1-rope)**1.5; ben=g.normal(size=len(L))*.16
    def strew(per,j): # 沿每条棱撒点，返回（棱的序号，位置 0–1）
        n=g.poisson(per); i=np.repeat(np.arange(len(n)),n); return i,g.random(len(i))
    big=np.clip(c/1.0,.55,1.25); i,x=strew(L/big*34*np.clip(W,0,1)**.7*(W>.02),0); a=np.arctan2(d[i,1],d[i,0]); y=ben[i]*L[i]; o=y*np.sin(np.pi*x); u,h=A[i,0]+d[i,0]*x-np.sin(a)*o,A[i,1]+d[i,1]*x+np.cos(a)*o; a=a+np.arctan(np.pi*ben[i]*np.cos(np.pi*x))
    O.append(lay(s,g,u,h,za[i]+(zb-za)[i]*x,a,(zb-za)[i]/L[i],np.arange(len(i))%3,L[i]*x+i*1.7,(.25+1.05*W[i])*big[i],big[i]*(.75+.55*W[i]),.45+.55*W[i])); i,x=strew(L/big*14*W,1); O.append(dust(s,g,A[i,0]+d[i,0]*x,A[i,1]+d[i,1]*x,za[i]+(zb-za)[i]*x,.09*big[i],.7))
    C=P[(P[:,0]/LN>RING[0])&(P[:,0]/LN<RING[1])]      # 大环：绕着每个空洞一圈，比网眼大，所以一个扣着一个
    for j,(cu,ch) in enumerate(C):
        r0=.78+.20*g.random(); n=int(105*r0); f=2*np.pi*(np.arange(n)+g.random(n))/n; t1,t2=g.uniform(-.6,.6,2); e2,e3=g.uniform(.05,.15,2); p2,p3,p4=g.uniform(0,6.28,3); r=r0*(1+e2*np.sin(2*f+p2)+e3*np.sin(3*f+p3)); dr=r0*(2*e2*np.cos(2*f+p2)+3*e3*np.cos(3*f+p3)); th=.55+.35*np.sin(f+p4)
        O.append(lay(s,g,cu+r*np.cos(f),ch+r*np.sin(f),t1*r*np.cos(f)+t2*r*np.sin(f),f+np.pi/2-np.arctan(dr/r),t2*np.cos(f)-t1*np.sin(f),np.arange(n)%3,r*f,th,.45+.45*th,.6+.5*th))
    n=int((END-ROPE[0])*LN/.64*3*3*12); u=g.uniform(ROPE[0]*LN,END*LN,n); u=u[g.random(n)<sm(ROPE[0],ROPE[1]-.4,u/LN)]; j=g.integers(0,3,len(u)); b=g.integers(0,3,len(u)); f=2.1*u+2.1*j; h=ARM[j]+.075*np.sin(f)+.035*np.sin(1.7*f+j); a=np.arctan(.158*np.cos(f)+.125*np.cos(1.7*f+j)); m=1+.42*np.sin(1.35*f+1.+j); O.append(lay(s,g,u,h,.06*np.cos(f),a,-.126*np.sin(f),b,u+j*.45,m,.75+.25*m,1.,j))      # 微微弯，一段粗一段细，缩小时看得出一节节往里退; u=g.uniform(ROPE[0]*LN,END*LN,n//4); j=g.integers(0,3,len(u)); O.append(dust(s,g,u,ARM[j],0*u,.075,1.,j))      # 每条弦记着自己属于哪条绸索（第三行第三个数，-1 是别的），见 pick
    q=np.concatenate(O); f=lambda a,b,q:sm(np.log(a),np.log(b),np.log(np.hypot(q[:,0,0],q[:,0,1])+1e-9)); q=q[g.random(len(q))<f(30.,85.,q)]; d=s.crowd; lg=np.isin(d[:,2,0],s.long); d=d[(g.random(len(d))<np.where(lg,1-f(36.,95.,d),1-f(24.,58.,d))*(1-sm(26.,48.,np.abs(d[:,0,2]))))|np.isin(d[:,2,0],s.sk)]      # 接缝：原来那块网从里到外越来越疏，这一张越来越密；短的先疏，长的后疏，太深的也去掉，免得缩小以后叠成一团
    r=np.log(np.hypot(q[:,0,0],q[:,0,1])/R0)/.64; n=np.floor(r).astype(int); s.lay=[(R0*2.1,d.astype(np.float32),d[:,0,3].copy())]+[(R0*np.exp(.64*k),q[n==k].astype(np.float32),.5) for k in range(n.min(),n.max()+1)]
def turn(q,a): # 每条弦绕中心转过各自的角度 a
    c,s_=np.cos(a),np.sin(a); x,y=q[:,0,0].copy(),q[:,0,1].copy(); q[:,0,0],q[:,0,1]=x*c-y*s_,x*s_+y*c; q[:,1]=(Ro.from_euler('z',a[:,None])*Ro.from_quat(q[:,1])).as_quat(); return q
def reach(x,v,d,h,g): # 绸索收到夸克跟前：越近越细，到了就没有；夸克偏了，绸索跟着偏
    j=x[:,2,2].astype(int); R=np.hypot(x[:,0,0],x[:,0,1])/v; t=np.arctan2(x[:,0,1],x[:,0,0]); on=j>=0; j=np.maximum(j,0); k=np.where(on,R/d[j],0.); m=k<.90; x,j,R,t,k,on=[y[m] for y in (x,j,R,t,k,on)]
    e=(t-ARM[j]+np.pi)%(2*np.pi)-np.pi; c=np.sqrt(np.maximum(1-(k/.95)**2,.05)); a=np.where(on,e*c*c+(h[j]-ARM[j]+np.pi)%(2*np.pi)-np.pi-e,0.); x=turn(x,a); x[:,0,2]*=np.where(on,c,1.); x[:,0,3]*=np.where(on,c*np.clip((1.02-k)/.45,.2,1),1.); x[:,3,1:3]*=(np.where(on,1-sm(.60,.90,k),1.)*g)[:,None]; return x
def pick(s,t,w,ends=None):
    """画面宽 w 时看得见的弦。画面宽过 WR 以后，都缩回到 WR 来画。ends：三条绸索各在哪里（以画面宽为 1）、朝哪个方向收到夸克跟前，以及浓淡"""
    v=min(w,WR); a=v/w; o=[]; T=s.tau(t)
    for n,(r,q,z) in enumerate(s.lay): # r：这一圈的内沿（最里面那块网是它的外沿）
        if (r<.012*w if n==0 else r>8*w or r*1.9<.012*w): continue      # 绸很长，中心远在画外也伸得进来，所以往外多看几圈
        x=q.copy(); x[:,2,1]+=T*.9/z; x[:,0]*=a
        if ends and n and (x[:,2,2]>=0).any():
            x=reach(x,v,*ends)
            if not len(x): continue
        if n==0 and w>100: k=lambda a,b:float(sm(np.log(a),np.log(b),np.log(w))); x[:,3,1:3]*=np.where(np.isin(x[:,2,0],s.sk),1.,np.where(np.isin(x[:,2,0],s.long),1-.75*k(130.,450.)*(1-sm(.55,.80,x[:,3,3])),1-.94*k(100.,300.)))[:,None]      # 原来那块网缩小以后，短闭弦先化开，再是细的纤维，剩下几条主干，与外面的网一样疏朗
        if w>WR: R=np.log(np.hypot(x[:,0,0],x[:,0,1])/v+1e-9); x[:,3,3]*=1-(1-np.where(x[:,2,2]<0,sm(np.log(.012),np.log(.20),R),sm(np.log(.005),np.log(.08),R)))*sm(np.log(WR),np.log(12*WR),np.log(w))      # 越往中心越远越暗，退进深处
        o.append(x)
    s.crowd=np.concatenate(o); return s.cells(t,v)
