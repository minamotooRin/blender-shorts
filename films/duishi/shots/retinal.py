"""视黄醛转身。视黄醛按真实键长键角搭出，外形与上一段的电子云相同，躺在视蛋白七根螺旋围成的口袋里；口袋朝镜头张开，是个固定不动的喇叭口，所以链条从头到尾都看得见，
螺旋和侧链只会随着画面放宽从四边露出来。光子的波长是分子的几百倍，所以它不是飞来的光球，而是整个画面一次均匀的明暗起伏。
随后第 11、12 号碳之间的双键扭转：两层 π 云在这里断开、翻过去、再接上，弯着的链伸直，周围的蛋白随之一震，再慢慢安顿下来。
这里只有几何和动作（长度单位：埃）；成像由 cascade.py 负责，两段是同一个空间、同一个渲染器。"""
import numpy as np
from shortkit import lens; from shortkit.stage import Shot
import retinal_mol as mol
LOOK={'retinal':[[0,{'ev':-.10,'contrast':1.2}],[10,{'ev':-.10,'contrast':1.2}]]}
E=lambda a,b,t:float(lens.sm(a,b,t))
FLASH=(1.7,2.7,4.0); TWIST=4.2; TURN=1.9   # 明暗起伏的起、峰、止；扭转开始的时刻和用时（秒，脚本时钟）
HX=np.array([(1.95,.25),(1.25,-.95),(.15,-.55),(.35,-1.75),(-1.15,-1.35),(-1.45,.25),(-.15,.95)])*10   # 七根螺旋在胞质面的位置，与下一段相同
def align(Y,X,w): # 加权刚体叠合：两端尽量不动，动的是中间
    w=w/w.sum(); a,b=w@Y,w@X; U,_,V=np.linalg.svd((Y-a).T@((X-b)*w[:,None])); d=np.sign(np.linalg.det(U@V)); R=U@np.diag([1,1,d])@V; return (Y-a)@R+b
class Ligand:
    """分子的骨架和扭转时的坐标"""
    def __init__(s):
        s.X0,_,s.B,s.ph,s.nn0=mol.scene(0.); i={n:k for k,n in enumerate(mol.NAMES)}; w=np.full(len(s.X0),.05); w[[i[n] for n in ('C1','C2','C3','C4','C5','C6','C16','C17','C18')]]=1.; w[[i[n] for n in ('N','CE','CD','CG')]]=2.2; s.wt=w; s.path=np.concatenate([s.pose(x)[0] for x in np.linspace(0,1,9)])   # 扭转时扫过的空间
    def pose(s,iso): # 扭到 iso 时的坐标：环和赖氨酸两端尽量不动
        X=align(mol.scene(iso)[0],s.X0,s.wt) if iso>1e-6 else s.X0; i={n:k for k,n in enumerate(mol.NAMES)}; nn=np.zeros_like(X); last=None
        for n in mol.PI:
            k=i[n]; nb=[X[b if a==k else a]-X[k] for a,b in s.B if k in (a,b)]; v=mol.norm(np.cross(nb[0],nb[1])) if len(nb)>1 else last
            if last is not None and v@last<0: v=-v
            if last is None and v@s.nn0[k]<0: v=-v
            nn[k]=v; last=v
        return X,nn
    def iso(s,t): # 平稳地扭过去，略过头，再衰减着晃几下
        u=t-TWIST; return 0. if u<=0 else float(lens.sm(0,TURN,u))+.045*np.exp(-max(u-TURN*.8,0)/.7)*np.sin((u-TURN*.8)*6.5)*float(lens.sm(TURN*.8,TURN*1.3,u))
    def flash(s,t): a,b,c=FLASH; return E(a,b,t)*(1-E(b,c,t))
def clear(A,path,r=0.): # 不挡镜头的那些原子：离分子（扭转时扫过的全部空间）的水平距离够远，越高要越远，口袋就是个朝上张开的喇叭口
    return np.linalg.norm(A[:,None,:2]-path[None,:,:2],axis=-1).min(1)>3.2+.38*np.maximum(A[:,2]+1.5,0)**.95+r
def protein(r,path=None):
    """蛋白的原子：七根螺旋和挤满其间的侧链。返回 (n,6)：x y z 粗细 所连的上一个原子（没有则为 -1） 所属螺旋（环区为 7）
    path：给出时，沿分子上方掏开一个喇叭口，正下方也留空，越高口子越宽"""
    A=[]; H=HX-HX.mean(0)+np.array([1.,2.]); H=H*1.08
    for h in range(7): # 每根螺旋：主链在半径 2.3 埃处，侧链向外伸 1 到 4 个原子
        last=-1
        for k in range(-11,12):
            z=k*1.5; a=np.radians(100)*k+h; u=np.array([np.cos(a),np.sin(a),0]); c=np.array([*H[h],z])+np.array([.10,.06,0])*z*np.sin(h*2.); n=len(A); A+=[(*(c+2.0*np.array([np.cos(a-.8),np.sin(a-.8),0])+[0,0,-.7]),.9,last,h),(*(c+2.3*u),1.,n,h),(*(c+1.6*np.array([np.cos(a+.9),np.sin(a+.9),0])+[0,0,.7]),.9,n+1,h)]; last=n+2; v=u.copy(); q=c+2.3*u; j=n+1
            for m in range(r.integers(1,5)): v=v+r.normal(0,.55,3); v/=np.linalg.norm(v); q=q+1.52*v; A.append((*q,.95,j,h)); j=len(A)-1
    for m in range(900): # 螺旋之间挤满的侧链和环区，越深越密，透过缝隙看得见下一层
        q=np.array([*(r.uniform(-1,1,2)*[18.,14.]),-13+23*r.random()**1.7]); v=r.normal(0,1,3); v/=np.linalg.norm(v); j=-1
        if np.hypot(q[0]/18.5,q[1]/14.5)>1 or np.min(np.hypot(*(H-q[:2]).T))<4.4: continue
        for _ in range(r.integers(2,6)): A.append((*q,.90,j,7)); j=len(A)-1; v=v+r.normal(0,.6,3); v/=np.linalg.norm(v); q=q+1.5*v
    A=np.array(A); keep=(A[:,0]/25.)**2+(A[:,1]/14.9)**2<1
    if path is not None: keep&=clear(A,path)
    new=np.cumsum(keep)-1; A[:,4]=[new[int(j)] if j>=0 and keep[int(j)] else -1 for j in A[:,4]]; return A[keep],H
def shake(A,d0,X,X0,t,tau,ph): # 蛋白的动静：热振动、被分子推开、扭转后传出去的一震。A 为原子坐标，d0 为到分子各原子的距离，返回位移
    u=max(t-TWIST-TURN*.45,0.); r=np.linalg.norm(A-X0[12],axis=1); e=(A-X0[12])/r[:,None]; near=np.exp(-(d0/3.4)**2); push=(near[...,None]*(X-X0)[None]).sum(1)/(near.sum(1)[:,None]+.6)
    wave=np.exp(-((r-15.*u)/4.5)**2)*np.exp(-u*1.3)*(u>0)*.9; ring=.32*np.exp(-u*1.4)*np.sin(np.maximum(u-r/15.,0)*8.)*np.exp(-r/14.)*(u>0); return .07*np.sin(tau*(3.+ph[:,:1])+ph)+push*.62*(1-.25*np.exp(-u*2.))+e*(wave+ring)[:,None]
def make(ctx,shot): import cascade; return cascade.Cascade(ctx,shot)
