"""眼睑软组织：一张厚皮，中间一道睑裂，盖在眼球上。先在闭眼时铺平（多余的皮都在），再由提肌把睑缘和褶线拉上去，褶子由皮肤自己堆出来。单位厘米。"""
import sys, time, numpy as np, cv2; from pathlib import Path; from scipy.ndimage import gaussian_filter
from numba import njit, prange
D=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=shots(D)
from shortkit.noise import Tex
sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
import eyeskin; ZQ=np.interp(np.linspace(0,12,4801),eyeskin.q,eyeskin.prof).astype(np.float64)
for i in range(3601,4801): ZQ[i]=ZQ[3600]-(i-3600)*.0025*.22
@njit(fastmath=True,inline='always')
def ze(r):
    a=min(r,11.99)*400; i=int(a); f=a-i; return ZQ[i]*(1-f)+ZQ[i+1]*f
@njit(parallel=True,fastmath=True,cache=False)
def springs(P,di,dj,L,ks,kc,off,step,axis,W):
    """一族弹簧 (j,i)-(j+dj,i+di)，按颜色并行。拉伸刚度 ks，压缩刚度 kc。W: 每点的可动程度"""
    H,N,_=P.shape
    for col in range(step):
        if axis==0: # 沿 i 着色，行间并行
            for j in prange(H-dj):
                for i in range(max(0,-di),N-max(0,di)):
                    if (i//off)%step!=col: continue
                    proj(P,j,i,j+dj,i+di,L[j,i],ks[j,i],kc[j,i],W)
        else:
            for i in prange(max(0,-di),N-max(0,di)):
                for j in range(H-dj):
                    if (j//off)%step!=col: continue
                    proj(P,j,i,j+dj,i+di,L[j,i],ks[j,i],kc[j,i],W)
@njit(fastmath=True,inline='always')
def proj(P,j,i,b,a,L,ks,kc,W):
    dx=P[b,a,0]-P[j,i,0]; dy=P[b,a,1]-P[j,i,1]; dz=P[b,a,2]-P[j,i,2]; l=np.sqrt(dx*dx+dy*dy+dz*dz)+1e-9; w1=W[j,i]; w2=W[b,a]; s=w1+w2
    if s<1e-6: return
    c=(l-L)/l/s*(ks if l>L else kc); P[j,i,0]+=dx*c*w1; P[j,i,1]+=dy*c*w1; P[j,i,2]+=dz*c*w1; P[b,a,0]-=dx*c*w2; P[b,a,1]-=dy*c*w2; P[b,a,2]-=dz*c*w2
@njit(parallel=True,fastmath=True)
def ground(P,A,kt,kn,TE,FL,W,press,N):
    H,M,_=P.shape
    for j in prange(H):
        for i in range(M):
            if W[j,i]==0: continue
            P[j,i,0]+=(A[j,i,0]-P[j,i,0])*kt[j,i]; P[j,i,1]+=(A[j,i,1]-P[j,i,1])*kt[j,i]; P[j,i,2]+=(A[j,i,2]-P[j,i,2])*kn[j,i]
            for q in range(3): P[j,i,q]+=press[j,i]*N[j,i,q]
            z=ze(np.sqrt(P[j,i,0]**2+P[j,i,1]**2))+TE[j,i]
            if P[j,i,2]<z: P[j,i,2]=z
            if P[j,i,2]<FL[j,i]: P[j,i,2]=FL[j,i]
@njit(parallel=True,fastmath=True)
def normals(P,N):
    H,M,_=P.shape
    for j in prange(H):
        for i in range(M):
            a0=max(i-1,0); a1=min(i+1,M-1); b0=max(j-1,0); b1=min(j+1,H-1)
            ux=P[j,a1,0]-P[j,a0,0]; uy=P[j,a1,1]-P[j,a0,1]; uz=P[j,a1,2]-P[j,a0,2]; vx=P[b1,i,0]-P[b0,i,0]; vy=P[b1,i,1]-P[b0,i,1]; vz=P[b1,i,2]-P[b0,i,2]
            nx=uy*vz-uz*vy; ny=uz*vx-ux*vz; nz=ux*vy-uy*vx; l=np.sqrt(nx*nx+ny*ny+nz*nz)+1e-12; N[j,i,0]=nx/l; N[j,i,1]=ny/l; N[j,i,2]=nz/l
@njit(parallel=True,fastmath=True)
def collide(P,D,C,rad,ring,m0,cell,head,nxt,x0,y0,nx,ny,W,k):
    """自碰撞：网格上隔得远、空间里靠得近的点互相推开"""
    H,M,_=P.shape; head[:]=-1
    for j in range(H):
        for i in range(M):
            a=min(max(int((P[j,i,0]-x0)/cell),0),nx-1); b=min(max(int((P[j,i,1]-y0)/cell),0),ny-1); q=b*nx+a; nxt[j*M+i]=head[q]; head[q]=j*M+i
    for j in prange(H):
        for i in range(M):
            dx=0.;dy=0.;dz=0.;c=0; a=min(max(int((P[j,i,0]-x0)/cell),0),nx-1); b=min(max(int((P[j,i,1]-y0)/cell),0),ny-1)
            for bb in range(max(b-1,0),min(b+2,ny)):
                for aa in range(max(a-1,0),min(a+2,nx)):
                    q=head[bb*nx+aa]
                    while q>=0:
                        jj=q//M; ii=q-jj*M; far=max(abs(ii-i),abs(jj-j))
                        cut=(j<=m0)!=(jj<=m0) and D[j,i] and D[jj,ii]
                        if far>ring or (cut and False):
                            ex=P[j,i,0]-P[jj,ii,0]; ey=P[j,i,1]-P[jj,ii,1]; ez=P[j,i,2]-P[jj,ii,2]; l2=ex*ex+ey*ey+ez*ez
                            if l2<rad*rad and l2>1e-10: l=np.sqrt(l2); g=(rad-l)/l*.5; dx+=ex*g; dy+=ey*g; dz+=ez*g; c+=1
                        q=nxt[q]
            f=k/max(c,1)**.5 if c else 0.; C[j,i,0]=dx*f; C[j,i,1]=dy*f; C[j,i,2]=dz*f
    for j in prange(H):
        for i in range(M):
            if W[j,i]>0:
                for q in range(3): P[j,i,q]+=min(max(C[j,i,q],-.03),.03)
_F={}
def bare(f): # 只要头侧的皮肤，不要旧模型画上去的眼褶
    U,L=eyeskin.UPPER,eyeskin.LOWER; eyeskin.UPPER,eyeskin.LOWER=[],[]
    try: return f()
    finally: eyeskin.UPPER,eyeskin.LOWER=U,L
def far(w=26.,h=18.,n=520): # 头侧原来的起伏，给模拟的这块皮当底
    if not _F or _F['w']<w: O=bare(lambda:eyeskin.patch(w,h,n,True,eye=False)); _F.update(rel=gaussian_filter(O.Z,.12/O.px).astype(np.float32),x0=float(O.x[0]),y0=float(O.y[0]),px=O.px,w=w)
    return _F
A_,EX=2.62,.42      # 睑裂的半长；褶线向眼角外伸出的比例
def ell(u,v):
    """椭圆族坐标：s 离眼裂多远（厘米），t 绕眼一周的角度（眼尾是 π）"""
    a=np.full(u.shape,1e-4); b=np.full(u.shape,30.); au,av=np.abs(u),np.abs(v)+1e-5
    for _ in range(26): m=(a+b)/2; f=(au/(A_+EX*m))**2+(av/m)**2>1; a=np.where(f,m,a); b=np.where(f,b,m)
    s=(a+b)/2; return s,np.arctan2(v/s,u/(A_+EX*s))
sc=lambda t:1.9+1.1*sm((np.sin(t)+.35)/.75)
class Sheet:
    A_=2.62; UPO,LOO=1.24,-1.34; CLOSE=-.80
    def __init__(s,h,U=(-8.4,8.4),V=(-5.4,6.0),seed=3):
        s.h=h; s.u=np.arange(U[0],U[1]+h/2,h); vl=np.arange(V[0],h/2,h); vl-=vl[-1]; vu=np.arange(0,V[1]+h/2,h); s.v=np.concatenate([vl,vu]); s.m0=len(vl)-1; s.U,s.V=np.meshgrid(s.u,s.v); s.H,s.M=s.U.shape; s.T=Tex(1024,8,8); a=s.A_
        s.upper=(np.arange(s.H)>s.m0)[:,None]*np.ones((1,s.M),bool); s.e=np.clip(np.abs(s.U)/a,0,1); s.slit=np.abs(s.U)<a-1e-6
        s.P=s.closed(s.U,s.V); s.A=s.P.copy()
    def yc(s,u): e=np.clip(np.abs(u)/s.A_,0,1); return s.CLOSE*(1-e**2)**1.05
    def tilt(s,u): return .055*u*np.exp(-(u/5.)**4)          # 眼裂微微斜着
    def dome(s,x,y):
        O=far(); p=lambda a:cv2.remap(a,((x-O['x0'])/O['px']).astype(np.float32),((y-O['y0'])/O['px']).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(float); r=np.hypot(x/1.35,y); return eyeskin.base(x.astype(np.float32),y.astype(np.float32),s.T).astype(float)+.80*np.exp(-((x+.2)/3.9)**2-((y-.15)/2.7)**2)+p(O['rel'])*sm((r-2.2)/1.8)
    def closed(s,u,v):
        x=u.copy(); y=v+s.yc(u)*np.exp(-(v/2.6)**2)+s.tilt(u); g=np.interp(np.hypot(x,y),np.linspace(0,12,4801),ZQ)+.16; b=s.dome(x,y); k=.18; z=np.maximum(g,b)+k*np.log1p(np.exp(-np.abs(g-b)/k)); return np.stack([x,y,z],-1)
    def build(s,E):
        """弹簧的静长与刚度。E: 皮肤比闭眼时铺平的面还多出来的比例（竖向）"""
        h=s.h; P0=s.closed(s.U,s.V); one=np.ones((s.H,s.M)); s.fam=[]
        def add(di,dj,ks,kc,off,step,axis,mul=1.,weld=True):
            L=np.full((s.H,s.M),h); j1=s.H-dj; i0,i1=max(0,-di),s.M-max(0,di); L[:j1,i0:i1]=np.linalg.norm(P0[dj:,i0+di:i1+di]-P0[:j1,i0:i1],axis=-1); L=L*mul; K=np.broadcast_to(np.asarray(ks,float),(s.H,s.M)).copy(); Kc=np.broadcast_to(np.asarray(kc,float),(s.H,s.M)).copy()
            for d_ in range(1,dj+1): # 跨过睑裂的弹簧断开；眼角以外焊死
                j=s.m0+1-d_
                if 0<=j: K[j]*=~s.slit[j]; Kc[j]*=~s.slit[j]
            if di and dj: j=s.m0; K[j]*=(np.abs(s.U[j])>s.A_+2*h); Kc[j]*=(np.abs(s.U[j])>s.A_+2*h)
            s.fam.append((di,dj,L,K,Kc,off,step,axis))
        ev=1+E; ed=np.sqrt((1+ev**2)/2); r=int(round(.2/h)); s.r=max(r,1)
        add(1,0,.9,.55,1,2,0); add(0,1,.9,.50,1,2,1,ev); add(1,1,.35,.2,1,2,1,ed); add(-1,1,.35,.2,1,2,1,ed)
        for m_,k in ((2,.35),(4,.20)): # 抗弯：隔几格的点不许靠得太近，皮肤就折不出尖角
            n=max(1,int(round(m_*.1/h/1.))); add(n,0,0.,k*s.stiff,n,2,0,.985); add(0,n,0.,k*s.stiff,n,2,1,ev*.985)
    def run(s,O,n,drv,log=None):
        """O: 睁开的程度 0~1；n 次迭代"""
        W=s.W; N=np.zeros_like(s.P); C=np.zeros_like(s.P); cell=max(s.rad,s.h)*1.01; nx,ny=int(20/cell)+2,int(16/cell)+2; head=np.empty(nx*ny,np.int64); nxt=np.empty(s.H*s.M,np.int64); Q=s.P.copy(); D=s.slit
        for it in range(n):
            V=(s.P-Q)*s.damp; Q=s.P.copy(); s.P+=V*W[...,None]; drv(s,O); normals(s.P,N)
            for di,dj,L,K,Kc,off,step,axis in s.fam: springs(s.P,di,dj,L,K,Kc,off,step,axis,W)
            ground(s.P,s.A,s.kt,s.kn,s.TE,s.FL,W,s.press*(.3+.7*O),N)
            if it%2==0: collide(s.P,D,C,s.rad,s.ring,s.m0,cell,head,nxt,-10.,-8.,nx,ny,W,.7)
        s.res=float(np.abs(s.P-Q).max()); return s
def setup(h=.1,**kw):
    s=Sheet(h); p=dict(E=.0,rad=.20,damp=.90,stiff=1.,press=.002,creases=((.62,0.,1.),(1.75,.10,.55),(2.75,-.1,.35)),low=((.55,0.,.6),(1.35,0.,.4))); p.update(kw); s.p=p; s.stiff=p['stiff']; U,V=s.U,s.V; r=np.hypot(U/1.25,V+.1); T=s.T
    s.rad=p['rad']; s.ring=int(np.ceil(s.rad/h*1.45)); s.damp=p['damp']; loose=sm((5.7-r)/2.6); s.loose=loose
    n1=T(U,V,.21,3); n2=T(U,V,.45,5); E=p['E']*loose*(1+.5*n1)+.012*n1*loose+.008*n2; s.build(E)
    s.W=np.ones_like(U); s.W[0]=s.W[-1]=0; s.W[:,0]=s.W[:,-1]=0
    q=.1/h; s.kt=(.16*(1-loose)+p.get('kt',.004)*(1+.6*n2)*sm((np.abs(V)-.4)/.5))*1.; s.kn=(.14*(1-loose)+.0012)*1.; s.TE=np.full_like(U,.13); s.TE+=.05*sm((np.abs(V)-.3)/.8); s.FL=s.A[...,2]-1.3; el=np.hypot(U/(s.A_+.42*np.where(s.upper,3.,1.9)),V/np.where(s.upper,3.,1.9)); s.press=p['press']*(loose*.25+np.where(s.upper,1.,.55)*sm((1.02-el)/.25))*sm((np.abs(V)-.45)/.5); s.P+=.004*np.stack([n2*0,n2*0,n1],-1)*loose[...,None]
    s.A0=s.A.copy(); ec=np.clip(np.abs(U)/s.A_,0,1); g=(1-ec**2)**1.3; s.mv=np.where(s.upper,(s.UPO-s.CLOSE)*np.exp(-np.abs(V)/p.get('spread',1.7)),(s.LOO-s.CLOSE)*np.exp(-np.abs(V)/1.5))*g; tethers(s,p.get('lines',UP+LOW)); e=s.e; a=s.A_; s.upT=s.UPO*(1-e**2.3)**.82; s.loT=s.LOO*(1-e**2.2)**.88
    return s
def drive(s,O):
    s.A[...,1]=s.A0[...,1]+s.mv*O
    """睑缘与褶线的牵引。上睑先动得多，眼角两头是固定的韧带"""
    U,V=s.U,s.V; m=s.m0; P=s.P; h=s.h; e=s.e[0]; sl=s.slit[0]; yc=s.yc(s.u); tl=s.tilt(s.u)
    yu=yc+(s.upT[0]-yc)*O; yl=yc+(s.loT[0]-yc)*O; xs=s.u
    for j,y,sg in ((m+1,yu,1),(m,yl,-1)): # 睑缘贴着眼球走
        y=y+tl; z=np.interp(np.hypot(xs,y),np.linspace(0,12,4801),ZQ)+s.TE[j]; k=.6*sl; T_=np.stack([xs,y,z],-1); P[j]+=(T_-P[j])*k[:,None]
        for q in range(1,int(round(.42/h))+1): # 睑板：睑缘以内四毫米是硬的，贴着眼球
            jj=j+sg*q; yy=y+sg*q*h*.97; z=np.interp(np.hypot(xs,yy),np.linspace(0,12,4801),ZQ)+s.TE[jj]; T_=np.stack([xs,yy,z],-1); w=(.30*(1-q*h/.55))*sl*sm((1.-e)/.12); P[jj]+=(T_-P[jj])*w[:,None]
    lig=np.exp(-((np.abs(s.u)-s.A_-.05)/.10)**2)*.25                                                 # 眼角韧带
    for j in (m,m+1): P[j]+=(s.A[j]-P[j])*lig[:,None]
    for q in s.teth: # 褶线：深处的筋膜把这一条皮肤往眼眶里拉；离睑缘最近的一条就是提肌的止点，跟着睑缘走
        j,i,w,dep,lev,vv=q; p=P[j,i]; uu=np.clip(s.u[i],-s.A_,s.A_); g=np.interp(np.hypot(p[:,0],p[:,1]),np.linspace(0,12,4801),ZQ)+s.TE[j,i]+.01; z=np.maximum(g,s.A[j,i,2]-dep*(.25+.75*O)); P[j,i,2]+=(z-p[:,2])*w
        if lev is not None: y=np.interp(s.u[i],s.u,np.where(s.u*0+lev>0,yu,yl)+tl)+vv*(1-s.p.get('tuck',.30)*O); P[j,i,1]+=(y-P[j,i,1])*w*np.abs(np.cos(np.clip(s.u[i]/s.A_,-1,1)*np.pi/2))
def tethers(s,lines):
    """lines: (离睑缘多远, 向眼角外伸出多少, 起止角度(度), 强度, 深度, 是否提肌)。每条是绕着睑裂的半个椭圆，两头渐隐，强弱沿路不匀"""
    s.teth=[]
    for n,(vc,ext,a0,a1,k,dep,lev) in enumerate(lines):
        t=np.radians(np.linspace(a0,a1,900)); sg=1 if (a0+a1)/2>0 else -1; wob=s.T(np.degrees(t)[None]*.05+n*3.7,t[None]*0+n*1.3,.35,n%7)[0]; c=np.cos(t); sc=1.9+1.1*sm((np.sin(t)+.35)/.75); vq=(sc if vc in (3.0,1.9) else np.abs(vc))*(1+.022*wob); u=(s.A_+.42*vq)*c; v=vq*np.sin(t); f=np.linspace(0,1,900); w=k*sm(f/.22)*sm((1-f)/.22)*np.clip(1+.35*s.T(np.degrees(t)[None]*.05+n*5.1,t[None]*0+n*2.3,.22,(n+3)%7)[0],.2,1.5)
        from scipy.spatial import cKDTree; side=(s.upper if sg>0 else ~s.upper)&(np.abs(s.V)>.12); d,q=cKDTree(np.stack([u,v],-1)).query(np.stack([s.U[side],s.V[side]],-1),distance_upper_bound=.42); ok=np.isfinite(d); jj,ii=np.nonzero(side); jj,ii,d,q=jj[ok],ii[ok],d[ok],q[ok]; ww=w[q]*np.exp(-(d/(.085 if dep>.4 else .11))**2); k_=ww>.002; s.teth.append((jj[k_],ii[k_],ww[k_],dep,(sg*abs(vc) if lev else None),s.V[jj[k_],ii[k_]]))
UP=[(.55,.06,10,170,.18,.30,1),(1.45,.5,22,128,.08,.24,0),(3.0,1.2,4,176,.22,.42,0),(4.3,2.,70,140,.03,.10,0)]
LOW=[(.48,.08,-168,-12,.11,.20,0),(1.15,.45,-150,-20,.07,.20,0),(1.9,.8,-176,-4,.18,.34,0)]
def finish(s): # 松软区之外，把网格尺度的小抖动抹平
    G=gaussian_filter; E=s.P-s.A0; w=(1-sm((s.loose-.25)/.5))[...,None]; q=np.stack([np.concatenate([G(E[:s.m0+1,:,i],.16/s.h,mode='nearest'),G(E[s.m0+1:,:,i],.16/s.h,mode='nearest')]) for i in range(3)],-1); far=np.hypot(s.U/1.25,s.V)>2.6; w=w*far[...,None]; return s.A0+E*(1-w)+q*w
def opened(h=.05):
    """从闭着铺平的状态慢慢拉开，直到完全睁开、安定下来"""
    s=setup(h); k=int(round(.1/h)); s.run(0.,60*k,drive); [s.run(O,40*k,drive) for O in np.linspace(.05,1,20)]; return s.run(1.,200*k,drive)
