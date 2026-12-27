"""宇宙全貌：碗壁从四面收拢，可观测宇宙合成一个完整的圆，周围只剩黑暗。与“宇宙网”是同一台往后退的镜头，画法在 cosmos.py；终点的画面宽是 cosmos.FULL。
Disc 是先前定稿的圆盘底图（sims/web_disc.py），现在只有尾声还用它。"""
import numpy as np, cv2
from shortkit.lens import blur; from shortkit.paths import cache; from localgroup import make
LOOK={'universe':{'ev':.35,'contrast':1.15,'sat':1.1}}
SIMS={'wall500':{'script':'sims/nbody.py','args':['320','480','500','30','23','{cache}/wall500.npz','wall'],'makes':'wall500.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'cosmos_points':{'script':'sims/cosmos_points.py','args':['{cache}/wall500.npz','{cache}/web500.npz','{cache}/cosmos_points.npz'],'makes':'cosmos_points.npz','needs':['wall500','web500']}}
FILL=.96; RC=13884.4; DIAM=np.pi*RC   # 圆直径占画面高、最后散射面距离与 180 度的弧长（兆秒差距）
class Disc:
    """定稿的圆盘。full(): 与样张逐像素相同；at(): 任意大小"""
    def __init__(s,W,H,pts=0):
        s.W,s.H=W,H; s.DIAM=DIAM; I=np.load(cache('duishi')/'web_disc.npz')['I'].astype(np.float32); s.n=I.shape[0]; s.mip=[I]; q=s.n//4; s.m0=float(I[q:-q,q:-q].max(-1).mean()); s.S=int(round(H*FILL))
        while s.mip[-1].shape[0]>200: s.mip.append(cv2.resize(s.mip[-1],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
        if pts:
            r=np.random.default_rng(5); l=I.max(-1); p=np.maximum(l-.03,0)**1.25; c=np.cumsum(p.ravel(),dtype=np.float64); q=np.searchsorted(c,r.random(pts)*c[-1]).clip(0,p.size-1); s.x=((q%s.n+r.normal(.5,.75,pts))/s.n-.5).astype(np.float32); s.y=((q//s.n+r.normal(.5,.75,pts))/s.n-.5).astype(np.float32); col=I.reshape(-1,3)[q]; s.c=(col/(col.max(-1,keepdims=True)+1e-6)*(np.minimum(r.pareto(1.6,pts)*.5+.18,9)*np.minimum(l.ravel()[q],1.2)**.35)[:,None]).astype(np.float32)
    def glow(s,o): b=np.minimum(o,5); return o+blur(b,s.W*.010)*.07+blur(b,s.W*.045)*.07
    def full(s,I=None,glow=True):
        o=np.zeros((s.H,s.W,3),np.float32); y,x=(s.H-s.S)//2,(s.W-s.S)//2; o[y:y+s.S,x:x+s.S]=cv2.resize(s.mip[0] if I is None else I,(s.S,s.S),interpolation=cv2.INTER_AREA); return s.glow(o) if glow else o
    def at(s,D): # D: 圆的直径（像素）
        m=0
        while m+1<len(s.mip) and s.mip[m+1].shape[0]>=2*D*.98: m+=1
        a=s.mip[m]; n=a.shape[0]; k=2 if D<1.6*s.n else 1; W,H=s.W*k,s.H*k; z=D*k/n; M=np.array([[z,0,W/2-.5-(n/2-.5)*z],[0,z,H/2-.5-(n/2-.5)*z]]); o=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR if z<1.2 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT); return np.maximum(cv2.resize(o,(s.W,s.H),interpolation=cv2.INTER_AREA) if k>1 else o,0)
    def dust(s,D):
        x=s.x*D+s.W/2-.5; y=s.y*D+s.H/2-.5; m=(x>1)&(x<s.W-2)&(y>1)&(y<s.H-2); x,y,c=x[m],y[m],s.c[m]; i,j=x.astype(np.int32),y.astype(np.int32); u,v=x-i,y-j; n=s.W*s.H; o=np.zeros((n,3),np.float32)
        for di,dj,w in ((0,0,(1-u)*(1-v)),(1,0,u*(1-v)),(0,1,(1-u)*v),(1,1,u*v)):
            q=(j+dj)*s.W+i+di
            for k in range(3): o[:,k]+=np.bincount(q,w*c[:,k],n)
        o=o.reshape(s.H,s.W,3); return o*.72+blur(o,1.6*max(s.W/1920,.4))*.55
