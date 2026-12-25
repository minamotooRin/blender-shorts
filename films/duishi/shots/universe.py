"""宇宙全貌：透视第一次出现。此前每一层都是正交平面；从这里起，画面到中心的距离就是视线偏离光轴的角度（等距投影），两种画法在小角度上完全一致，所以没有接缝。
光圈收小、景深打开，薄薄一层网后面的整个纵深一起变清楚；180 度的天球收成一个圆，第 7 秒起就是定稿样张，只剩极慢的明暗呼吸。
圆盘底图由 web_disc.py 执行样张 s34_universe.py 得到；拉远途中底图被放大，细节由按同一密度撒下的一百六十万个星系补足，到定格前全部融进底图。"""
import numpy as np, cv2
from shortkit import lens; from shortkit.lens import C, blur; from shortkit.stage import Shot; from shortkit.paths import cache
from web_core import Web, MPC, S
LOOK={'universe':{'ev':.5,'contrast':1.18}}
SIMS={'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']},
 'shell2160':{'script':'sims/webshell.py','args':['2160','{cache}/shell2160.npz'],'env':{'DIST':'80,130,210,330,520,850,1400','TH':'14,15,17,20,24,28,34'},'makes':'shell2160.npz'},
 'web_disc':{'script':'sims/web_disc.py','args':['{cache}/shell2160.npz','{cache}/web_disc.npz'],'env':{'GAM':'2.75','GAS':'.30','HALO':'.45','NP':'.011','PA':'.12','GN':'.95','LW':'1.15,1.0,.72,.44,.26,.16,.09'},'makes':'web_disc.npz','needs':['shell2160']}}
FILL=.96; RC=13884.4; DIAM=np.pi*RC; POS=(-796.6,716.2)   # 圆直径占画面高、最后散射面距离与 180 度的弧长（兆秒差距）、TON 618 的位置
class Disc:
    """定稿的圆盘。full(): 与样张逐像素相同；at(): 任意大小"""
    def __init__(s,W,H,pts=0):
        s.W,s.H=W,H; I=np.load(cache('duishi')/'web_disc.npz')['I'].astype(np.float32); s.n=I.shape[0]; s.mip=[I]; s.S=int(round(H*FILL))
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
class Universe(Shot):
    def setup(s):
        s.web=Web(s.ctx,lists=(),far=('far0','far1')); s.d=Disc(s.W,s.H,1600000); s.fin=None; f=s.ctx.film; t0=s.shot['t0']; s.w0=np.log(f.width(t0+.5)/MPC); s.v0=(np.log(f.width(t0+.5))-np.log(f.width(t0+.4)))/.1; s.w1=np.log(DIAM/FILL*s.W/s.H)
    def eff(s,t): # 有效画面宽（兆秒差距）：0.5 秒前跟全片，之后平滑收到圆装满画面
        if t<=.5: return s.ctx.film.width(s.shot['t0']+t)/MPC
        T=6.5; x=min((t-.5)/T,1.); return float(np.exp(s.w0+(s.w1-s.w0)*(10*x**3-15*x**4+6*x**5)+s.v0*T*(x-6*x**3+8*x**4-3*x**5)))
    def main(s,t,w):
        W,H,K=s.W,s.H,max(s.W/1920,.4)
        if t>=7:
            if s.fin is None: s.fin=s.d.full()
            return s.fin*(1+.018*np.sin(np.pi*min(t-7,5.)/2.5))
        k=S(np.log(5600),np.log(13500),np.log(w)); D=DIAM/w*W; o=np.zeros((H,W,3),np.float32)
        if k<1:
            o=np.ascontiguousarray(s.web.depth(s.web.map(w),w,t),np.float32); from ton618 import RED; x,y=POS[0]/w*W+W/2,H/2-POS[1]/w*W; c=C(1.,.30,.12)*RED*K*K; lens.stars(o,[x],[y],[c],.8*max(K,.55)); lens.stars(o,[x],[y],[c*.55],3.2*K)
            o*=1-k
        if k>0:
            I=s.d.at(D); h=1-S(np.log(3.2e4),np.log(7.6e4),np.log(w)); g=min(D*D*.785/1.6e6*1.5,9.)
            if h>1e-3: u=s.d.dust(D)*(.11*h*g); I=I*(1-.30*h)+u/(1+u.max(-1,keepdims=True)/1.5)
            a=S(6.45,7.,t); I=I*(1-a)+s.d.full(glow=False)*a if a>0 else I; r=8*K*(1-k)**1.5; I=blur(I,r) if r>.3 else I; o+=s.d.glow(I)*k
        return o
    def shoot(s,t):
        d=.25/s.ctx.fps; a,b=s.eff(t-d),s.eff(t+d); o=s.main(t,s.eff(t)); return (lens.zoomblur(o,b/a) if b/a>1.0002 else o).astype(np.float32)
    def frame(s,t,w): return s.main(t,s.eff(t))
make=Universe
