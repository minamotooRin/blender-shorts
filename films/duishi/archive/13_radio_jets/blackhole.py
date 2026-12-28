"""史瓦西黑洞与薄盘：对每条光线解零测地线，取它穿过盘面的各次交点；盘温按标准薄盘，颜色为黑体，含多普勒与引力红移。长度单位 GM/c²。"""
import sys, os; sys.path[:0]=[os.path.abspath(os.path.join(os.path.dirname(__file__),*['..']*3))]
import numpy as np
from numba import njit, prange
@njit(parallel=True,fastmath=True)
def table(bs,nphi,dphi):
    """r(b,φ)：光线从无穷远出发，转过 φ 角时的半径；落入视界后记 0，飞走后记负数"""
    o=np.zeros((len(bs),nphi),np.float32)
    for i in prange(len(bs)):
        u=1e-9; v=1./bs[i]; dead=0.
        for k in range(nphi):
            if dead==0.:
                for _ in range(4):
                    h=dphi/4; f=lambda q:3*q*q-q
                    k1u=v; k1v=f(u); k2u=v+.5*h*k1v; k2v=f(u+.5*h*k1u); k3u=v+.5*h*k2v; k3v=f(u+.5*h*k2u); k4u=v+h*k3v; k4v=f(u+h*k3u); u+=h/6*(k1u+2*k2u+2*k3u+k4u); v+=h/6*(k1v+2*k2v+2*k3v+k4v)
                    if u>.5: dead=1.; break
                    if u<=0: dead=-1.; break
            o[i,k]=0. if dead==1. else (-1. if dead==-1. else 1/u)
    return o
def planck(T): # 黑体在 610、550、465 纳米的相对亮度
    l=np.array([610e-9,550e-9,465e-9],np.float64); x=1.4388e-2/(l*np.maximum(T,200.)[...,None]); return (1/(l/550e-9)**5/(np.exp(np.minimum(x,80))-1)).astype(np.float32)
def image(X,Y,inc,T0,rin=6.,rout=60.,tex=None,spin=1.,bmax=None):
    """X,Y 为像面坐标，盘轴在竖直方向，inc 为视线与盘轴的夹角（度）。T0 为盘的峰值温度。返回 线性 RGB、剪影掩模、外侧偏折用的 b"""
    b=np.hypot(X,Y)+1e-6; bm=bmax or b.max()*1.01; bs=np.concatenate([np.linspace(.2,4.9,200),5.196+np.sign(np.linspace(-1,1,900))*np.abs(np.linspace(-1,1,900))**3*.35,np.linspace(5.56,bm,2200)]); bs=np.unique(bs); dphi=.01; nphi=int(3.3*np.pi/dphi); R=table(bs,nphi,dphi)
    i=np.radians(inc); al=np.arctan2(Y,X); rgb=np.zeros(b.shape+(3,),np.float32); cover=np.zeros(b.shape,np.float32); ib=np.interp(b,bs,np.arange(len(bs)))
    # 光线平面与盘面的交线：转过 φ0 后第一次相交，此后每隔 π 再交一次
    ph0=np.arctan2(np.cos(i),-np.sin(i)*np.sin(al))%np.pi
    for n in range(3):
        ph=ph0+n*np.pi; k=ph/dphi-1; i0=np.clip(ib.astype(int),0,len(bs)-2); fb=ib-i0; k0=np.clip(k.astype(int),0,nphi-2); fk=k-k0
        c=[R[i0,k0],R[i0+1,k0],R[i0,k0+1],R[i0+1,k0+1]]; ok=np.minimum.reduce(c)>0; r=((c[0]*(1-fb)+c[1]*fb)*(1-fk)+(c[2]*(1-fb)+c[3]*fb)*fk); hit=ok&(r>rin)&(r<rout)
        rr=np.where(hit,r,10.); Om=rr**-1.5; Lz=b*np.sin(i)*np.cos(al)*spin; g=np.sqrt(1-3/rr)/(1-Om*Lz); fx=np.clip(1-np.sqrt(rin/rr),0,None)/rr**3; rp=rin*49/36; T=T0*(fx/((1-np.sqrt(rin/rp))/rp**3))**.25*g
        # 盘面坐标，用来贴湍流
        x3=np.cos(al)*np.sin(ph); y3=np.sin(al)*np.sin(ph); z3=np.cos(ph); az=np.arctan2(y3*np.cos(i)-z3*np.sin(i),x3); sw=np.clip((az-np.pi+.9)/.9,0,1); sw=sw*sw*(3-2*sw); m=(tex(rr,az)*np.sqrt(1-sw)+tex(rr,az-2*np.pi)*np.sqrt(sw))/(np.sqrt(1-sw)+np.sqrt(sw)) if tex else 1.; e=planck(T)*(m*np.clip((rr-rin)/.4,0,1)*np.clip((rout-rr)/(.45*rout),0,1)**1.5)[...,None]; op=hit*np.clip((rout-rr)/(.3*rout),0,1)*.92
        rgb+=(1-cover)[...,None]*np.where(hit[...,None],e,0); cover=1-(1-cover)*(1-op)
    return rgb,b<5.196,cover
