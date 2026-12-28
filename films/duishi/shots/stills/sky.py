"""小笠原 2027-04-14 22:54 的夜空。北银极在天顶，所以高度角=银纬，方位沿地平线=银经，银河绕地平线一圈。
生成等距柱状贴图：X=银经, Y=银纬(-90..90)。"""
import sys, os; from pathlib import Path; D=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=shots(D)
import numpy as np
from shortkit.noise import *
def make(w=4096,seed=1,stars=True):
    h=w//2; l=(np.arange(w)+.5)/w*2*np.pi-np.pi; b=np.pi/2-(np.arange(h)+.5)/h*np.pi; L_,B=np.meshgrid(l,b)
    x,y,z=np.cos(B)*np.cos(L_),np.cos(B)*np.sin(L_),np.sin(B); T=Tex(1024,8,8)
    def n3(f,o=5,i=0): # 三平面近似，避免极点畸变
        return (fbm(T,x+3*i,y,f,o,i0=i)*z**2+fbm(T,y,z*2.2,f,o,i0=i+1)*x**2+fbm(T,x,z*2.2,f,o,i0=i+2)*y**2)
    bd=np.degrees(B); ld=np.degrees(L_); cl=np.exp(-(ld/38)**2)
    band=np.exp(-np.abs(bd+1.5*np.sin(L_))/(6.5+7*cl))*(.32+.95*cl+.12*np.exp(-((ld-80)/22)**2)+.10*np.exp(-((ld+70)/28)**2))+1.1*np.exp(-((ld/11)**2+(bd/8)**2)**.6)
    r=(1-np.abs(n3(4.,6,3)))**2; dust=np.exp(-np.abs(bd-1.2*np.sin(2*L_))/(3.2+2.5*cl))*np.clip(r*1.7-.25,0,2)*(.8+cl)+.25*np.clip(n3(2.,5,1),0,2)*np.exp(-np.abs(bd)/9)
    I=band*np.exp(.35*n3(3.,5,0)); col=np.stack([I*np.exp(-1.7*dust)*1.06,I*np.exp(-2.1*dust)*.96,I*np.exp(-2.7*dust)*.90],-1).astype(np.float32)
    col+=np.array([.010,.012,.015],np.float32) # 黄道光、气辉与弥散光
    if stars:
        rng=np.random.default_rng(seed); ns=60000; m=6.8-rng.exponential(1/(.51*np.log(10)),ns); p=np.exp(-.4*np.log(10)*(m-6.8)*1.0)
        sb=rng.uniform(-1,1,ns); near=rng.random(ns)<.45; sb[near]=np.clip(rng.laplace(0,.13,near.sum()),-1,1); sl=rng.uniform(0,2*np.pi,ns); t=rng.uniform(.25,1,ns)
        i=np.clip(((np.pi/2-np.arcsin(sb))/np.pi*h).astype(int),0,h-1); j=(sl/(2*np.pi)*w).astype(int)%w
        c=np.stack([1.25-.5*t,np.full(ns,1.),.62+.62*t],-1)*(.055*np.minimum(p,400))[:,None]/np.maximum(np.sqrt(1-sb**2),.05)[:,None]; np.add.at(col,(i,j),c.astype(np.float32))
    sea=bd<0; col[sea]=np.array([.0035,.0048,.0062])*(1+0*bd[sea][:,None]); return col
if __name__=='__main__':
    import cv2; c=make(2048); cv2.imwrite(sys.argv[1],(np.clip(1-np.exp(-c*2.5),0,1)**(1/2.2)*255)[...,::-1].astype(np.uint8))
