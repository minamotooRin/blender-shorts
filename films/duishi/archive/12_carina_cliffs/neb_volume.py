"""星云体积渲染：粗的密度场和光照放在三维网格里，逐像素行进时再用带细节限制的噪声侵蚀边缘，所以轮廓锐到像素。
尘埃对三色的消光不同（蓝光最难穿过），输出的透过率用来压暗、压红后面的恒星。
颜色对应近红外映射到可见光：电离的表面是青白到钢蓝，尘埃是琥珀到红褐。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens
from shortkit.tix import *; from rnoise import *; from neb_tex import Tex3
def clarity(im,tr,W,g=.6):
    """多尺度局部对比（天文图像常用的高动态压缩）：只在尘埃里做，不在天空上留光晕"""
    L=im.mean(-1)+1e-3; a=1-tr.mean(-1); G=lambda x,s:cv2.GaussianBlur(x,(0,0),s); r=np.ones_like(L)
    for q,k in ((.030,g),(.0085,g*.8),(.0028,g*.6)): m=G(a,W*q)+1e-2; b=G(L*a,W*q)/m+1e-3; r*=np.clip(L/b,.25,3.)**k
    return im*(1+(r-1)*np.clip(a*1.3,0,1))[...,None]
@ti.data_oriented
class NebVol:
    """每条视线只在有尘埃的那一段里行进，细节噪声查贴图，所以步数和单步都省。子类给出 rho(p,T)（粗密度，p 以画面宽为 1 的世界坐标，已乘 s.sc）。画面宽在世界坐标里是 fw"""
    NL=6; STEPS=76; FINE=.75
    def __init__(s,W,H,K,depth=.42,n=None):
        s.W,s.H=W,H; n=n or int(320*float(np.clip(K,.45,1.5))); s.dp=depth; s.sh=(n,int(n*9/16*1.0),max(int(n*depth),24)); s.hs=tuple(max(v//2,2) for v in s.sh)
        s.d=ti.field(ti.f32,s.sh); s.dh=ti.field(ti.f32,s.hs); s.l=ti.Vector.field(s.NL,ti.f32,s.hs); s.lp=ti.Vector.field(4,ti.f32,s.NL); s.lc=ti.Vector.field(4,ti.f32,s.NL)   # 光源位置+强度；颜色+衰减半径
        s.im=ti.Vector.field(3,ti.f32,(H,W)); s.tr=ti.Vector.field(3,ti.f32,(H,W)); s.M=1.16; s.t=Tex3(); s.rg=ti.Vector.field(2,ti.f32,s.sh[:2])
    @ti.func
    def samp(s,f,q): # q: 0..1 网格坐标
        n=ti.Vector([f.shape[0],f.shape[1],f.shape[2]]); x=q*n-.5; i=ti.floor(x).cast(ti.i32); w=x-i; r=f[0,0,0]*0.
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=(w[0] if a else 1-w[0])*(w[1] if b else 1-w[1])*(w[2] if c else 1-w[2])*f[ti.max(ti.min(i+ti.Vector([a,b,c]),n-1),0)]
        return r
    @ti.func
    def box(s,fw): return v3(fw*s.M,fw*s.M*s.H/s.W,fw*s.dp)
    def fill(s,fw,T,cx,cy): s._fill(fw,T,cx,cy)
    @ti.kernel
    def _fill(s,fw:ti.f32,T:ti.f32,cx:ti.f32,cy:ti.f32):
        n=ti.Vector(s.sh); B=s.box(fw)
        for I in ti.grouped(s.d): p=((I.cast(ti.f32)+.5)/n-.5)*B+v3(cx,cy,0.); s.d[I]=ti.max(s.rho(p,T,fw/s.sh[0]),0.)
        for I in ti.grouped(s.dh):
            v=0.
            for a,b,c in ti.static(ti.ndrange(2,2,2)): v+=s.d[ti.min(I*2+ti.Vector([a,b,c]),n-1)]
            s.dh[I]=v/8
        for i,j in s.rg: # 这一列有尘埃的深度范围（连同四邻，插值时不漏）
            a=n[2]; b=-1
            for u,v in ti.ndrange((-1,2),(-1,2)):
                x=ti.max(ti.min(i+u,n[0]-1),0); y=ti.max(ti.min(j+v,n[1]-1),0)
                for k in range(n[2]):
                    if s.d[x,y,k]>.02: a=ti.min(a,k); b=ti.max(b,k)
            s.rg[i,j]=v2(ti.max(a-1.,0.)/n[2],ti.min(b+2.,1.*n[2])/n[2]) if b>=0 else v2(1.,0.)
    @ti.kernel
    def light(s,fw:ti.f32,sg:ti.f32,cx:ti.f32,cy:ti.f32,nl:ti.i32,ms:ti.f32):
        n=ti.Vector(s.hs); B=s.box(fw); c0=v3(cx,cy,0.)
        for I in ti.grouped(s.l):
            p=((I.cast(ti.f32)+.5)/n-.5)*B; o=s.l[I]*0.
            for k in range(nl):
                if s.lp[k][3]>1e-5:
                    L=v3(s.lp[k][0],s.lp[k][1],s.lp[k][2])-c0-p; D=L.norm()+1e-6; L/=D; tau=0.; m=22; e=ti.min(D,fw*.9); t=0.
                    for j in range(m):
                        dt=e/m*(.35+1.3*(j+.5)/m); q=(p+L*(t+dt*.5))/B+.5; t+=dt
                        if q.min()<0. or q.max()>1.: break
                        tau+=s.samp(s.dh,q)*dt
                    x=tau*sg/fw; o[k]=ti.exp(-x)+ms*ti.exp(-x*.25)
            s.l[I]=o
    @ti.kernel
    def march(s,fw:ti.f32,T:ti.f32,sg:ti.f32,cx:ti.f32,cy:ti.f32,nl:ti.i32,amb:ti.f32,ion:ti.f32,er:ti.f32,det:ti.f32):
        B=s.box(fw); px=fw/s.W; dz=B[2]/s.STEPS; k5=sat(1.6-px*det*5.3*3.2*8.)
        for y,x in s.im:
            j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); P=v2((x+.5)/s.W-.5,(s.H/2-y-.5)/s.W)*fw; Tr=v3(1.,1.,1.); C=v3(0.,0.,0.)
            I=ti.floor(v2((P[0]/B[0]+.5)*s.sh[0],(P[1]/B[1]+.5)*s.sh[1])).cast(ti.i32); rg=s.rg[ti.max(ti.min(I[0],s.sh[0]-1),0),ti.max(ti.min(I[1],s.sh[1]-1),0)]; k0=ti.cast(ti.floor((1-rg[1])*s.STEPS),ti.i32); k9=ti.cast(ti.ceil((1-rg[0])*s.STEPS),ti.i32)
            wa=s.t.at(v3((P[0]+cx)*.8-(P[1]+cy)*.6,(P[1]+cy)*.8+(P[0]+cx)*.6,.4/det)*det*.37); wb=s.t.at(v3((P[0]+cx)*.5+(P[1]+cy)*.87,(P[1]+cy)*.5-(P[0]+cx)*.87,.9/det)*det*.9); wr=v3(wa[1],wb[1]*.6,0.)*.24     # 查表坐标先弯一弯，方向就不整齐
            for k in range(k0,k9): # 步子固定在世界坐标里，和别的视线对齐
                z=B[2]/2-(k+.2+.6*j)*dz; p=v3(P[0],P[1],z); q=p/B+.5; d=s.samp(s.d,q)
                if d>.02:
                    g=p+v3(cx,cy,0.); u=g*det+wr; h=s.t.at(v3(u[0]*.8+u[1]*.6,u[1]*.8-u[0]*.6,u[2]*.62+.3))[0]*.62+.38*(.5+.5*s.t.at(v3(u[0]*.6-u[1]*.8+1.3,u[1]*.6+u[0]*.8,u[2]*.40+.7)*5.3)[1]*k5); d=d*(1.35-er*.35)-er*(.92-h)*(1.25-.5*sat(d)); d*=.30+1.5*h*h
                    if d>0.:
                        k1=s.t.at(v3(u[0]*.8+u[1]*.6,(u[1]*.8-u[0]*.6)*2.1,u[2]*.8)*2.3+h*1.6)[0]; d*=(1-s.FINE)+s.FINE*2.9*ti.pow(sat(k1),2.6)
                        L=s.samp(s.l,q); dt=d*sg*dz/fw; a=v3(1-ti.exp(-dt*.55),1-ti.exp(-dt*1.),1-ti.exp(-dt*1.6)); src=v3(.050,.037,.032)*amb
                        for i in range(nl):
                            if s.lp[i][3]>1e-5:
                                D=(v3(s.lp[i][0],s.lp[i][1],s.lp[i][2])-g).norm(); R=s.lc[i][3]; f=s.lp[i][3]/(1+(D/R)**2); c=v3(s.lc[i][0],s.lc[i][1],s.lc[i][2]); src+=L[i]*f*c*v3(.98,.50,.235); e=ti.pow(L[i],3.)*f; C+=Tr*c*v3(.62,.92,1.06)*(e*ion*ti.exp(-d*2.0)*(1-ti.exp(-dt*2.2))*.42)
                        C+=Tr*a*src; Tr*=1-a
                        if Tr[0]<.006: break
            s.im[y,x]=C; s.tr[y,x]=Tr
    @ti.func
    def rho(s,p,T,px): return 0.
    def lights(s,L): # [(x,y,z,强度,(r,g,b),半径)]
        a=np.zeros((s.NL,4),np.float32); c=np.zeros((s.NL,4),np.float32)
        for i,(x,y,z,I,rgb,R) in enumerate(L[:s.NL]): a[i]=(x,y,z,I); c[i]=(*rgb,R)
        s.lp.from_numpy(a); s.lc.from_numpy(c); return min(len(L),s.NL)
    def render(s,fw,T,L,sg=26.,amb=1.,ion=1.,er=.8,det=None,cx=0.,cy=0.,ms=.12):
        n=s.lights(L); s.fill(fw,T,cx,cy); s.light(fw,sg,cx,cy,n,ms); s.march(fw,T,sg,cx,cy,n,amb,ion,er,det or 9./fw); return s.im.to_numpy(),s.tr.to_numpy()
