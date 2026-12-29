"""星海：从离开太阳系到俯瞰整个银盘，满天的星始终是同一片，每一颗都钉在银河里它自己的位置上。
分布没有特征尺度：越亮的星越稀。画面每宽一倍，原有的星一齐靠拢、变暗，更稀更亮的从画外补进来，所以疏密始终如一，没有哪一批在原地消失或冒出来。
最密的那几层是太阳系段的星空（solar_main.py 的 Sky），一直画到它们缩得看不见；它最稀的一层以外，由 field 的格子接着往外铺。
恒星的亮度有上限，所以格子也只铺到 TOP：画面宽过几千光年，再没有新的亮星进来，剩下的一路暗下去，散进盘面的辉光。
haze 是分辨不出单颗的星光。看得见的星总是那么多，看不见的却越来越多，所以它从无到有一直加上去，直到盘面自己的辉光（neb_disc.py）接过去。"""
import numpy as np, cv2, taichi as ti
from numba import njit
from shortkit import lens; from shortkit.lens import bbody
from shortkit.tix import *; from rnoise import *
from spin import rot
LY=9.4607e15
NEAR=20           # 太阳系段的星空留几层：最稀的一层铺四十光年，再稀的就是 field 的第 LOW 层
LOW,TOP=0,10      # 格子边长从 2^LOW 光年铺到 2^TOP 光年
GAIN=1.2
@njit(fastmath=True,cache=True)
def _cells(fw,ar,k,seed,n,out,cx,cy):
    """第 k 层：格子边长 2^k，每格 n 颗星；位置、光度、色温都由格子编号散列决定"""
    c=2.**k; i0=int(np.floor((cx-fw/2)/c)); i1=int(np.floor((cx+fw/2)/c)); j0=int(np.floor((cy-fw*ar/2)/c)); j1=int(np.floor((cy+fw*ar/2)/c)); q=0
    for j in range(j0,j1+1):
        for i in range(i0,i1+1):
            h=np.uint32(((i*73856093)^(j*19349663)^((k+64)*83492791)^(seed*2654435761))&0xffffffff)
            for m in range(n):
                v=[0.]*5
                for a in range(5):
                    h=np.uint32((h^(h>>np.uint32(16)))*np.uint32(0x45d9f3b)); h=np.uint32((h^(h>>np.uint32(16)))*np.uint32(0x45d9f3b)); h=np.uint32(h^(h>>np.uint32(16))); h=np.uint32(h+np.uint32(0x9e3779b9)); v[a]=(h&np.uint32(0xffffff))/16777216.
                if q<out.shape[0]:
                    out[q,0]=(i+v[0])*c; out[q,1]=(j+v[1])*c; out[q,2]=v[2]; out[q,3]=v[3]; out[q,4]=v[4]; q+=1
    return q
_buf=np.zeros((400000,5),np.float64)
CC=bbody(np.array([3000.,3400.,3900.,4500.,5300.,6200.,7600.,9500.,13000.,20000.]))
def field(o,fw,K,th=0.,O=(0.,0.),ts=None,gain=1.,seed=7,dens=10,lo=-7.6,blue=.7,front=.12,smax=1.):
    """把星画进 o。fw：画面宽（光年）；th、O：天空转过的角度、太阳所在处此刻的画面坐标（光年）；ts(X,Y)：该处的尘埃透过率和恒星疏密，没有就是一片清空。
    间距比画面宽几十倍的层也照样取：那里的星本来就在画面外，拉远时才从边缘进来，不会整层忽然出现"""
    H,W=o.shape[:2]; cx,cy=rot(-O[0],-O[1],-th); c_,s_=abs(np.cos(th)),abs(np.sin(th)); bw=fw*(c_+s_*H/W); ba=fw*(s_+c_*H/W)/bw; L=np.log2(fw); B=[]
    for k in range(max(int(np.floor(L+lo)),LOW),min(int(np.ceil(L))+6,TOP+1)):
        e=k-L; n=_cells(bw,ba,k,seed,dens,_buf,cx,cy); b=_buf[:n]
        if n==0: continue
        l=.16*b[:,2]**-1.22; f=2.**(1.62*min(e,-.6))*float(np.clip((e-lo)/1.4,0,1))*np.minimum(l,30.)*48*gain      # 间距越大的一层越亮；层内再按幂律拉开，最亮的比最暗的亮几百倍，免得满天都是一样大的点
        X,Y=rot(b[:,0],b[:,1],th); X=(X+O[0])/fw*W+W/2; Y=H/2-(Y+O[1])/fw*W; v=(f>1e-3)&(X>-W*.06)&(X<W*1.06)&(Y>-W*.06)&(Y<H+W*.06); X,Y,f,l,b=X[v],Y[v],f[v],l[v],b[v]; c=CC[np.clip(1.+(b[:,3]**(1.05-.5*blue))*9,0,9.99).astype(int)]*.86+.14
        if ts is not None and len(X): # 疏密跟着盘面走：星云状的星集里挤满，暗处疏落。最亮的那些星不挑地方，尘埃也只压暗它们一半：它们多半离得近
            t=np.clip(ts(X,Y),0,None); bb=lens.sm(1.2,7.,l)[:,None]; t[:,:3]+=(1-t[:,:3])*bb*.55; c=np.where((b[:,4]<front)[:,None],c*(.55+.45*t[:,:3]),c*t[:,:3]); u=np.modf(b[:,2]*7919.13+b[:,3]*331.7)[0]; q=np.clip(t[:,3],0,2.2); a=lens.sm(-.06,.24,q*1.05-u); f=f*(.35+.65*q)*(a+(1-a)*.6*bb[:,0])
        lens.stars(o,X,Y,c*(f*K*K)[:,None],.62*max(K,.6)); q=f>1.5; g=lens.sm(1.5,2.9,f[q])*f[q]; F=f[q]/5     # 亮星的光晕随亮度渐显渐隐
        if q.any(): lens.stars(o,X[q],Y[q],c[q]*(g*.40*K*K)[:,None],np.clip(1.9*K*F**.18,.7,5*K)); lens.stars(o,X[q],Y[q],c[q]*(g*.16*K*K)[:,None],np.clip(6*K*F**.2,1.5,22*K))
        q=f>17*gain; B.append((X[q],Y[q],c[q],f[q]))
    if B: # 星芒的长短和明暗都随星的亮度连续变化，没有名额，也就不会一帧里忽然消失
        X,Y,c,f=(np.concatenate(z) for z in zip(*B)); g=lens.sm(17.,38.,f/gain)
        if len(X): lens.spikes(o,X,Y,c*(f*g*.030)[:,None],np.clip(W*.0055*(f/20/gain)**.5*smax,1.5,W*.03)*(.35+.65*g),.75*max(K,.6))
    return o
@ti.data_oriented
class Haze:
    """分辨不出单颗的星光：成团的星云状星集，夹着暗的尘带。花纹钉在银河里，波长从几个像素到两三个画面宽都有；
    每一级花纹的深浅只看它与画面宽之比：刚比画面大时还是平的，缩进画面才慢慢显出来，再缩到几个像素就化开，所以拉到哪个尺度都有层次，又没有哪一级忽然出现"""
    def __init__(s,W,H): s.W,s.H=(W+1)//2,(H+1)//2; s.im=ti.Vector.field(3,ti.f32,(s.H,s.W))
    @ti.kernel
    def _d(s,fw:ti.f32,th:ti.f32,ox:ti.f32,oy:ti.f32,i0:ti.i32,i1:ti.i32):
        L=ti.log(fw)/.6931472; px=ti.log(fw/s.W*3.)/.6931472
        for y,x in s.im:
            p=rot2(v2((x+.5)/s.W-.5,(s.H/2-y-.5)/s.W)*fw-v2(ox,oy),-th); g=v2(0.,0.); a=0.; b=0.; d=0.
            for k in range(i1-i0): # 从大到小
                i=i1-1-k; l=ti.pow(2.,ti.cast(i,ti.f32)); e=ti.cast(i,ti.f32)-L; A=ti.pow(2.,.72*ti.min(e,0.))*ss(1.7,-.5,e)*ss(-.3,1.2,ti.cast(i,ti.f32)-px); q=rot2((p+g)/l,ti.cast(i,ti.f32)*1.3); n=noise2(q+v2(3.1,.7),611+2*i); m=noise2(q+v2(.4,5.9),612+2*i); a+=A*n; b+=A*m; d+=A*noise2(q*1.7+v2(8.2,2.6),811+i); g+=v2(n,m)*(l*.34*ss(1.7,-.5,e))
            lane=ti.exp(-(d/.30)**2)*ss(-.9,.5,b); c=ti.exp(1.25*a)*(1-.62*lane); w=ss(-.7,.8,b+.3*a); s.im[y,x]=(v3(.60,.74,1.04)*(1-w)+v3(1.02,.82,.62)*w)*c*.72
    def draw(s,W,H,fw,th=0.,O=(0.,0.)): # 平均亮度约为 1
        L=np.log2(fw); s._d(fw,th,float(O[0]),float(O[1]),int(np.floor(L-np.log2(s.W/3.)-.4)),int(np.ceil(L+1.7))); return cv2.resize(s.im.to_numpy(),(W,H),interpolation=cv2.INTER_CUBIC)
def shutter(w):
    """快门开多久（以别处为 1）：满画面都是星的时候开得短，每颗才是一粒尖锐的光，不是一道道短划。随画面宽慢慢变短、再慢慢变回来，换段的地方不会忽然一糊"""
    q=lambda a,b:lens.sm(np.log(a),np.log(b),np.log(w)); return float(1-.4*(q(3e16,8e17)-q(1.2e20,8.5e20)))
TAPS=12          # 变焦模糊取几格平均：取得密，星点才是一道连着的短划；数目固定，快门长短变化时清晰度也不会跳一格
def shoot(s,t):
    """星云、旋臂两段的一格"""
    f=s.ctx.film; T=s.shot['t0']+t; w=f.width(T); d=.25/s.ctx.fps*getattr(s,'rate',1.)*shutter(w); return lens.zoomblur(np.asarray(s.frame(t,w),np.float32),f.width(T+d)/f.width(T-d),TAPS)
def level(w): return float(np.interp(np.log10(w),*LEVEL))
LEVEL=((14.08,15.4,15.9,17.0,17.6,18.1,19.0,19.8,20.4),(0.,.0044,.0086,.0096,.0118,.0138,.0140,.0130,0.))      # 画面宽（米，对数）→ 弥散星光的亮度：一路往上加，最后让给盘面自己的辉光
