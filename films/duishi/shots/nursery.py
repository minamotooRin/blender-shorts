"""恒星托儿所：主曝光从太阳周围一百光年拉远到两千五百光年，猎户座星云在段尾从左侧入画。
特写是金牛座分子云的一小片：湍流把气体压成细丝，细丝在自身引力下收拢成核，五颗新星依次点燃，各自照亮并吹开周围的气体，随后缩回它在主画面里的真实位置。
银幕 1 秒约 50 万年。恒星形成的次序和形态是数值模拟与观测的共识，具体形状由程序生成。"""
import numpy as np, cv2, taichi as ti
from shortkit import lumen, lens; from shortkit.lens import C, bbody; from shortkit.stage import Shot
from shortkit.tix import *; from rnoise import *; from neb_volume import NebVol, clarity; from neb_disc import Disc, starfield, POS, LY; from closeup import Closeup, defocus, over
LOOK={'nursery':{'ev':.35,'contrast':1.12,'sat':1.08}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'}}
sm=lambda a,b,x:float(lens.sm(a,b,x))
# 新星：点燃时刻（对准配乐），位置（光年），光度，色温
BORN=[(2.0,-2.6,1.9,1.2,1.0,7800),(3.4,6.4,-2.2,-.8,1.25,11000),(4.6,-9.5,-4.2,.6,1.0,6800),(5.4,4.2,6.2,1.0,1.5,15000),(6.0,-.6,-1.4,-1.6,2.2,24000)]
@ti.data_oriented
class Taurus(NebVol):
    FINE=.62
    def __init__(s,*a,**k):
        super().__init__(*a,**k); s.st=ti.Vector.field(4,ti.f32,len(BORN)); s.cv=ti.field(ti.f32,len(BORN)); s.core=ti.field(ti.f32,len(BORN)); s.wg=ti.Vector.field(3,ti.f32,s.hs); s.bx=ti.Vector.field(3,ti.f32,2); s.st.from_numpy(np.array([(x,y,z,0) for _,x,y,z,_,_ in BORN],np.float32))
    def fill(s,fw,T,cx,cy): s.warp(fw,T,cx,cy); s._fill(fw,T,cx,cy)
    @ti.func
    def pull(s,p): # 引力收缩：坐标向各个核靠拢，越近收得越紧
        q=p
        for i in range(s.st.shape[0]): d=p-v3(s.st[i][0],s.st[i][1],s.st[i][2]); r=d.norm()+1e-4; q+=d/r*ti.min(r*.55,1.9*s.core[i]*ti.exp(-r/4.5))
        return q
    @ti.kernel
    def warp(s,fw:ti.f32,T:ti.f32,cx:ti.f32,cy:ti.f32): # 平缓的湍流位移，半分辨率算好再插值
        n=ti.Vector(s.hs); s.bx[0]=s.box(fw); s.bx[1]=v3(cx,cy,0.)
        for I in ti.grouped(s.wg): q=s.pull(((I.cast(ti.f32)+.5)/n-.5)*s.box(fw)+v3(cx,cy,0.)); s.wg[I]=v3(fbm3(q*.055+v3(0.,T*.010,0.),11,5),fbm3(q*.055+v3(4.,1.,T*.012),13,5),fbm3(q*.055+v3(1.,7.,2.),15,5))
    @ti.func
    def rho(s,p,T,px):
        q=s.pull(p); cav=1.; cr=0.; rim=0.
        for i in range(s.st.shape[0]):
            c=v3(s.st[i][0],s.st[i][1],s.st[i][2]); d=p-c; r=d.norm()+1e-4; k=s.core[i]; cr+=k*ti.exp(-(r/(1.05-.45*k))**2)*1.1
            if s.cv[i]>1e-4 and r<s.cv[i]*3.2: # 星风吹开的空腔
                ax=v3(ti.cos(i*2.1+.6),ti.sin(i*2.1+.6),.35*ti.sin(i*4.)).normalized(); ca=ti.abs(d.dot(ax)/r); R=s.cv[i]*(.22+1.05*ca*ca)*(1+.50*fbm3(d/r*1.8+v3(i*3.1,0.,0.),91+i,3)); cav*=ss(R*.72,R*1.08+1e-3,r); rim+=ti.exp(-((r-R*1.12)/(R*.16+.05))**2)*.55*sat(s.cv[i])
        # 细丝：沿磁场方向拉长的窄脊，粗细两级，外面只有一层薄得透出星光的纱
        w=s.samp(s.wg,(p-s.bx[1])/s.bx[0]+.5); g=q+w*7.; l=g[0]*.80+g[1]*.60; n=g[1]*.80-g[0]*.60
        f=ridge3(v3(l*.034+2.7,n*.074+.4,g[2]*.075),17,4,.50); g2=ridge3(v3(l*.075+n*.02,n*.21,g[2]*.20)+w*.9+v3(3.,0.,1.),23,5,.58); g3=ridge3(v3(n*.10,l*.17,g[2]*.16)+w*.7+v3(6.,2.,1.),27,5,.55); b=ss(.22,.80,.5+.62*fbm3(q*.032+w*.5,29,4))
        e=ti.exp(-((p[0]/46.)**2+(p[1]/27.)**2)**2)*ti.exp(-(p[2]/12.)**2); F=ti.pow(sat(f),3.4); d=(F*1.35+ti.pow(sat(g2),3.6)*(.25+1.1*F)*1.1+ti.pow(sat(g3),4.)*.55)*b+.10*b
        return ((d+cr*(.3+.9*g2))*cav+rim*(d*1.5+.10))*e
class Nursery(Shot):
    def setup(s):
        lumen.init(); s.d=Disc(s.ctx); s.v=Taurus(s.W,s.H,s.K,depth=.46); s.cu=Closeup(size=42*LY,width=[(-.5,17*LY),(3.4,30*LY),(6.4,58*LY)],place=[(-.5,.0,.0),(6.4,.0,.0)],show=(.05,1.15),home=(6.35,7.55),flux=2.5,spark=(.9,.95,1.1),path=2.)
    def close(s,q,t):
        fw=q.width/LY; ox,oy=(s.W/2-q.cx)/s.W*fw,(q.cy-s.H/2)/s.W*fw; T=t; L=[]; cv=[]; co=[]
        for i,(tb,x,y,z,I,Te) in enumerate(BORN):
            on=sm(-.02,.16,t-tb)*(1+1.6*np.exp(-max(t-tb,0)/.30)); a=max(t-tb,0.); cv.append(3.4*I**.5*(1-np.exp(-a/1.5))); co.append(sm(-3.6,0.,t-tb)*(1-.6*sm(0,1.2,t-tb))); warm=.22*sm(-1.4,-.05,t-tb)*(1-on*.5)
            L.append((x,y,z,(on*1.55*I if t>tb-.05 else 0)+warm*.8,tuple(bbody(np.array([Te if t>tb else 2200.]))[0]),2.6+2.4*I))
        L.append((26.,30.,34.,.62,(1.0,.90,.80),60.)); s.v.cv.from_numpy(np.array(cv,np.float32)); s.v.core.from_numpy(np.array(co,np.float32))
        im,tr=s.v.render(fw,T,L,sg=84*fw/26,amb=1.7,ion=.55,er=.66,det=.46,cx=ox,cy=oy,ms=.13); im=clarity(im,tr,s.W,.45)
        bg=np.zeros_like(im); bg=starfield(bg,fw,np.dstack([tr**1.1,np.ones(tr.shape[:2],np.float32)]),seed=21,gain=2.3,K=s.K,cx=ox,cy=oy,dens=8,front=.16,smax=.6); o=im+bg+C(.0030,.0036,.0058)
        # 新星本身
        X=np.array([(b[1]-ox)/fw*s.W+s.W/2 for b in BORN]); Y=np.array([s.H/2-(b[2]-oy)/fw*s.W for b in BORN]); f=np.array([sm(-.02,.10,t-b[0])*(1+2.2*np.exp(-max(t-b[0],0)/.22))*b[4] for b in BORN]); c=bbody(np.array([b[5] for b in BORN],float)); k=(30./max(fw,12))**.45
        lens.stars(o,X,Y,c*(f*150*s.K**2*k)[:,None],1.15*max(s.K,.55)); lens.stars(o,X,Y,c*(f*260*s.K**2*k)[:,None],6*s.K*k); lens.stars(o,X,Y,c*(f*500*s.K**2*k)[:,None],26*s.K*k); i=f>.02
        if i.any(): lens.spikes(o,X[i],Y[i],c[i]*(f[i]*.55)[:,None],np.minimum(s.W*.0125*np.sqrt(f[i]),s.W*.03),.8*max(s.K,.6))
        g=lens.grid(s.W,s.H,fw,ox,oy); e=np.sqrt((g[0]/38.)**2+(g[1]/22.)**2); mk=1-lens.sm(.62,1.05,e)*sm(0,.12,q.u); return o,mk*(1-tr.mean(-1)*lens.sm(.02,.35,q.u)),mk[...,None]
    def frame(s,t,w):
        T=s.shot['t0']+t; x,y=POS['taurus']; q=s.cu.at(t,w,(x*LY,y*LY),s.W,s.H,s.ctx.fps); hid=q is not None and q.u<=0 and q.alpha>=1; m=np.zeros((s.H,s.W,3),np.float32) if hid else orion(s.d.draw(w,T,stars=1.),w,s.K,T)     # 特写铺满时主曝光完全被挡住，不必画
        if q is None or q.done: return m
        q.disc=1.; col,cov,mk=s.close(q,t); a=float(np.clip(q.alpha,0,1))*(1-sm(.72,1.,q.u)); main=defocus(m,6*s.K*q.focus,1-.45*q.focus); cov=(cov*a)[...,None]; k=sm(.02,.35,q.u); sec=col*cov*(1-k)+(col-C(.003,.0036,.0058))*a*k*mk; return main*(1-cov)+sec
def orion(o,w,K,T):
    """猎户座星云：约 24 光年，嵌在一团长约四百光年的分子云里；四合星照亮一个向外敞开的空洞"""
    H,W=o.shape[:2]; fw=w/LY; x,y=POS['orion']; X=(x/fw+.5)*W; Y=H/2-y/fw*W; r=12/fw*W
    if X<-6*r-W*.2: return o
    f=min(1.,(2.4e19/w)**.8); c=C(.70,.95,1.12); n=22; a=np.arange(n)*2.399; q=np.sqrt((np.arange(n)+.5)/n); h=np.modf(np.sin(np.arange(n)*78.233+1.7)*43758.5)[0]%1.; rx,ry=X+r*2.3*q*np.cos(a)*(.6+.8*h)+r*.7,Y+r*1.9*q*np.sin(a)*(.6+.8*h)+r*.5; m=np.clip(1.25-q-.3*h,0,1)[:,None]; g=(5+20*h*(1-q))[:,None]*(r/K/9.)**1.2*f*K*K*1.6; lens.stars(o,rx,ry,(c*m+C(1.05,.44,.26)*(1-m))*g,np.maximum(r*(.30+.42*q*(1-h*.5)),.7)); lens.stars(o,[X,X+.5*r,X-.4*r],[Y,Y+.3*r,Y+.45*r],np.array([c*46,c*16,c*12])*K*K*f,1.0*max(K,.6)); lens.spikes(o,[X],[Y],[c*.7*f],W*.017,.8*max(K,.6)); return o
make=Nursery
