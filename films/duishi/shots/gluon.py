"""夸克与胶子。真空作用量密度的团块照格点量子色动力学的样子画：三个独立规范场分量的平方和，随时间连续翻涌。
夸克之间的通量管把真空涨落排开，留下安静的 Y 形通道；一个夸克被拉远，通道里的场绷成一束，断开处生出一对新的夸克。
段尾曝光变长，涨落平均掉，质子只剩一团柔和的密度，交给下一段的原子核。长度单位：飞米。"""
import numpy as np, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
LOOK={'gluon':{'ev':.1,'contrast':1.18}}
@ti.data_oriented
class Vacuum(Lines):
    @ti.func
    def strand(s,P,A,B,R,q,h_,T): # 绷紧的场：一束互相缠绕的细丝，两端散开
        c=B-A; l=c.norm(); k=h_*l; r=P-A-c*h_; c/=ti.max(l,1e-6); u=v3(1.,0.,0.); v=v3(0.,1.,0.)
        if l>.01: u=c.cross(v3(0.,0.,1.)).normalized(); v=c.cross(u)
        h=rot2(v2(r.dot(u),r.dot(v))/R,k*3.2+T*.5); fb=n3(v3(h[0]*4.6,h[1]*4.6,k*2.2-T*.6),77)+.45*n3(v3(h[0]*10.,h[1]*10.,k*4.-T),78); o=.22+.16*(1-sat(ti.min(k,l-k)/.14))
        e=ti.exp(-(q/o)**2)*ti.pow(sat(.42+.95*fb),2.2)*2.4*(.22/o)**1.5
        if l<.01: e=ti.exp(-(q/.42)**2)*.9 # 夸克本身：一粒柔和的浓点
        return e
    @ti.func
    def act(s,p,px): # 作用量密度（未减阈值）与归一化的管距离
        L,T,w=s.P[0],s.P[1],s.P[2]; f=v4(0.,0.,0.,0.)
        for c in range(4):
            if c<1: f[3]=zoomz(p+v3(.3,.7,.1),L,4100,T*.5,-3.,1.,1.1,px,s.P[7])
            else: f[c-1]=zoomz(p+f[3]*v3(.05,-.04,.03)+c*v3(.31,.17,.23),L,31*c,T*(.8+.2*c),-5.,0.,.62,px,s.P[7])
        a=(f[0]*f[0]+f[1]*f[1]+f[2]*f[2])*3.4; P=p*w; D=9.; core=0.
        for i in range(s.n):
            if s.SP[i][1]>0.:
                g=segd(v3(P[0],P[1],P[2]*.5),s.S0[i],s.S1[i]); q=g[0]/s.SP[i][0]; D=ti.min(D,q/s.SP[i][1]+(1-s.SP[i][1])*3.)
                if s.SP[i][2]>0. and q<1.2: core+=s.SP[i][2]*s.strand(P,s.S0[i],s.S1[i],s.SP[i][0],q,g[1],T)
        return v4(a,D,core,f[0])
    @ti.func
    def dens(s,p,px):
        e=.005+px*.7; a=s.act(p,px); D=a[1]; calm=(1-ti.exp(-D*D*D*.8))*(1+.9*ti.exp(-((D-1.35)/.30)**2)); t=a[0]*calm; k=sat((t-s.P[3])/2.2); P=p*s.P[2]; cut=1-ss(.0,.11,P[2]-.10*a[3]); d=(k*k*(3-2*k)*1.7+.035*sat(a[0]*.8))*s.P[4]*cut
        r=(P-v3(s.P[8],s.P[9],s.P[10])).norm(); pr=ti.exp(-(r/.52)**2.2)*(.20+.16*a[3]+.10*a[2])*s.P[5]; wl=d; d+=a[2]*2.2+pr                                             # 芯：绷紧的场；pr：长曝光下的质子
        b=a
        if d>.03 and s.P[5]<.999: b=s.act(p+e*v3(-.803,.421,.421),px)   # 只在有物质的地方再取一次
        dn=(b[0]-a[0])*calm/(e*22.)*(1-s.P[5]*.6); fp=-(P-v3(s.P[8],s.P[9],s.P[10])).dot(v3(-.803,.421,.421))/ti.max(r,.25); fc=(b[2]-a[2])/(e*30.); dn=(dn*wl+fp*pr+fc*a[2]*2.2)/(d+1e-4); return v2(d*ss(-s.zh,-s.zh*.7,p[2])*(1-ss(s.zh*.7,s.zh,p[2])),ti.max(ti.min(-dn,1.),-1.))
E=lambda a,b,t:float(lens.sm(a,b,t))
class Gluon(Shot):
    def setup(s): lumen.init(); s.v=Vacuum(s.W,s.H,zh=.26,steps=int(np.clip(80+100*s.W/1920,80,240)))
    def frame(s,t,w):
        f=w/1e-15; v=s.v; J=np.array([-.24,-.23,-.0]); wob=lambda i:.022*np.array([np.sin(2.1*t+i*2.),np.cos(1.7*t+i*1.3),np.sin(1.3*t+i)]); J=J+wob(5)
        pull=E(6.5,8.97,t); snap=float(t>8.99); rec=snap*(.10+.90*(1-np.exp(-max(t-9.,0)/.36)))                        # 拉远、断开、回缩
        q=[np.array([-.50,-.38,.02])+wob(0),np.array([-.26,.19,.05])+wob(1),np.array([.13,-.27,.0])+wob(2)+pull*np.array([.72,.36,.03])]; d=q[2]-J; ln=np.linalg.norm(d); d/=ln; br=.50*ln; g=.5*rec
        R=.15; L=[(q[0],J,(R,1.,.10,0)),(q[1],J,(R,1.,.10,0))]
        r2=R*(1-.42*pull*(1-snap)); ten=.14+1.5*pull**2*(1-snap)
        if snap<=0: L.append((J,q[2],(r2,1.,ten,0)))
        else: a=br-(br-.22)*rec; b=br+(ln-.16-br)*rec; L+=[(J,J+d*a,(R*(1-.35*(1-rec)),1.,.5*(1-rec)+.1,0)),(J+d*b,q[2],(R*(1-.35*(1-rec)),1.,.5*(1-rec)+.1,0))]
        ends=[q[0],q[1],q[2]]+([J+d*a,J+d*b] if snap>0 else [])
        L+=[(c,c+1e-4,(.085,1.,1.5*(1-.93*E(9.8,11.6,t)),0)) for c in ends[:s.v.n-len(L)]]; v.lines(L)
        av=E(9.9,11.8,t); amp=E(-.5,2.8,t)*(1-av); c0=(q[0]+q[1]+J+d*.22)/4*(1-av)                    # av：快门变长，涨落平均掉
        for i,x in enumerate((np.log2(f),t*.55,f,.95+.5*(1-E(-.8,1.8,t)),amp,av*1.15,0,-2.0,*c0)): v.P[i]=float(x)
        im=v.render(sig=17.,key=2.9,amb=.10,ms=.20,rim=.7,zf=.0,coc=.024,fog=3.2,lam=1.); X,Y=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); base=(.013+.004*amp)*(1.1-.45*np.hypot(X+.25,Y)); return silver(im[...,0]+base*im[...,3])
make=Gluon
