"""夸克与胶子。真空作用量密度的团块照格点量子色动力学的样子画：三个独立规范场分量的平方和，随时间连续翻涌。
夸克之间的通量管把真空涨落排开，留下安静的 Y 形通道；一个夸克被拉远，通道里的场绷成一束，断开处生出一对新的夸克。
段尾曝光变长，涨落平均掉，质子只剩一团柔和的密度，交给下一段的原子核。长度单位：飞米。"""
import numpy as np, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
LOOK={'gluon':{'ev':.1,'contrast':1.18}}
@ti.data_oriented
class Vacuum(Lines):
    @ti.func
    def lumps(s,P,i,q,m,T,pw): # 管子与夸克由场的团块堆成：大团定粗细，小团定表面；团块顺着管子缓慢流动、起落
        o=v3(i*3.7,i*1.9,T*.55); r=1.62*ti.exp(-(q/.68)**2)-.86-(1-m)*.16; w=v3(0.,0.,0.)
        f=1/.135; a=.80; v=.30+.70*ti.exp(-(q/.95)**4)   # v：离轴远处起伏变小，不飞散碎屑
        for c in range(6): # 每层细一倍多
            g=sat(1.7-pw*f*3.)
            if g>0.: r+=a*g*v*n3(turn(P*f,c)+o*(1+c*.6)+w,301+c)
            f*=2.15; a*=ti.select(c==0,.72,ti.select(c==1,.42,.50))
        return ti.max(r,0.)
    @ti.func
    def tubes(s,P,T,pw): # 所有管子与夸克：(归一化管距离, 芯的密度)
        D=9.; core=0.
        for i in range(s.n):
            if s.SP[i][1]>0.:
                A=s.S0[i]; B=s.S1[i]; l=(B-A).norm(); Q=v3(P[0],P[1],P[2]*s.P[6]); g=segd(Q,A,B); k=g[1]; nk=s.SP[i][3]; R=s.SP[i][0]; q=g[0]/R
                if l>.01 and q<3.: # 管轴起伏，两端钉在夸克上；粗细不匀；快断时中间收细
                    x=k*l; en=ti.min(1.,ti.min(x,l-x)/.10)*(1-ss(1.9,3.,q)); c=(B-A)/l; u=v3(-c[1],c[0],0.); wb=u*(.075*n3(v3(x*4.2,T*.9,i*7.3),61)+.030*n3(v3(x*11.,T*1.6,i*7.3+3.),62))+v3(0.,0.,.05*n3(v3(x*4.2,T*.8,i*7.3+9.),63)); q=(Q-A-(B-A)*k-wb*en).norm()/R; q/=(1+.42*n3(v3(x*6.5,T*1.1,i*5.1),64)*en)*(1-ti.abs(nk-ti.round(nk*.5)*2)*ti.exp(-((k-.5-ti.round(nk*.5)*.5)/(.14 if ti.abs(nk)<1. else .26))**2)*(1-ss(1.9,3.,q)))
                D=ti.min(D,q/s.SP[i][1]+(1-s.SP[i][1])*3.)
                if s.SP[i][2]>0. and q<1.5: m=ti.min(s.SP[i][2],1.); core=ti.max(core,ss(0.,.10,m)*s.lumps(P,i,q*(1. if l>.01 else .72),m,T,pw)*(.55+.45*m))
        return v2(D,core)
    @ti.func
    def act(s,p,px): # 作用量密度（未减阈值）与归一化的管距离。各层只靠种子错开，不加固定位移，否则变焦时各层会互相滑动
        L,T,w=s.P[0],s.P[1],s.P[2]; f=v4(0.,0.,0.,0.)
        for c in range(4):
            q=v3(0.,0.,0.); lo=-5.4; sd=31*c; fl=T*(.8+.2*c); hh=.86
            if c==0: lo=-3.; sd=4100; fl=T*.5; hh=1.1
            else: q=f[3]*v3(.32,-.26,.20)
            v=zoomw(p,q,L,sd,fl,lo,ti.select(c==0,1.,0.),hh,px,s.P[7]); f[ti.select(c==0,3,c-1)]=v
        a=(f[0]*f[0]+f[1]*f[1]+f[2]*f[2])*3.4; tb=s.tubes(p*w,T,px*w)
        if a>.35 and s.P[4]>.02: a+=.20*zoomz(p,L,5200,T,-9.5,-3.4,1.05,px,s.P[7]-2.)*ti.min(a,1.6)   # 团块表面的细一层
        return v4(a,tb[0],tb[1],f[0])
    @ti.func
    def dens(s,p,px):
        e=.0022+px*.7; P=p*s.P[2]; a=v4(0.,0.,0.,0.); calm=0.; wl=0.; cd=0.; d=0.; pr=0.; o=0.; r=(P-v3(s.P[8],s.P[9],s.P[10])).norm()
        for it in range(2):
            b=s.act(p+it*e*v3(-.803,.421,.421),px)
            if it==0:
                a=b; D=a[1]; calm=(1-ti.exp(-D*D*D*.20))*(1+.6*ti.exp(-((D-2.1)/.40)**2)); k=sat((a[0]*calm-s.P[3])/.62); cut=1-ss(.0,.11,P[2]-.10*a[3]); wl=(k*k*(3-2*k)*1.5+.030*sat(a[0]*.8))*s.P[4]*cut
                pr=ti.exp(-(r/.52)**2.2)*(.20+.16*a[3]+.10*a[2])*s.P[5]; cd=ss(0.,.11,a[2])*(1.1+2.6*a[2]); d=wl+cd+pr                      # 芯：绷紧的场；pr：长曝光下的质子
                if d<.03 or s.P[5]>.999: break
            else: # 只在有物质的地方再取一次
                dn=-(b[0]-a[0])*calm/(e*34.)*(1-s.P[5]*.6); fc=-(b[2]-a[2])/(e*20.); fp=(P-v3(s.P[8],s.P[9],s.P[10])).dot(v3(-.803,.421,.421))/ti.max(r,.25); o=(ti.max(ti.min(dn,1.),-1.)*wl+fp*pr+ti.max(ti.min(fc,1.),-1.)*cd)/(d+1e-4)
        if s.P[5]>.999: o=(P-v3(s.P[8],s.P[9],s.P[10])).dot(v3(-.803,.421,.421))/ti.max(r,.25)
        return v2(d*ss(-s.zh,-s.zh*.7,p[2])*(1-ss(s.zh*.7,s.zh,p[2])),ti.max(ti.min(o,1.),-1.))
E=lambda a,b,t:float(lens.sm(a,b,t))
class Gluon(Shot):
    def setup(s): lumen.init(); s.v=Vacuum(s.W,s.H,nseg=10,zh=.26,steps=int(np.clip(100+120*s.W/1920,100,300)))
    def frame(s,t,w):
        f=w/1e-15; v=s.v; J=np.array([-.24,-.23,-.0]); wob=lambda i:.022*np.array([np.sin(2.1*t+i*2.),np.cos(1.7*t+i*1.3),np.sin(1.3*t+i)]); U=np.array([.03,.10,0.]); J=J+U+wob(5)
        pull=E(6.5,8.97,t); snap=float(t>8.99); rec=snap*(.14+.86*(1-np.exp(-max(t-9.,0)/.36)))                        # 拉远、断开、回缩
        q=[np.array([-.50,-.38,.02])+wob(0),np.array([-.26,.19,.05])+wob(1),np.array([.13,-.27,.0])+wob(2)+pull*np.array([.72,.36,.03])]; q=[x+U for x in q]; d=q[2]-J; ln=np.linalg.norm(d); d/=ln; br=.50*ln; g=.5*rec
        R=.15; L=[(q[0],J,(R,1.,.26,0)),(q[1],J,(R,1.,.26,0))]
        r2=R*(1-.30*pull*(1-snap)); ten=.30+.70*pull**1.5*(1-snap); neck=.80*E(7.6,8.97,t)
        if snap<=0: L.append((J,q[2],(r2,1.,ten,neck)))
        else: a=br-(br-.22)*rec; b=br+(ln-.16-br)*rec; tp=.80*(1-rec)**1.5; L+=[(J,J+d*a,(R*(1-.30*(1-rec)),1.,.7*(1-rec)+.30,2+tp)),(J+d*b,q[2],(R*(1-.30*(1-rec)),1.,.7*(1-rec)+.30,-2-tp))]   # 断口先是两个尖，再收圆
        fa=1-.99*E(9.7,11.5,t); L=[(p,q_,(r[0],r[1],r[2]*fa,r[3])) for p,q_,r in L]                                         # 快门变长后，单个的管子也平均掉
        ends=[q[0],q[1],q[2]]+([J+d*a,J+d*b] if snap>0 else [])
        L+=[(c,c+1e-4,(.135*(1. if i<3 else .30+.70*rec),1.,1.-.99*E(9.8,11.6,t),0)) for i,c in enumerate(ends[:s.v.n-len(L)])]; e=.04+.96*E(3.4,6.2,t); g=E(3.0,5.2,t); L=[(p,q_,(r[0],e,r[2]*g,r[3])) for p,q_,r in L]; v.lines(L)   # e：画面里容得下管子以后，周围的真空才安静下来
        av=E(9.9,11.8,t); amp=E(-1.9,1.9,t)*(1-av)*(1-.62*E(4.2,7.,t)*(1-E(9.6,10.6,t))); c0=(q[0]+q[1]+J+d*.22)/4*(1-av)                    # av：快门变长，涨落平均掉
        for i,x in enumerate((np.log2(f),t*.55,f,1.28+.4*(1-E(-.8,1.8,t))+.35*E(4.,6.5,t),amp,av*1.15,max(.75,R/(.19*f)),-2.0,*c0)): v.P[i]=float(x)
        im=v.render(sig=17.,key=2.35,amb=.08,ms=.16,rim=.7,zf=.11,coc=.010,fog=3.6,lam=1.); X,Y=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); base=(.013+.004*amp+.020*(1-E(-1.1,1.6,t)))*(1.1-.45*np.hypot(X+.25,Y)); return silver(im[...,0]+base*im[...,3])
make=Gluon
