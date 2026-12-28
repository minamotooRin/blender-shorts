"""微血管：视网膜最前面一层，画面单位微米。红细胞排成单列挤过毛细血管，血流随心跳一推一停；背后是反光膜。
依据：红细胞直径约 8 微米，与毛细血管同宽；颜色按血红蛋白的吸收算，薄处透光发橙，厚处才是深红。鲸潜水时心跳很慢，回到水面换气时会快起来，这里取 1.5 秒一次，与配乐对拍。骨架见 sims/capillaries.py。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
LOOK={'capillaries':[[0,{'ev':.95,'contrast':1.16,'sat':.96}],[6,{'ev':1.05,'contrast':1.16,'sat':1.}]]}
SIMS={'capillaries':{'script':'sims/capillaries.py','args':['{cache}/capillaries.npz'],'makes':'capillaries.npz'}}
def beat(T,P=1.5): # 心跳：流速与走过的路程；每次心跳在 0、1.5、3.0、4.5 秒那一帧开始推
    x=np.linspace(-4,16,8001); q=x%P; v=.16+2.9*(q/.10)*np.exp(1-q/.10)+.55*np.exp(-((q-.55)/.14)**2); F=np.cumsum(v)*(x[1]-x[0]); return float(np.interp(T,x,v)),float(np.interp(T,x,F))
@ti.data_oriented
class Capillaries(Shot):
    def setup(s): lumen.init(); s.R=Relief(s.W,s.H,2); s.seg=np.load(s.ctx.cache/'capillaries.npz')['seg']; s.B=ti.Vector.field(3,ti.f32,(s.R.H,s.R.W))
    @ti.kernel
    def fill(s):
        for I in ti.grouped(s.R.Z):
            if s.R.Z[I]<-1e8: s.R.Z[I]=-9.; s.R.A[I]=v4(0.,0.,0.,-1.)
    @ti.kernel
    def shade(s,T:ti.f32,w:ti.f32,F:ti.f32,vel:ti.f32):
        R=s.R; L=v3(-.68,.55,.70).normalized(); Hv=(L+v3(0.,0.,1.)).normalized(); O=v2(2600.,-1250.)
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; n=R.N[i,j]; o=p-O; ro=o.norm(); an=ti.atan2(o[1],o[0])
            tl=worley2(p/34.+.15*v2(noise2(p*.02,131),noise2(p*.02+9.,132)),133,.9); lt=sat(1.5-px/34.*2.4); b=fbm3(v3(p/950.,1.),134,5,.55); b2=fbm3(v3(p/160.,4.),135,3); b3=fbm3(v3(p/1500.,7.),138,5,.55)
            bg=mix(v3(.040,.108,.104),v3(.080,.122,.074),sat(.45+.75*b)); bg=mix(bg,v3(.034,.072,.098),sat(-.12-.9*b)*.6); bg=mix(bg,v3(.118,.070,.048),ss(.05,.55,b3)*.62); bg*=(.80+.30*b2)*(1+lt*(.12*(tl[0][2]-.5)-.05*(1-ss(.0,.12,tl[0][1]-tl[0][0])))); fib=fbm2l(v2(an*46.,ro/900.),136,px/60.,4,.6); bg=bg*(1-.10*fib*ss(500.,1400.,ro))+v3(.020,.024,.022)*(1+1.6*fib)*ti.exp(-ro/2600.)      # 神经纤维束的淡淡纹路
            od=ss(860.,690.,ro+40.*noise3(v3(o/300.,2.),137)); cup=ss(420.,120.,ro); bg=mix(bg,v3(.30,.205,.145)*(.72+.25*fib+.30*cup)*(.9+.2*b2),od); sh=mix(1.,.86,1-R.sh[i,j]); bg*=sh
            col=bg
            if A[3]>=0.:
                lat=A[1]; kind=ti.floor(A[3]/1000.); r=A[3]-kind*1000.; th=2*r*ti.sqrt(ti.max(1-lat*lat,0.)); den=1.; sc=0.
                if kind<.5: # 毛细血管：单列红细胞
                    x=(A[0]-F*95.)/12.5; c=ti.floor(x); I=ti.cast(c,ti.i32); id=ti.cast(A[2],ti.i32); f=x-c-.5-.25*(rnd2(I,id,141)-.5); on=1. if rnd2(I,id,142)>.22 else 0.; e2=(f/.36)**2+(lat*(.86+.25*f))**2; cell=on*ss(1.12,.80,e2); l=sat(1.7-px*.36); den=mix(.46,cell*(.82+.35*ss(.0,.5,e2)),l); th*=.92; sc=cell*l*.10+.012
                else: # 小动脉、小静脉：轴心流得快，红细胞挤成一缕缕
                    vq=(1-.85*lat*lat); x=A[0]*(1. if kind<1.5 else -1.)-F*300.*vq*(1. if kind<1.5 else .62); tx=fbm2l(v2(x/38.,lat*2.4+A[2]*.37),143,px/30.,4,.6); gr=noise2(v2(x/7.5,lat*r/3.2),146)*sat(1.6-px*.45); den=(1+.36*tx+.30*gr)*(1-.35*ss(.72,1.,ti.abs(lat))); sc=.17*(1-ti.exp(-r/16.))*(1+.40*tx+.45*gr)
                dk=1.75 if kind>1.5 else .92; ab=v3(.0105,.050,.047)*dk*(4.2 if kind<.5 else .80); tr=ti.exp(-ab*th*den); dif=mix(.62,sat((n.dot(L)+.35)/1.35)*(.35+.65*R.sh[i,j]),.42); col=bg*tr+(v3(.30,.040,.026) if kind<1.5 else v3(.150,.022,.026))*sc*dif*den; rf=ti.exp(-((lat+.10)/.17)**2)*(1. if kind<1.5 else .45)*(0. if kind<.5 else 1.)*ss(5.,16.,r)*(.65+.5*noise2(v2(A[0]/90.,A[2]),139)); col+=rf*v3(.150,.072,.052)*.62       # 管壁中央一线反光，眼底照片里小动脉最明显
                wall=ti.pow(1-n[2],3.)*(.030 if kind<.5 else .022); col+=wall*v3(.55,.42,.36)*dif; col=mix(col,bg,ss(.80,1.,ti.abs(lat))*.72)
            u=p/w; g_=u-v2(-.10,.05); fg=ti.exp(-g_.dot(g_)*4.2); haze=.5+.5*fbm3(v3(p/700.,T*.05),140,3); R.C[i,j]=col*(.22+1.18*fg)+v3(.026,.030,.026)*fg*haze       # 裂隙灯一样的照明：中间亮，四周暗下去；组织里有薄薄一层散射
    def frame(s,t,w):
        u=w*1e6; R=s.R; T=t; v,F=beat(T); G=s.seg; m=(np.minimum(G[:,0],G[:,4])<u/2+90)&(np.maximum(G[:,0],G[:,4])>-u/2-90)&(np.minimum(G[:,1],G[:,5])<u*.2813+90)&(np.maximum(G[:,1],G[:,5])>-u*.2813-90); G=G[m]; R.begin(u)
        P=G[:,:8].copy(); sw=1+.045*min(v,2.)*(G[:,11]==1); P[:,3]*=sw; P[:,7]*=sw; Q=np.stack([G[:,8],G[:,9],G[:,10],G[:,11]*1000+G[:,3]],-1).astype(np.float32); R.hard_caps(P,Q,.62,0); R.hard_caps(P,Q,.62,1); s.fill(); R.normals(.8); R.shadow(-.777,.629,.95,min(150.,u*.12),14.,22); s.shade(T,u,F,v)
        im=R.out(zf=9.,rng=30.,cmax=11.*s.K*(2000./u)**.5,free=7.); return (im+lens.blur(np.minimum(im,2.),.0035*s.W)*.30-im*.16+lens.blur(np.minimum(im,2.),.016*s.W)*.12).astype(np.float32)
make=Capillaries
