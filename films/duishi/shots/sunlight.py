"""太阳的光：日冕、镜头里的眩光、黄道尘。三样都是真实的空间结构，按画面宽缩小，没有一样是画上去的光芒。
日冕：看见的是自由电子散射的日面光。电子跟着磁场走，在黄道附近那张起伏的电流片上堆成盔状流光，尖端拉成长长的茎；两极是一缕缕细的极羽。
往外被太阳风带走，太阳又在自转，所以流光到了几十个太阳半径以外微微弯成螺线。爆发（日冕物质抛射）是一只胀开的磁泡：亮的前沿、暗的空腔、里面一团缠着的芯。
黄道尘：小行星与彗星碎屑铺成的扁盘，越近太阳越密；尘粒主要往前散射，所以盘的近侧、逆着光的那一半更亮。沿视线逐点积分，等角取样，没有噪点。"""
import numpy as np, cv2, taichi as ti
from shortkit.tix import *; from rnoise import *
AU=1.495978707e11; RS=6.957e8; TH,NR,RM=2048,48,240.      # 日冕图：方位格数、半径格数、最远画到多少个太阳半径
@ti.func
def hg(c,g): return (1-g*g)/ti.pow(1+g*g-2*g*c,1.5)
@ti.data_oriented
class Sunlight:
    def __init__(s,W,H,tab):
        s.W,s.H,s.K=W,H,W/1920; s.k=max(int(round(W/960)),1); s.zw,s.zh=-(-W//s.k),-(-H//s.k); s.z=ti.Vector.field(3,ti.f32,(s.zh,s.zw)); s.c=ti.field(ti.f32,(NR,TH)); s.im=ti.Vector.field(3,ti.f32,(H,W)); s.op=ti.field(ti.f32,())
        f=lambda v:v3(*(np.asarray(v,float)/np.linalg.norm(v))); n=np.asarray(tab['pole_ecl'],float); p=np.asarray(tab['pole_sun'],float); a=np.cross(n,[1.,0,0]); a/=np.linalg.norm(a); s.n,s.a,s.b,s.p=f(n),f(a),f(np.cross(n,a)),f(p)
        q=np.cross(p,[1.,0,0]); q/=np.linalg.norm(q); s.pa,s.pb=f(q),f(np.cross(p,q))
    @ti.kernel
    def _zodi(s,ox:ti.f32,oy:ti.f32,px:ti.f32,lon:ti.f32):
        """ox、oy：太阳相对画面中心的位置（天文单位）；px：半幅图一个像素多大；lon：地球的黄经"""
        M=44; dp=3.14159265/M
        for y,x in s.z:
            X=(x+.5-s.zw/2)*px-ox; Y=(s.zh/2-y-.5)*px-oy; b=ti.max(ti.sqrt(X*X+Y*Y),.012+.5*px); o=v3(0.,0.,0.)
            for k in range(M):
                f=-1.5707963+(k+.5)*dp; r=b/ti.cos(f); 
                if r>6.5: continue
                e=v3(X,Y,b*ti.tan(f))/r; e=e/e.norm(); sb=e.dot(s.n); u,v=e.dot(s.a),e.dot(s.b); az=ti.atan2(v,u); g=ti.abs(sb)
                n=.50*ti.pow(r,-1.3)*ti.exp(-6.5*ti.pow(g+1e-4,1.05))*(1-ss(2.2,5.2,r))      # 扇形的尘盘
                w=v3(u,v,sb*2.2); q=ti.log(r)*3.1-.55*az; n*=1+.42*noise3(w*(1.2)+v3(q*.55,2.,0.),811)+.34*noise3(v3(q*1.9,az*.0+3.,sb*7.),812)*ss(.12,.8,r)      # 被轨道运动抹成长弧的疏密，一层叠着一层
                n+=ti.pow(r,-1.)*(.17*ti.exp(-((g-.036)/.016)**2)+.11*ti.exp(-((g-.162)/.020)**2))*ss(.7,1.7,r)*(1-ss(2.5,3.3,r))      # 小行星族碎裂出来的几对尘带：盘的上下各有一层，斜着看是叠着的薄纱
                d=az-lon; d=ti.abs(d-6.2831853*ti.round(d/6.2831853)); n+=.16*ti.exp(-((r-1.03)/.07)**2-(g/.09)**2)*(.55+.9*ti.exp(-((d-.2)/.35)**2))      # 被地球引力牵住的一圈
                c=e[2]; ph=.665*hg(c,.70)+.330*hg(c,-.20)+.005*hg(c,-.81); t=n*ph*dp/b; w_=sat((r-.1)/1.6); o+=t*mix(v3(1.14,.80,.48),v3(1.0,.80,.62),w_)
            z0=-(X*s.n[0]+Y*s.n[1])/s.n[2]; r=ti.sqrt(X*X+Y*Y+z0*z0)+.02+.7*px; e=v3(X,Y,z0)/r; az=ti.atan2(e.dot(s.b),e.dot(s.a)); lr=ti.log(r)      # 盘的正中一层最薄也最密，视线与它只交于一点，直接算交点
            q=v2(ti.cos(az),ti.sin(az)); l1=noise3(v3(q[0]*1.0,q[1]*1.0,lr*3.6),841)+.55*noise3(v3(q[0]*1.7,q[1]*1.7,lr*8.),842)+.20*noise3(v3(q[0]*3.,q[1]*3.,lr*19.),843); lane=ti.exp(1.15*l1-.10)*ss(.10,.5,r)*(1-ss(2.6,4.6,r)); d=az-lon; d=ti.abs(d-6.2831853*ti.round(d/6.2831853))
            c=e[2]; ph=.665*hg(c,.70)+.330*hg(c,-.20)+.005*hg(c,-.81); s.z[y,x]=o+ti.pow(r,-2.1)*ph*(1.25*lane+.06*ti.exp(-((r-1.03)/.06)**2)*(.4+1.2*ti.exp(-((d-.2)/.35)**2)))*v3(1.08,.80,.53)
    @ti.kernel
    def _cor(s,day:ti.f32):
        """日冕的疏密图（方位 × 半径的对数）：1 上下，流光处可到三四"""
        for j,i in s.c:
            th=6.2831853*i/TH; p=ti.exp((j+.5)/NR*ti.log(RM)); M=48; o=0.; t=0.
            for k in range(M):
                f=-1.45+2.9*(k+.5)/M; cs=ti.cos(f); r=p/cs; e=v3(ti.cos(th)*cs,ti.sin(th)*cs,ti.sin(f)); w=cs**5; t+=w
                sl=e.dot(s.p); a=ti.atan2(e.dot(s.pb),e.dot(s.pa))-.2318*day+r*.00465*1.0; cl=ti.sqrt(ti.max(1-sl*sl,0.)); q=v3(cl*ti.cos(a),cl*ti.sin(a),sl)     # 随太阳自转的方向；离得越远，落后得越多
                la=ti.asin(ti.max(ti.min(sl,1.),-1.)); la+=.95*noise3(q*1.15,821)+.42*noise3(q*2.7,822); wd=mix(.42,.13,ss(1.2,9.,r))+.05*ss(30.,300.,r)
                bl=ti.exp(-(la/wd)**2)*(.15+1.35*ss(-.30,.55,noise3(q*2.2,823))); ry=noise3(q*7.,824)+.75*noise3(q*17.,825)+.45*noise3(q*34.,826)*(1-ss(25.,80.,r)); o2=bl*ti.max(.72+1.65*ry,.03)*3.6+.10*ti.exp(1.3*ry)
                pl=ss(.80,.95,ti.abs(sl)); o2+=pl*.34*ti.max(1.+1.9*noise3(q*v3(24.,24.,3.),827),0.)
                o+=o2*w
            s.c[j,i]=o/t
    @ti.func
    def cs(s,th,lr): # 日冕图取样：方位循环
        x=th/6.2831853*TH; y=ti.max(ti.min(lr*NR-.5,NR-1.001),0.); i=ti.floor(x); j=ti.cast(y,ti.i32); a=x-i; b=y-j; I=ti.cast(i,ti.i32); i0=((I%TH)+TH)%TH; i1=(i0+1)%TH; return (s.c[j,i0]*(1-a)+s.c[j,i1]*a)*(1-b)+(s.c[j+1,i0]*(1-a)+s.c[j+1,i1]*a)*b
    @ti.kernel
    def _sun(s,sx:ti.f32,sy:ti.f32,Rs:ti.f32,A:ti.f32,far:ti.f32,cme:ti.f32,ca:ti.f32):
        K=s.K; lm=ti.log(RM)
        for y,x in s.im:
            dx=x+.5-sx; dy=sy-y-.5; r=ti.sqrt(dx*dx+dy*dy); th=ti.atan2(dy,dx); u=r/s.W; p=ti.max(r/Rs,1.); o=v3(0.,0.,0.)
            rr=ti.max(r,.35*Rs); S=s.cs(th,ti.log(p)/lm); S=mix(1.,S,sat(r/(2.2*K)-.3))*(1-ss(.55,1.,ti.log(p)/lm))+.55*ss(.55,1.,ti.log(p)/lm)      # 图的最外圈以外，流光化进均匀的底光
            # 盘面：白热，边上略暗略红；像素化了就按总光量收成一粒
            q=r/Rs; mu=ti.sqrt(ti.max(1-q*q,0.)); disc=sat((Rs-r)/1.+.5)*(.45+.55*mu)*30.; e=.72*ti.max(K,.6); o+=(disc+17.*ti.exp(-.5*(r/(e+Rs*.75))**2)/(1+.5*far))*v3(1.,.955,.88)
            cor=(9.*ti.pow(p,-2.15)+3.4*ti.pow(p,-1.12))*mix(1.,ti.pow(S,1.25),ss(1.25,2.5,Rs/K))*ss(.8,1.15,r/Rs); o+=cor*v3(.98,.96,.95)*mix(1.,.55,far)
            # 一次爆发：从日面拱起、自相似地胀大的磁泡。沿视线穿过薄壳，所以边亮心暗；芯子是被抛出来的那团日珥，一缕缕缠着
            if ca>0.:
                ps=th+.62; ps=ps-6.2831853*ti.round(ps/6.2831853); g=ps/.62
                if ti.abs(g)<1.:
                    ro=ti.pow(ti.cos(g*1.5708),.42)*(1.+.045*noise2(v2(g*2.3,3.),851)+.02*noise2(v2(g*7.,5.),852)); d=p/(cme*ro); th_=.45+1.15*ridge2(v2(g*1.5,d*9.+.5*noise2(v2(g*2.,d*3.),856)),853,4,.55); v=0.
                    if d<1.25: v=(.45*ti.exp(-((d-.96)/.045)**2)+.42*ti.exp(-((d-.84)/.12)**2)+.10*ss(1.05,.8,d))*th_*ti.pow(ti.cos(g*1.5708),1.2)*ss(.25,.85,d)
                    a_=p/cme; X=a_*ti.cos(ps)-.60; Y=a_*ti.sin(ps); cr=ti.exp(-(X/.085)**2-(Y/.13)**2)*(.15+2.4*ti.pow(ridge2(v2(X*9.+Y*3.,Y*7.-X*4.),854,5,.62),2.2)); o+=(v*v3(.90,.95,1.)+cr*.55*v3(1.,.86,.74))*ca
            # 眩光：镜头和胶片里散开的光。没有光圈形状的鬼影，只有一条从亮到暗、一直拖到画面边的平滑尾巴
            h=mix(2.6,5.5,s.op[None])/(1+(r/(5.2*K))**2)**1.05+.085/(1+(r/(36.*K))**2)**.92; o+=h*(.70+.30*ti.min(S,2.2))*v3(1.,.88,.70)*(1-.55*far)
            o+=(.012*ti.exp(-u/.07)+.0050*ti.exp(-u/.24))*(1-.75*far)*v3(1.,.74,.47); s.im[y,x]=o*A
    @ti.kernel
    def _tail(s,hx:ti.f32,hy:ti.f32,ex:ti.f32,ey:ti.f32,px:ti.f32,k:ti.f32,day:ti.f32):
        """彗尾。以彗核为原点：a 沿背着太阳的方向，b 垂直于它（天文单位）。离子尾笔直，里面是一缕缕射线；尘埃尾落后于轨道运动而弯开，
        同一时刻放出的尘粒排成一道道斜纹。太阳在它背后，尘粒往前散射，所以整条尾是逆光亮起来的"""
        for y,x in s.im:
            X=(x+.5-hx)*px; Y=(hy-y-.5)*px; a=X*ex+Y*ey; b=Y*ex-X*ey; r=ti.sqrt(X*X+Y*Y)+.35*px; o=v3(0.,0.,0.); a1=a+.004
            if a1>0. and a<1.1:
                w=.0032+.6*px+.052*ti.pow(a1,.92); v=b/w+.35*noise2(v2(a*9.-day*1.1,1.),861)*sat(a*8.); ry=ridge2(v2(v*1.7+.4*noise2(v2(a*14.-day*1.6,v),862),a*3.2-day*.5),863,4,.6); o+=v3(.36,.62,1.18)*ti.exp(-v*v*1.15)*(.18+1.5*ti.pow(ry,1.6))*ti.exp(-a/.24)*(.0085/(w+.004))*ss(-.004,.012,a)*(1-ss(.8,1.1,a))
                kk=-b/ti.pow(a1,1.55); st=1.+.55*noise2(v2(kk*7.,ti.log(a1)*1.2),864)+.35*noise2(v2(kk*19.+ti.log(a1)*2.,ti.log(a1)*1.5),865); o+=v3(1.12,.93,.70)*ti.exp(-((kk-.95)/(.52+.010/a1))**2)*ti.max(st,0.)*ti.exp(-a/.15)*(.0052/ti.pow(a1+.012,.92))*ss(-.004,.014,a)*(1-ss(.8,1.1,a))*4.2
            o+=v3(.78,1.02,.92)*(.0000205/(r*r+.0000050)+.00055/(r+.0012)*ti.exp(-r/.02)); s.im[y,x]=o*k
    def comet(s,o,hx,hy,e,px,k,day): s._tail(hx,hy,float(e[0]),float(e[1]),px,k,day); o+=s.im.to_numpy()
    def draw(s,o,c,w,on,day,lon,lsm):
        """把太阳和黄道尘叠到 o 上；c：画面中心相对太阳的位置（米）"""
        W,H=s.W,s.H; px=w/W; far=lsm(3.5e11,2e13,w); vd=lsm(3.5e10,4.5e11,w)*(1-lsm(9e13,6e14,w))
        if vd>0:
            s._zodi(-c[0]/AU,-c[1]/AU,px/AU*W/s.zw,lon); z=s.z.to_numpy(); z=cv2.resize(z,(W,H),interpolation=cv2.INTER_CUBIC) if s.k>1 else z; l=np.maximum(z@np.array([.3,.59,.11],np.float32),1e-5); g=.0082*(1+.95*lsm(3.8e11,1.6e12,w))*(l/s.z1)**.80; g=g/(1+g/.055)**.55*vd*(1-.35*far); o+=z*(g/l)[...,None]      # 尘光从近日处到地球轨道相差几百倍，胶片压不下，先收一收，层次留着
        A=on*lsm(2e10,1.6e11,w)
        if A<=0: return None
        t=day-s.d0; f=1.3+58.*max(t,0.)**.92; a=.105*float(np.clip(t/.25,0,1)*np.clip((6.5-t)/5.,0,1)**1.3); s._cor(day); s.op[None]=lsm(4.5e11,1.3e12,w)*(1-far); X,Y=-c[0]/px+W/2,H/2+c[1]/px; s._sun(X,Y,max(RS/px,.02),A,far,f,a); o+=s.im.to_numpy(); return X,Y,A,far
    z1=.42      # 1 天文单位处尘光的参考值
    d0=3.3    # 爆发的时刻（主时钟的天数）
