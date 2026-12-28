"""核物质：从一个质子的内部拉远到整个碳原子核，再到原子的空，全程是同一个空间、同一个密度函数。长度单位：飞米，原点是变焦中心，始终不动。
一个核子 = Y 形通量管（三个夸克各在一端）+ 管子周围安静的通道 + 通道以外翻涌的真空团块，团块离核子中心越远越稀，外面是一层很薄的核物质云和几缕介子细丝。
核子都画成剖面：团块只画在过通量管的那个微凸的面以下，管子就露在面上。画面里有几个核子只取决于拉得多远；光学厚度、雾和法线都按飞米定标，
所以画面变宽时每样东西只会按比例缩小。画面宽不到 1 飞米时，团块在所有尺度上自相似。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.silver import *
LD=np.array([.55,.50,-.67]); LD=(LD/np.linalg.norm(LD)).tolist()   # 主光从右后上方穿过来：团块是半透明的，边缘透亮，芯子暗
KW=2.; KG=2.2; SG=.5; MS=.45; KEY=4.6; HG=.45; CORE=.08; SPC=3.; RQ=1.6; TB=.30; GRN=.22   # 团块由边到芯多宽、多浓；光学厚度、多次散射、主光；侧光占比；芯子的亮度；镜面反光；表面多光滑；通量管的亮度；GRN：管子上的细纹顺着管子拉长多少
E=lambda a,b,t:float(lens.sm(a,b,t)); NB=13; NS=NB*3; RL=1.04; PEN0,PEN1=.70,.95; TH0,TH1=1.05,1.30   # TH：场的起伏高出多少才算一个团块；PEN：每小一个倍频再抬高多少；NB：12 个核子加一个介子；NS：每个三根管；RL：核子的外缘
@ti.func
def gd(h,x,y,z): # 12 个棱方向
    g=ti.select(h<8,x,y); v=ti.select(h<4,y,ti.select((h==12)|(h==14),x,z)); return ti.select((h&1)==0,g,-g)+ti.select((h&2)==0,v,-v)
@ti.func
def nv(p,s,c,n):
    """三个互不相关的噪声，共用一次散列：每个格点有一个随机的梯度和一个随机的高低。c、n：它们随时间转过的角（余弦、正弦），所以花纹原地缓慢起落，不漂移。
    只有原点那个格点的高低为零：原点是变焦中心，无论加入多大的倍频，画面正中都不变，新的结构只从边缘长进来"""
    i=ti.floor(p); f=p-i; I=i.cast(ti.i32); u=f*f*f*(f*(f*6-15)+10); r=v3(0.,0.,0.)
    for m in range(8):
        a=m&1; b=(m>>1)&1; d=m>>2; w=(u[0]*a+(1-u[0])*(1-a))*(u[1]*b+(1-u[1])*(1-b))*(u[2]*d+(1-u[2])*(1-d)); X=I[0]+a; Y=I[1]+b; Z=I[2]+d; H=hash3(X,Y,Z,s); h=ti.cast(H&ti.u32(0xffffff),ti.i32); H=H*ti.u32(0x9E3779B1); H=H^(H>>15); h2=ti.cast(H&ti.u32(0xffffff),ti.i32); H=H*ti.u32(0x45d9f3b); h3=ti.cast((H>>8)&ti.u32(0xffffff),ti.i32); x=f[0]-a; y=f[1]-b; z=f[2]-d; o=ti.select((X==0)&(Y==0)&(Z==0),0.,1.)
        for q in ti.static(range(3)): r[q]+=w*(c*(gd((h>>(8*q))&15,x,y,z)+o*(((h2>>(8*q))&255)/255.-.5))+n*(gd((h>>(8*q+4))&15,x,y,z)+o*(((h3>>(8*q))&255)/255.-.5)))
    return r*.93
@ti.data_oriented
class Matter:
    """体积光线步进。光照烘焙在低分辨率网格里，网格的深度方向在焦平面附近密、远处疏；核子之间的空处迈大步"""
    def __init__(s,W,H):
        s.W,s.H=W,H; s.ax=.58; s.ay=.58*H/W+.03; s.gn=(112,int(112*s.ay/s.ax),64); s.dz=.52/float(np.clip(100+120*W/1920,100,300)); s.az=.2
        s.D=ti.field(ti.f32,s.gn); s.Lt=ti.field(ti.f32,s.gn); s.Am=ti.field(ti.f32,s.gn); s.img=ti.Vector.field(2,ti.f32,(H,W)); s.L=np.array(LD,dtype=float); s.L/=np.linalg.norm(s.L)
        s.C=ti.Vector.field(4,ti.f32,NB); s.S0=ti.Vector.field(4,ti.f32,NS); s.S1=ti.Vector.field(4,ti.f32,NS); s.SP=ti.Vector.field(4,ti.f32,NS); s.P=ti.field(ti.f32,16); s.Q=ti.Matrix.field(3,3,ti.f32,()); s.B=ti.field(ti.f32,NB)
        # C：中心与外缘大小；S0、S1：管的两端，第四个数是纹理沿管的长度和起点；SP：半径、纹理编号、场的强度、收细；B：剖面比管子高出多少；P：画面宽、log2、流动时钟、前后边界、介子强度、变焦中心到最近一根管子的距离
    @ti.func
    def ash(s,x): return ti.log(x+ti.sqrt(x*x+1))
    @ti.func
    def gz(s,z): a=s.ash(s.P[4]/s.az); return (s.ash(z/s.az)-a)/(s.ash(s.P[3]/s.az)-a)   # 深度 → 网格 0..1
    @ti.func
    def gp(s,I): # 网格 → 位置（以画面宽为 1）
        a=s.ash(s.P[4]/s.az); x=(I[2]+.5)/s.gn[2]*(s.ash(s.P[3]/s.az)-a)+a; return v3(((I[0]+.5)/s.gn[0]*2-1)*s.ax,((I[1]+.5)/s.gn[1]*2-1)*s.ay,s.az*.5*(ti.exp(x)-ti.exp(-x)))
    @ti.func
    def gs(s,f,p):
        q=v3((p[0]/s.ax*.5+.5)*s.gn[0],(p[1]/s.ay*.5+.5)*s.gn[1],s.gz(p[2])*s.gn[2])-.5; i=ti.floor(q); w=q-i; I=i.cast(ti.i32); r=0.; m=ti.Vector([s.gn[0]-1,s.gn[1]-1,s.gn[2]-1])
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=(w[0] if a else 1-w[0])*(w[1] if b else 1-w[1])*(w[2] if c else 1-w[2])*f[ti.max(ti.min(I+ti.Vector([a,b,c]),m),0)]
        return r
    @ti.func
    def grain(s,X,sd,q,m,pw,cap): # 管子是一股绷紧的场：大的起伏定粗细，细的纹理顺着管子拉成丝，不是一粒粒的；X 是跟着管子走的坐标，拉伸时纹理一起被拉长；cap：管子的端头，丝在这里收拢成圆的
        r=1.62*ti.exp(-(q/.68)**2)-.74-(1-m)*.16; f=1/.150; a=.40; v=(.35+.65*ti.exp(-(q/.90)**4))*(1-.85*cap); r+=.10*cap; sw=2.6*X[0]/.12; c_=ti.cos(sw*.20); s_=ti.sin(sw*.20); Y=v3(X[0],X[1]*c_-X[2]*s_,X[1]*s_+X[2]*c_)      # 丝略微拧着走
        for c in range(5):
            g=sat(1.7-pw*f*3.)
            if g>0.: q3=v3(Y[0]*(1. if c==0 else GRN),Y[1],Y[2]); r+=a*g*v*n3(q3*f+v3(sd*3.7,sd*1.9,s.P[2]*(1+c*.6)),301+c)
            f*=2.15; a*=ti.select(c==0,1.45,ti.select(c==1,.62,.50))
        return ti.max(r,0.)
    @ti.func
    def tube(s,P,j,pw): # 一根通量管：(以管半径为 1 的距离, 芯的密度, 离管子至少多远, 步子最多多大)。收细的地方管子只有一丝，步子要按那里真实的粗细走，才不会一步跨过去
        A4=s.S0[j]; B4=s.S1[j]; A=v3(A4[0],A4[1],A4[2]); d=v3(B4[0],B4[1],B4[2])-A; l=d.norm(); Q=P-A; k=sat(Q.dot(d)/ti.max(l*l,1e-9)); R=s.SP[j][0]; q=(Q-d*k).norm()/R; nk=s.SP[j][3]; o=0.; fr=1.08*R*(q-1.5); th=9.
        if q<2.7:
            c=d/l; u=v3(-c[1],c[0],1e-5).normalized(); v=c.cross(u); x=k*A4[3]+B4[3]; T=s.P[2]*2.; b=1-ss(1.6,2.7,q); sd=s.SP[j][1]*7.3
            wb=u*(.060*n3(v3(x*4.2,T*.9,sd),61)+.022*n3(v3(x*11.,T*1.6,sd+3.),62))+v*(.045*n3(v3(x*4.2,T*.8,sd+9.),63)); h=ti.round(nk*.5); wp=1-ti.abs(nk-h*2); w1=ti.select(h>.5,wp,1.); w0=ti.select(h<-.5,wp,1.); en=ti.min(1.,ti.min(k*l+.10*(1-w0),l-k*l+.10*(1-w1))/.10)*b; e=(1-k)*l/.085; e0=k*l/.085+ti.select(j==NS-3,0.,9.)
            re=(R*(1+.36*n3(v3(x*6.5,T*1.1,sd*.7),64)*en)*(1-.66*ti.max(w1*ti.exp(-(.55*e)**2),w0*ti.exp(-(.55*e0)**2)))*(1-ti.abs(nk-h*2)*ti.exp(-((k-.5-h*.5)/ti.select(ti.abs(nk)<1.,.14,.28))**2)*b)); q=(Q-d*k-wb*en).norm()/re; fr=1.08*re*(q-1.5); th=ti.select(q<6.,.5*re,9.)   # 两端钉住，管身起伏；越靠近夸克越细，最后散成一缕，没有圆头；快断时中间收细，断开的那一刻正好细到零；断口那一头的收尾（w1、w0）随后才慢慢长出来，所以断开前后两格是连着的
            if q<1.5: m=s.SP[j][2]; o=s.grain(v3(x+Q.dot(c)-k*l,Q.dot(u),Q.dot(v)),s.SP[j][1],q,m,pw,ss(-.55,.35,ti.max(Q.dot(c)-l,-Q.dot(c))/R))*(.55+.45*m)*(1-.72*ti.max(w1*ti.exp(-(.75*e)**2),w0*ti.exp(-(.75*e0)**2)))
        return v4(q,o,fr,th)
    @ti.func
    def calm(s,D): return (1-ti.exp(-D*D*D*.20))*(1+.6*ti.exp(-((D-2.1)/.40)**2))   # 管子把涨落排开：芯外一圈安静，再往外堆起一道边
    @ti.func
    def rough(s,P,i,px): # 剖面的起伏（以画面宽为 1）：各倍频的高度正比于波长，在世界里不动。用的时候只取一成多，再大切面会随着新的倍频倾斜，露出另一批团块
        L=s.P[1]; r=0.
        for j in range(4):
            k=ti.min(ti.floor(L+1.),-1.)-j; e=L-k; f=ti.pow(2.,e); r+=n3(turn(P/s.P[0]*f,ti.cast(k,ti.i32)%89),4100+i*613+ti.cast(k,ti.i32)%4096)/f*ss(-1.,.4,e)*(1-ss(2.,3.,ti.min(L+1.,-1.)-k))
        return r
    @ti.func
    def pen(s): return mix(PEN0,PEN1,ss(.1,1.,s.P[0]))
    @ti.func
    def act(s,P,i,px,cm,th): # 作用量密度的团块：三个规范场分量的平方和高出阈值的地方。每个倍频各有一批团块（表面带着更细的倍频），取并集：
        # 团块在世界里固定不动，拉远时只会缩小；比画面小得多的团块阈值逐渐抬高，慢慢蚀尽；更大的团块离中心更远，只能从边缘进来。返回 (高出阈值多少, 分辨得出的比例, 这个团块比最大的小几个倍频)
        w,L=s.P[0],s.P[1]; p=P/w; y=-9.; dm=0.; vis=0.; Kt=ti.min(L-.5,-2.); k0=ti.floor(Kt-6.); kc=ti.floor(Kt-4.); n=ti.cast(ti.min(ti.floor(L+2.5),-2.)-kc,ti.i32)+1; q=ti.pow(2.,-RQ); F=v3(0.,0.,0.); B=F; kb=kc; nf=ti.cast(kc-k0,ti.i32)
        for j in range(n+nf): # 先算大的几个倍频；只有靠近表面时才回头把细的倍频加到表面上
            fine=j>=n; k=ti.select(fine,k0+j-n,kc+j); e=L-k; f=ti.pow(2.,e); g=sat(1.7-px*f*3.); K=ti.cast(k,ti.i32)
            if j==n:
                if y<-.45: break
                F=v3(0.,0.,0.)
            F*=q
            if g>0.:
                b=s.P[2]*(1+.35*(K%3))+K*1.7; z=ti.max(Kt-k,0.); F+=ti.select(z<2.,ss(0.,.4,g),g)*ss(-6.,-5.,k-Kt)*nv(turn(p*f,K%97),31+i*613+K%4096,ti.cos(b),ti.sin(b))
                if not fine:
                    a=2.4*F.dot(F)*cm-th-s.pen()*z-3.*ss(2.6,4.,z)
                    if a>y: y=a; dm=z; B=F; kb=k
                    if z<1.5: vis=g
            if j==n+nf-1: B+=F*ti.pow(q,kb-kc+1.); y=2.4*B.dot(B)*cm-th-s.pen()*dm-3.*ss(2.6,4.,dm)
        return v3(y,vis,dm)
    @ti.func
    def dens(s,p,px): # (密度, 沿光方向的法线分量, 雾, 离下一处物质至少多远)
        w=s.P[0]; P=p*w; pw=px*w; u1=ti.min(w,1.); e=(.0022/ti.max(w,1.)+px*.7)*w; ld=v3(LD[0],LD[1],LD[2]); free=2.; hs=9.; hz=0.; wide=0.; top=0.; near=9.; d=0.; o=0.; fg=0.
        for i in range(NB):
            c=s.C[i]; x=P-v3(c[0],c[1],c[2]); r=x.norm()/c[3]; hz+=ti.exp(-(r/.80)**2)*ti.select(i==NB-1,.8*s.P[5],1.); y0=ti.exp(-(r/1.15)**2)*ti.select(i==NB-1,0.,1.); wide+=y0; top=ti.max(top,y0); near=ti.min(near,ti.select(i==NB-1,9.,r))
            if r>RL: free=ti.min(free,(r-RL)*c[3]+.01)
            else:
                a0=v3(0.,0.,0.); bn=0.; th=0.; c0=0.; wl=0.; cd=0.; cm=0.; vis=1.; dep=0.; fl=0.; fc=0.
                for it in range(2):
                    Y=P+it*e*ld; X=x+it*e*ld; G=ti.select(i==0,Y,X); D=9.; co=0.; ft=.975
                    for j in range(4): # 第四根是介子：它离开以前，质子里的团块要给它让路。画面比管子窄得多时用变焦中心处的距离，不必逐点算
                        if w>.05 and (j<3 or i==0):
                            jj=ti.select(j<3,i*3+j,NS-3)
                            if s.SP[jj][0]>0.: t=s.tube(Y,jj,pw); D=ti.min(D,t[0]); ft=ti.min(ft,t[2]); hs=ti.min(hs,t[3]); co=ti.max(co,t[1]*ti.select(j<3,1.,0.))
                    if it==0:
                        c0=co; cd=ss(0.,.16,co)*(.55+1.25*co); h2=X[0]*X[0]+X[1]*X[1]; dep=c[2]+s.B[i]-.80*ti.max(h2-.10,0.)-P[2]; bn=((-.803*X[0]+.421*X[1])*1.6*ss(.06,.30,h2)+.421)/ti.sqrt(1+2.56*h2*ss(.06,.30,h2))-.421; free=ti.min(free,ti.max(ti.min(ft,w),0.)+ti.select(D<1.5,0.,.004*u1)); cm=s.calm(mix(s.P[6],D,ss(.05,.12,w)))
                        if i<NB-1 and dep>-.17*u1:
                            rg=0.
                            if dep<.16*u1 or r>.60: rg=s.rough(G,i,px)*u1
                            fr=dep+.12*rg; th=mix(TH0,TH1,ss(.1,1.,s.P[0]))+4.*ss(.0,.05*u1,-fr)+.15*ss(.10,.40,P.norm()+ti.select(i==0,0.,9.))-mix(.85,1.55,ss(.30,.70,ti.select(i==0,P.norm(),9.)))*ss(.05,.50,dep)+1.7*ss(.70,RL,r+.5*rg); a0=s.act(G,i,px,cm,th); k=sat(a0[0]/KW); k=k*k*(3-2*k)*KG; m=ti.min(.55*ti.exp(-1.6*(th-mix(TH0,TH1,ss(.1,1.,s.P[0])))),1.5)*sat(cm); vis=ss(.0,.75,a0[1]); wl=mix(m,k,vis)*ss(-.05*u1,-.03*u1,fr); free=ti.min(free,.009*u1*sat((-a0[0]-.45)*1.6))
                        else: free=ti.min(free,ti.max(-dep-.17*u1,0.)*.75+.004*u1)
                        if wl+cd<.03: break
                    else:
                        if wl>.02: a1=s.act(G,i,px,cm,th); fl=-(a1[0]-a0[0])/(e*34.*ti.max(w,1.)/w*ti.pow(2.,.6*a0[2]))
                        fc=-(co-c0)/(e*22.)
                if wl+cd>0.: d+=wl+cd; o+=ti.max(ti.min(fl*vis+(1-vis)*.36+bn*.9,1.),-1.)*wl+ti.max(ti.min(fc,1.),-1.)*cd; fg+=mix(1.,CORE,ss(.10,1.2,a0[0])*vis)*wl*ti.exp(-ti.max(dep,0.)*mix(8.4/u1,4.8,ss(.10,.40,w)))+cd*TB*mix(1.35,mix(CORE,1.,.20),ss(.08,.62,c0))
        # 核物质云和介子细丝：细丝是两族噪声零值面的交线，固定在核里，绕着核子之间的空隙走
        if w>.08 and wide>.02:
            q=s.Q[None]@P; T=s.P[2]; hz=ti.max(hz-.04,0.); hz*=hz/(hz+.12); hh=.0042*u1*ss(.08,.35,w)*hz/(1+.3*hz)*(1+.55*n3(q*1.3+v3(0.,0.,T*.4),71)); free=ti.min(free,.08+.4*ss(.02,.0,hz)); d+=hh; o+=hh*.2; fg+=hh*.3
            k=ss(.14,.58,wide-top)*ss(.70,1.,near)*(1-ss(.1,.45,P[2]))
            if k>0. and w>.3:
                l=0.; S=q+.24*v3(n3(q*1.7+v3(0.,T*.5,0.),51),n3(q*1.7+v3(T*.5,0.,7.),52),0.)
                for c in range(2):
                    f=.80*(1+c); O=v3(0.,0.,T*.3); a=n3(S*f+O,21+2*c); b=n3(S*f+v3(T*.3,5.,0.),22+2*c); m=ti.sqrt(a*a+b*b)/f; free=ti.min(free,.38*ti.max(m-.04,0.)+.004*u1)
                    if m<.13+pw*2.: # 用梯度换算成到交线的真实距离，丝才处处一样细，不会摊成片
                        ga=v3(0.,0.,0.); gb=v3(0.,0.,0.)
                        for k3 in range(3): h3=v3(0.,0.,0.); h3[k3]=.03; ga[k3]=(n3((S+h3)*f+O,21+2*c)-a)/.03; gb[k3]=(n3((S+h3)*f+v3(T*.3,5.,0.),22+2*c)-b)/.03
                        A=ga.dot(ga); B=gb.dot(gb); G=ga.dot(gb); R=.013+pw*.45; l+=(1-.5*c)*ti.exp(-(B*a*a-2*G*a*b+A*b*b)/(A*B-G*G+1e-3)/(R*R))*(.013/R)**1.4
                l*=k*(.10+.90*ss(.05,.5,n3(q*.7+v3(T*.5,0.,2.),25)))*1.7; d+=l; o+=l*.35; fg+=l
        return v4(d,o/(d+1e-5),fg/(d+1e-5)*ti.exp(-.16*ti.max(.4-P[2],0.)*ss(.10,.40,w)),ti.select(hs<s.dz*w,-ti.max(hs/w,.1*s.dz),free/w))   # 最后一项为负：旁边有比步子还细的管子，下一步只能走这么远
    @ti.kernel
    def bake(s):
        for I in ti.grouped(s.D): s.D[I]=s.dens(s.gp(I),2.2*s.ax/s.gn[0])[0]
    @ti.kernel
    def light(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,sig:ti.f32,ms:ti.f32,ra:ti.f32):
        L=v3(lx,ly,lz); h=2*s.ax/s.gn[0]
        for I in ti.grouped(s.Lt):
            p=s.gp(I); tau=0.; t=h*.8
            for k in range(26):
                q=p+L*t; dt=h*(1+k*.09)
                if q[2]<s.P[3] and ti.abs(q[1])<s.ay*1.3: tau+=s.gs(s.D,q)*dt
                t+=dt
            tau*=sig; s.Lt[I]=ti.exp(-tau)+ms*ti.exp(-tau*.2); o=0.
            for a,b,c in ti.static(ti.ndrange(3,3,3)):
                if ti.static(not(a==1 and b==1 and c==1)): v=v3(a-1.,b-1.,c-1.); o+=s.gs(s.D,p+v*ra)+.6*s.gs(s.D,p+v*ra*2.2)
            s.Am[I]=ti.exp(-o/26*sig*ra*1.5)
    @ti.kernel
    def march(s,sig:ti.f32,key:ti.f32,amb:ti.f32,coc:ti.f32):
        dz=ti.min(s.dz,.05/s.P[0])
        for y,x in s.img:
            p0=v2((x+.5-s.W/2)/s.W,(s.H/2-y-.5)/s.W); j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); T=1.; Cc=0.; z=s.P[3]-j*dz
            for k in range(520):
                p=v3(p0[0],p0[1],z); d=s.dens(p,1./s.W+coc*ti.min(ti.abs(z),1.5)); h=ti.select(d[3]<0,-d[3],ti.max(dz*(1+1.2*ss(.8,1.5,d[0])),d[3]))
                if d[0]>1e-3:
                    a=1-ti.exp(-d[0]*sig*h); u=.5+.5*d[1]; e=T*a; Cc+=e*(key*s.gs(s.Lt,p)*(HG+(1-HG)*(.16+1.05*u*u)+SPC*u**12)+amb*s.gs(s.Am,p))*d[2]*(1-ss(.75,1.,z/s.P[4])); T*=1-a
                    if T<.012: break
                z-=h
                if z<s.P[4]: break
            s.img[y,x]=v2(Cc,T)
    def render(s,sig,key,amb,ms,coc,ra): s.bake(); s.light(*map(float,s.L),sig,ms,ra); s.march(sig,key,amb,coc); return s.img.to_numpy()
# 碳 12 的 12 个核子：每四个一组、边长 1.76 飞米的四面体就是一个 α 粒子，三个 α 排成边长 3.8 飞米的三角形。坐标以第 0 个核子（前面一直在看的那个质子）为原点，它在最前面
NUC=np.array([[0,0,0],[1.71,-.08,.44],[.82,1.43,.62],[1.21,.82,-.99],[-1.79,-2.35,-2.36],[-.49,-3.13,-1.46],[-.82,-1.41,-1.23],[-.11,-1.98,-2.74],[-1.72,1.05,-2.26],[-3.45,1.28,-2.01],[-2.3,2.04,-.92],[-2.52,.29,-.89]])
C0=np.array([-.17,-.09,0.]); NEAR=1   # 质子中心；介子飞向的那个邻居
def turnz(a): c,k=np.cos(a),np.sin(a); return np.array([[c,-k,0],[k,c,0],[0,0,1]])
_V={}   # 几段共用一个渲染器，编译一次
class Core(Shot):
    def setup(s):
        lumen.init()
        if (s.W,s.H) not in _V: _V[s.W,s.H]=Matter(s.W,s.H)
        s.v=_V[s.W,s.H]; g=np.random.default_rng(12); s.arm=[]
        for i in range(12): # 其余核子的 Y：各有各的朝向，平面大致对着镜头
            a=g.uniform(0,6.28); h=g.uniform(0,6.28); n=g.uniform(.3,1.7)*np.array([np.cos(h),np.sin(h)]); L=[]
            for k in range(3): b=a+2.094*k+g.uniform(-.45,.45); l=g.uniform(.26,.50); v=np.array([np.cos(b),np.sin(b),0.]); v[2]=v[0]*n[0]+v[1]*n[1]; L.append(v*l/np.linalg.norm(v)+np.array([0,0,-.06]))
            s.arm.append(L)
        s.v.B.from_numpy(np.r_[0.,.03,g.uniform(.06,.26,10),0.].astype(np.float32))
    def cluster(s,T): # 12 个中心：三个 α 各自轻轻颤动、涨缩，整个核极慢地转；质子不动
        N=NUC-NUC.mean(0); o=[]; R=turnz(.045*(T-29))
        for k in range(3):
            q=N[4*k:4*k+4]; c=q.mean(0); a=.10*np.sin(.7*T+k*2.1)
            for j in range(4): o.append(c*(1+.025*np.sin(.9*T+k*2.1))+turnz(a)@(q[j]-c)*(1+.035*np.sin(1.3*T+j*1.7+k)))
        o=np.array(o)@R.T; s.rot=R.T; return o-o[0]+C0
    def segs(s,T,N): # 全部通量管。质子的一个夸克被拉远，管子绷紧、断开，断口生出一对新的夸克：一个留在质子里，另一个随被拉走的夸克成为介子，被旁边的核子吸收
        wob=lambda i:.018*np.array([np.sin(1.3*T+i*2.),np.cos(1.1*T+i*1.3),np.sin(.9*T+i)]); J=np.array([-.26,-.15,-.01])+wob(5); at=lambda a,l,z=0.:np.array([l*np.cos(np.radians(a)),l*np.sin(np.radians(a)),z])
        pull=E(23.4,25.97,T); snap=T>25.99; rec=1-np.exp(-max(T-25.99,0)/.40); R=.12
        q0=J+at(202,.43,.02)+wob(0); q1=J+at(98,.44,.03)+wob(1); q2=J+at(-42+38*pull,.40+.36*pull,.02)+wob(2); d=q2-J; ln=np.linalg.norm(d); d/=ln; br=.5*ln; m=.40+.20*pull
        L=[(J,q0,.43,0.,R,0,.26,0),(J,q1,.44,0.,R,1,.26,0)]; ms=0.
        if not snap: L.append((J,q2,m,0.,R*(1-.28*pull),2,.30+.70*pull**1.5,.80*E(24.6,25.80,T)+.198*E(25.75,25.985,T))); M=None
        else:
            a=br-(br-.24)*rec; b=br+(ln-.20-br)*rec; tp=.998*(1-rec)**1.5; r=R*(1-.28*(1-rec)); f=.7*(1-rec)+.30; go=N[NEAR]-q2+np.array([-.10,.02,-.30]); u=E(27.3,32.,T); mv=go*u+np.array([0,.10,0])*np.sin(np.pi*u)   # 断口先是两根细到看不见的尖，再往回缩、收圆
            L.append((J,J+d*a,m*.5,0.,r,2,f,2+tp)); M=(J+d*b+mv,q2+mv,m*.5,m*.5,r,2,f,-2-tp); ms=E(26.,27.5,T)
        for i in range(1,12):
            j=N[i]+wob(i+7)*.6
            for k in range(3): L.append((j,j+s.arm[i][k]+wob(i*3+k)*.7,float(np.linalg.norm(s.arm[i][k])),0.,R,3*i+k,.28,0))
        return L,M,ms
    def frame(s,t,w):
        T=s.shot['t0']+t; f=w/1e-15; F=min(f,20.); k=F/f; v=s.v; N=s.cluster(T); L,M,ms=s.segs(T,N); X,Y=np.meshgrid(np.linspace(-1,1,s.W),np.linspace(-.56,.56,s.H)); r2=X*X+Y*Y
        S0=np.zeros((NS,4),np.float32); S1=S0.copy(); SP=S0.copy()
        for i,q in list(enumerate(L))+([(NS-3,M)] if M else []): S0[i]=[*q[0],q[2]]; S1[i]=[*q[1],q[3]]; SP[i]=q[4:8]
        C=np.concatenate([N,np.ones((12,1))],1); C=np.vstack([C,[*((M[0]+M[1])/2),.42] if M else [0,0,-90,.42]]).astype(np.float32); v.S0.from_numpy(S0); v.S1.from_numpy(S1); v.SP.from_numpy(SP); v.C.from_numpy(C); v.Q[None]=s.rot.astype(np.float32).tolist()
        flow=.17*(T-.45*max(T-28,0)); D0=min(float(np.linalg.norm(q[0]+(q[1]-q[0])*np.clip(-q[0]@(q[1]-q[0])/((q[1]-q[0])@(q[1]-q[0])),0,1)))/q[4] for q in L[:3]); zf=min(.6*F+1.6*E(.1,.4,F),1.75); zb=-(.26*F+E(.1,.4,F)+2.8*E(.6,1.5,F))   # 流动时钟；前后边界（飞米）
        for i,x in enumerate((F,np.log2(F),flow,zf/F,zb/F,ms,D0)): v.P[i]=float(x)
        sw=float((1+F**4)**.25); im=v.render(22.*SG*sw,KEY,.06,MS,.010-.005*E(1.,3.,F),.05/sw); c=im[...,0]; tr=im[...,1]
        if k<1: # 画面宽超过 20 飞米以后，按 20 飞米拍好，再缩小放回正中，直到成为一粒软点
            g=max(k,1.6/s.W); B=lambda a:cv2.GaussianBlur(a,(0,0),max(.42/g,.3)) if g>.02 else lens.blur(a,.42/g); M2=np.float32([[1/g,0,(1-1/g)*(s.W-1)/2],[0,1/g,(1-1/g)*(s.H-1)/2]]); c,tr=[cv2.warpAffine(B(x),M2,(s.W,s.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=b) for x,b in ((c,0.),(tr,1.))]
            a=E(np.log(1200),np.log(4600),np.log(f)); c=c*(1+3.2*E(np.log(22),np.log(450),np.log(f)))*(1-a); tr=tr*(1-a)+a
            if a>0: import orbitals; c=c+a*orbitals.speck(s.W,s.H,s.K,w/1e-10,np.zeros((1,3)),np.ones(1))      # 小到两三个像素才换成光点，在那之前一直是核本来的样子；画法与下一段相同
        base=.012*(1.1-.45*np.hypot(X+.25,Y))*E(np.log(.004),np.log(.12),np.log(f))*(1-E(np.log(8.),np.log(60.),np.log(f)))      # 核物质里的那点底光只属于核：从真空进来时由零慢慢起，退出核以后连续地压到零，两头的空都是真正的黑
        return silver((c+base*tr).astype(np.float32))
make=Core
