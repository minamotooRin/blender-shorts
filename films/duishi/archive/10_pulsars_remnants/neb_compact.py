"""中子星、脉冲星风和超新星遗迹的着色。
中子星：表面光线按史瓦西几何弯曲（Beloborodov 近似），能看到的表面超过一半，两个磁极可以同时露面；自转在快门期间积分，所以热斑拉成弧。
脉冲星风：以自转轴为对称轴的体积发光，双环、喷流和圆环波，按相对论束射增亮朝镜头来的一侧。射电与 X 射线辐射在这里转译成可见光。
遗迹碎丝：激波面是起皱的薄壳，只有切着看才亮。用噪声的零值线得到粗细恒定的丝，外缘锐利，内侧拖着弥散的尾。"""
import numpy as np, cv2, taichi as ti
from numba import njit, prange
from shortkit.tix import *; from rnoise import *
@ti.func
def orth(a): b=ti.Vector([0.,0.,1.]).cross(a); b=b.normalized(); return b,a.cross(b)
U=.36   # 史瓦西半径与恒星半径之比
@ti.data_oriented
class Neutron:
    """热辐射的星面。星壳里磁场竖直处导热好，所以两个磁极青白、磁赤道是暗钢色，过渡平滑：流量按 4c²/(1+3c²)（偶极场的倾角）的幂次。细节只有极区极淡的颗粒。"""
    def __init__(s,W,H): s.W,s.H=W,H; s.im=ti.Vector.field(3,ti.f32,(H,W)); s.a=ti.field(ti.f32,(H,W))
    @ti.kernel
    def _d(s,px:ti.f32,cx:ti.f32,cy:ti.f32,ph:ti.f32,dph:ti.f32,ax:ti.f32,ay:ti.f32,az:ti.f32,tilt:ti.f32,mag:ti.f32,lo:ti.f32,hi:ti.f32,spot:ti.f32,wd:ti.f32,limb:ti.f32,gran:ti.f32,pw:ti.f32,T:ti.f32,nr:ti.i32):
        """px：每像素多少个恒星视半径。lo、hi：磁赤道与磁极的亮度；spot、wd：极冠热斑的亮度与大小；limb>0 边缘略亮，<0 略暗；gran：极区颗粒"""
        A=v3(ax,ay,az).normalized(); u,v=orth(A); m=v3(ti.sin(tilt),0.,ti.cos(tilt))
        for y,x in s.im:
            X=v2((x+.5-cx)*px,(cy-y-.5)*px); r=X.norm(); C=v3(0.,0.,0.); cov=0.
            if r<1.+px:
                r1=ti.min(r,.99999); ca=ti.sqrt(1-r1*r1); cp=1-(1-ca)/(1-U); sp=ti.sqrt(ti.max(1-cp*cp,0.)); e=X/ti.max(r,1e-5); n=v3(e[0]*sp,e[1]*sp,cp); cov=sat((1-r)/px+.5); hot=0.; cap=0.; g=0.
                for k in range(nr):
                    a=ph+dph*((k+.5)/nr-.5); q=v3(n.dot(u)*ti.cos(a)+n.dot(v)*ti.sin(a),-n.dot(u)*ti.sin(a)+n.dot(v)*ti.cos(a),n.dot(A)); c1=q.dot(m); c2=c1*c1
                    if gran>0.: # 极区的颗粒与星壳缓慢的不均匀，靠近边缘时按投影变细并淡出
                        pl=px/ti.max(ca,.12); f1=ss(1.1,.35,pl*34.); w=worley3(q*34.+.5*fbm3(q*9.,135,2)+v3(0.,0.,T*.10),141); c1+=.13*fbm3l(q*1.7+.5,137,pl*1.7,7,.56); c2=sat(c1*c1); g+=(ss(.02,.26,w[1]-w[0])-.72)*f1*ss(.62,.95,ti.abs(c1))*.8+(.8*fbm3l(q*7.5,139,pl*7.5,6,.66)-.30*ridge3(q*4.+3.,145,5,.62))*ss(0.,.3,ca)
                    hot+=4*c2/(1+3*c2); cap+=ti.exp((ti.abs(c1)-1)/wd)+.22*ti.exp((ti.abs(c1)-1)/(wd*5.))
                hot/=nr; cap/=nr; g/=nr; I=(lo+(hi-lo)*hot**pw)*(1+gran*g)+spot*cap*(1+gran*g*.6); I*=1+limb*ti.pow(1-ca,2.); h=sat(I*1.15); C=I*mix(v3(.56,.78,1.20),v3(.90,.98,1.10),h)*cov
            if mag>0. and r<9.: # 高速自转平均后的磁层，只剩极淡的弧
                gg=0.; bm=0.; N=26
                for k in range(N):
                    z=(k+.5)/N*8-4
                    if r<1. and z<0.: continue
                    P=v3(X[0],X[1],z); R=P.norm()
                    if R>1.02:
                        for kk in range(3):
                            a=ph+dph*((kk+.5)/3-.5); q=v3(P.dot(u)*ti.cos(a)+P.dot(v)*ti.sin(a),-P.dot(u)*ti.sin(a)+P.dot(v)*ti.cos(a),P.dot(A)); c1=q.dot(m)/R; s2=ti.max(1-c1*c1,1e-4); L=R/s2; b1,b2=orth(m); az_=ti.atan2(q.dot(b2),q.dot(b1)); h=.5+.5*ti.cos(az_*7.+1.3*L); gg+=(ti.exp(-((L-1.75)/.10)**2)+.8*ti.exp(-((L-2.6)/.13)**2)+.55*ti.exp(-((L-3.9)/.20)**2))*h**6/(R*R)*1.6
                            wb=.055*ti.sqrt(R)+.03; an=ti.acos(ti.min(ti.abs(c1),1.)); bm+=ti.exp(-(an/wb)**2)/(R*R)*1.2
                        gg*=1.; bm*=1.
                C+=(v3(.42,.60,.86)*gg+v3(.70,.86,1.12)*bm)*(8./N/3.)*mag*ss(9.,3.,r)*ss(1.,1.35,r)
            s.im[y,x]=C; s.a[y,x]=cov
    def draw(s,px,cx,cy,ph,dph,axis,tilt=1.13,mag=0.,lo=.10,hi=.9,spot=0.,wd=.006,limb=0.,gran=0.,pw=1.6,T=0.,nr=17): s._d(px,cx,cy,ph,dph,*axis,tilt,mag,lo,hi,spot,wd,limb,gran,pw,T,nr); return s.im.to_numpy(),s.a.to_numpy()
def frame_of(axis): # 与着色器里的 orth 一致
    A=np.array(axis,float); A/=np.linalg.norm(A); u=np.cross([0,0,1.],A); u/=np.linalg.norm(u); return u,np.cross(A,u),A
def to_view(q,ph,axis): # 星体坐标 → 视线坐标（z 朝镜头）
    u,v,A=frame_of(axis); c,s=np.cos(ph),np.sin(ph); return (c*q[...,0]-s*q[...,1])[...,None]*u+(s*q[...,0]+c*q[...,1])[...,None]*v+q[...,2:]*A
def to_star(n,ph,axis): u,v,A=frame_of(axis); a,b=n@u,n@v; c,s=np.cos(ph),np.sin(ph); return np.stack([a*c+b*s,-a*s+b*c,n@A],-1)
def project(n): # 星面上一点弯折后落在画面哪里（单位：视半径），以及出射角余弦；背面为负
    ca=1-(1-n[...,2])*(1-U); r=np.sqrt(np.maximum(1-ca*ca,0)); h=np.maximum(np.hypot(n[...,0],n[...,1]),1e-6); return n[...,0]/h*r,n[...,1]/h*r,ca
class Quake:
    """星震的裂纹：沿一条看不见的断层，一段段雁列的发丝细缝先后张开，两头尖、中间略宽，偶尔分叉。只存折线，投影后用细光点连成"""
    def __init__(s,q0,seed=5,step=.0012):
        r=np.random.default_rng(seed); P=[];B=[];I=[]; q0=np.array(q0,float); q0/=np.linalg.norm(q0); e1=np.cross(q0,[.3,.5,.8]); e1/=np.linalg.norm(e1); e2=np.cross(q0,e1)
        def turn(p,d,k): return np.cos(k)*d+np.sin(k)*np.cross(p,d)
        def go(p,d,h): return p*np.cos(h)+d*np.sin(h),d*np.cos(h)-p*np.sin(h)
        def crack(p,d,b,L,w,g): # 一条细缝：小段直、断续偏折，但总方向不变
            n=max(int(L/step),16); acc=0.; hold=0
            for i in range(n):
                if hold<=0: k=r.normal(-.6*acc,.30); acc+=k; d=turn(p,d,k); hold=r.integers(8,32)
                hold-=1; p,d=go(p,d,step); u=(i+.5)/n; P.append(p); B.append(b+i*step*.8); I.append(w*np.sin(np.pi*min(u*1.0+.02,1.))**.7*(.85+.15*np.sin(i*.35+w*20)))
                if g<2 and r.random()<.012: crack(p,turn(p,d,r.choice([-1,1])*r.uniform(.5,1.2)),b+i*step,L*r.uniform(.15,.5)*(1-u*.5),w*r.uniform(.25,.6),g+1)
        for a0,L,w in ((.35,1.30,1.),(3.55,1.10,1.),(1.30,.70,.55),(4.65,.55,.45)):
            p,d=q0,np.cos(a0)*e1+np.sin(a0)*e2; l=0.; sg=r.choice([-1,1])
            while l<L:
                h=r.uniform(.045,.105); k=r.normal(0,.19); d=turn(p,d,k); p,d=go(p,d,h); l+=h; f=1-l/L; m=1+int(r.random()<.45)
                for _ in range(m): o=turn(p,d,np.pi/2); p1,_x=go(p,o,r.normal(0,.010)); crack(p1,turn(p1,d,sg*r.normal(.13,.10)),l,r.uniform(.09,.30)*(.45+.55*f),w*(.35+.65*f)*r.uniform(.45,1.),0)
        s.p=np.array(P); s.b=np.array(B)/max(B); s.i=np.array(I)
    def points(s,ph,axis,grow): # 画面坐标、亮度：前沿最亮，后面留着余温
        n=to_view(s.p,ph,axis); x,y,ca=project(n); on=np.clip((grow-s.b)/.02,0,1); f=s.i*on*(.45+1.5*np.exp(-np.maximum(grow-s.b,0)/.12)); k=(ca>.03)&(f>1e-3); return x[k],y[k],(f*np.clip(ca/.25,0,1))[k]
class Loops:
    """磁层：几束被扭转的偶极场线，极细，亮度随高度变暗；等离子体沿线缓慢流动"""
    def __init__(s,tilt,seed=4,twist=.95):
        r=np.random.default_rng(seed); m=np.array([np.sin(tilt),0,np.cos(tilt)]); b1=np.cross([0,0,1.],m); b1/=np.linalg.norm(b1); b2=np.cross(m,b1); P=[];F=[];S=[]
        for az,L0,n,sp in ((.5,2.35,9,.16),(1.9,3.4,8,.13),(3.3,1.85,8,.18),(4.4,2.9,9,.14),(5.5,4.6,7,.10)):
            for i in range(n):
                L=L0*(1+r.normal(0,.055)); a0=az+r.normal(0,sp); th0=np.arcsin(np.sqrt(1/L)); th=np.linspace(th0,np.pi-th0,2600); R=L*np.sin(th)**2; a=a0+twist*np.cos(th)*(1-.25*r.random()); st,ct=np.sin(th),np.cos(th); P.append((R*st*np.cos(a))[:,None]*b1+(R*st*np.sin(a))[:,None]*b2+(R*ct)[:,None]*m); u=np.linspace(0,1,2600); ds=np.hypot(np.gradient(R),R*np.gradient(th)); F.append(ds/R**1.2*r.uniform(.25,1.)*np.clip((R-1)/.45,0,1)**1.5); S.append(np.stack([u,np.full(2600,r.uniform(0,9))],-1))
        s.p=np.concatenate(P); s.f=np.concatenate(F); s.s=np.concatenate(S)
    def points(s,ph,axis,T):
        n=to_view(s.p,ph,axis); r=np.hypot(n[:,0],n[:,1]); hid=(n[:,2]<0)&(r<1.0); f=s.f*(.55+.45*np.sin(s.s[:,0]*9+s.s[:,1]*3-T*1.6)**2)*np.where(n[:,2]<0,.55,1.)*np.where(r<1,.35,1.); k=~hid; return n[k,0],n[k,1],f[k]
@ti.data_oriented
class Wind:
    """脉冲星风云：单位长度由调用者决定。kind 0 船帆座（双弧加长喷流），1 蟹状星云（环面加圆环波）"""
    def __init__(s,W,H): s.W,s.H=W,H; s.im=ti.Vector.field(3,ti.f32,(H,W)); s.rg=ti.field(ti.f32,6)
    @ti.func
    def hoop(s,ro,nz,Az,rr,sr,hh):
        """薄圆环沿视线的解析积分：不用步进，环再细也没有抖动网点"""
        g=nz*nz/(sr*sr)+Az*Az/(hh*hh); k=sr*sr+nz*nz*hh*hh/(Az*Az); return 1.7725/ti.sqrt(g)*ti.exp(-(ro-rr)**2/k)
    @ti.kernel
    def _d(s,fw:ti.f32,cx:ti.f32,cy:ti.f32,ax:ti.f32,ay:ti.f32,az:ti.f32,T:ti.f32,kind:ti.i32,jet:ti.f32,N:ti.i32):
        A=v3(ax,ay,az).normalized(); u,v=orth(A); px=fw/s.W
        for y,x in s.im:
            P2=v2((x+.5-cx)*px,(cy-y-.5)*px); C=v3(0.,0.,0.); D=2.6; j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); dz=2*D/N; pa=P2[0]*A[0]+P2[1]*A[1]; e=0.
            for m in range(2):
                h0=ti.select(kind==0,ti.select(m==0,.23,-.23),0.); z=(h0-pa)/A[2]
                if (kind==0 or m==0) and ti.abs(z)<9.:
                    P=v3(P2[0],P2[1],z); q=P-A*h0; ro=q.norm()+1e-4; n=q/ro; ru=P.dot(u); rv=P.dot(v); th=ti.atan2(rv,ru); w=fbm3l(P*1.7+v3(0.,0.,T*.12),151,px*1.7,5,.55); wf=fbm3l(v3(ti.cos(th)*2.4+w,ti.sin(th)*2.4,ro*11.-T*.35),155,px*11./ti.abs(A[2])*.7,4,.55); bo=ti.pow(1/(1-.42*n[2]),2.6)*.75
                    if kind==0:
                        ro2=ro+.05*w; e+=(s.hoop(ro2,n[2],A[2],.80,.020,.022)*3.6*(.45+1.1*ti.pow(ti.abs(ti.sin(th*13.+6.*w)),3.)*.7)*(1+.6*wf)+s.hoop(ro2,n[2],A[2],.58,.17,.09)*.22*ti.max(1+2.2*wf,0.))*bo
                    else:
                        ro2=ro+.05*w; e+=s.hoop(ro2,n[2],A[2],.62,.15,.075)*.34*(.75+.35*ti.pow(ti.abs(ti.sin(th*17.+3.*w)),2.))*ti.max(1+2.1*wf,0.)*bo
                        for i in range(6):
                            a=s.rg[i]
                            if a>0.: rr=.10+1.15*(1-ti.exp(-a/1.7)); e+=3.1*s.hoop(ro+.018*w+.012*wf,n[2],A[2],rr,.009+.016*rr,.014+.020*rr)*(.35+.9*ti.pow(ti.abs(ti.sin(th*11.+5.*w+i*1.3)),1.5))*(1+.8*wf)*ti.exp(-a/1.35)*bo*(.6+.8*ss(-.4,.5,w))
            # 喷流：从中心沿自转轴射出，越远甩动越大；在离轴最近处解析积分
            jt=0.; E=v2(u[2],v[2]); E2=E.dot(E); z=A[2]*pa/ti.max(1-A[2]*A[2],.05); dd=v2(0.,0.); h=0.
            for it in range(3):
                h=pa+A[2]*z; l=ti.abs(h); sg=ti.select(h>0.,1.,-1.); am=.030*l+.115*l*l*ti.min(l,1.4); s1=ti.sin(3.3*l-1.9*T+sg*1.1)*am; s2=ti.sin(4.6*l-2.6*T+sg*2.0)*am*.8; dd=v2(P2[0]*u[0]+P2[1]*u[1]+z*u[2]-s1,P2[0]*v[0]+P2[1]*v[1]+z*v[2]-s2)
                if it<2: z-=.8*dd.dot(E)/E2
            l=ti.abs(h); sg=ti.select(h>0.,1.,-1.); q=(dd-E*dd.dot(E)/E2).norm(); wd=.011+.034*l; L=2.35*jet
            if l<L and l>.02: kn=.40+1.1*ss(-.25,.55,fbm3l(v3(h*3.5-sg*T*1.6,dd[0]*6.,dd[1]*6.),153,px*5.,5,.6)); jt=ti.exp(-(q/wd)**2)*1.7725*wd/ti.sqrt(E2)*kn*ti.exp(-l/1.7)*1.9*ss(L,L*.72,l)*(1.35 if sg*A[2]>0. else .85)
            hz=0.
            for k in range(N):
                P=v3(P2[0],P2[1],D-(k+.25+.5*j)*dz); w=fbm3l(P*1.7+v3(0.,0.,T*.12),151,px*1.7,5,.55); h=P.dot(A); hz+=(ti.exp(-(P.dot(P)-h*h)/1.56-(h/.95)**2)*(.030+.11*ti.max(w,0.)) if kind==0 else ti.exp(-P.dot(P)/1.69)*(.012+.09*ti.max(w,0.)))*dz
            s.im[y,x]=v3(.70,.86,1.08)*e+v3(.80,.90,1.04)*jt*1.25+v3(.34,.50,.78)*hz
    def draw(s,fw,cx,cy,axis,T,kind,jet=1.,rings=(),N=72): 
        a=np.zeros(6,np.float32); a[:len(rings)]=rings; s.rg.from_numpy(a); s._d(fw,cx,cy,*axis,T,kind,jet,N); return s.im.to_numpy()
@ti.data_oriented
class Shreds:
    """遗迹碎丝。坐标以遗迹半径为 1"""
    def __init__(s,W,H): s.W,s.H=W,H; s.im=ti.Vector.field(3,ti.f32,(H,W)); s.tr=ti.field(ti.f32,(H,W))
    @ti.func
    def n(s,p,q,fr,sd,px): return fbm3l(p*fr+q,sd,px*fr,6,.50,2.1)
    @ti.kernel
    def _vela(s,fw:ti.f32,cx:ti.f32,cy:ti.f32,T:ti.f32):
        """激波面被压成的薄片，侧着看才成丝：同一层噪声的几条相邻等值线，拧成一股"""
        px=fw/s.W
        for y,x in s.im:
            P=v2((x+.5-cx)*px,(cy-y-.5)*px); C=v3(0.,0.,0.); r=P.norm()
            for i in range(3):
                for sd in range(2):
                    S=ti.select(sd==0,1.,-1.); R0=.76+i*.09; D=v3(P[0],P[1],S*ti.sqrt(ti.max(R0*R0-r*r,0.))); Rs=R0*(1+.26*fbm3(D/ti.max(D.norm(),1e-4)*1.25+i*.9,163,4))
                    if r<Rs:
                        z=ti.sqrt(ti.max(Rs*Rs-r*r,1e-5)); p=v3(P[0],P[1],z*S)/Rs; hx=ti.max(px,1e-5)*1.2; o=v3(i*3.7,sd*5.1,T*.004*(1+i*.3)); am=ss(.05,.62,fbm3(p*1.25+o*2.,191+i,4)+.30*fbm3(p*.7+o,199,2)+.05)
                        if am>.002:
                            wv=v3(fbm3(p*1.4+o,171,4),fbm3(p*1.4+o+4.,173,4),fbm3(p*1.4+o+8.,175,4))*.62; fr=1.35+.35*i; zx=ti.sqrt(ti.max(Rs*Rs-(P[0]+hx)**2-P[1]**2,1e-6)); zy=ti.sqrt(ti.max(Rs*Rs-P[0]**2-(P[1]+hx)**2,1e-6))
                            a=s.n(p+wv,o,fr,181+i*7,px); b=s.n(v3(P[0]+hx,P[1],zx*S)/Rs+wv,o,fr,181+i*7,px); c=s.n(v3(P[0],P[1]+hx,zy*S)/Rs+wv,o,fr,181+i*7,px); g=ti.sqrt((b-a)**2+(c-a)**2)/hx+.30; hue=ss(-.30,.32,fbm3(p*1.1+o,197,2)); m2=.5+.5*fbm3l(p*8.+o,195,px*8.,4,.6); lim=1/ti.max(z/Rs,.50); de=ti.max(px*.78,.0010)
                            for k in range(4):
                                Lk=(k-1.5)*.085*(1+.6*m2); ak=ss(.20,.75,.5+.5*fbm3(p*3.1+o+v3(0.,k*4.3,0.),201+k,3)); dk=de*(1.+1.7*ss(.35,.8,.5+.5*fbm3(p*2.3+o+v3(k*2.9,0.,1.),211+k,3))); q=(a-Lk)/g/dk; qs=ti.sqrt(q*q+.8)-.894; f=(ti.exp(-qs)*(1. if q>0. else .80)+ti.select(q>0.,0.,ti.exp(q/9.)*.14))*ti.min(1.,.0009/px*1.9+.30)*ak*(de/dk)**.5
                                C+=(v3(.38,.58,.66)*(1-hue)+v3(.82,.42,.29)*hue+v3(.30,.29,.28)*f*f)*f*am*(.25+1.1*m2)*lim*ss(0.,.16,z/Rs)*.62
                            C+=(v3(.10,.20,.25)*(1-hue)+v3(.26,.11,.07)*hue)*am*ti.exp(-ti.abs(a)*3.)*(.2+1.2*m2*m2)*lim*.26
            s.im[y,x]=C; s.tr[y,x]=1.
    @ti.kernel
    def _crab(s,fw:ti.f32,cx:ti.f32,cy:ti.f32,T:ti.f32,ex:ti.f32,ey:ti.f32,rot:ti.f32):
        """蟹状星云的笼子：喷出物被星风顶破，挤成一张立体的网，网眼的棱就是丝。红褐是尘埃和铁，青白是电离的表皮"""
        px=fw/s.W
        for y,x in s.im:
            P=rot2(v2((x+.5-cx)*px,(cy-y-.5)*px),-rot); P=v2(P[0]/ex,P[1]/ey); C=v3(0.,0.,0.); t=1.; r=P.norm(); hp=px/ex
            for j in range(6): # 从远到近
                i=ti.select(j<3,2-j,j-3); S=ti.select(j<3,-1.,1.); R0=.56+i*.19; D=v3(P[0],P[1],S*ti.sqrt(ti.max(R0*R0-r*r,0.))); Rs=R0*(1+.20*fbm3(D/ti.max(D.norm(),1e-4)*1.9+i*1.7,163,4))
                if r<Rs:
                    z=ti.sqrt(ti.max(Rs*Rs-r*r,1e-5)); p=v3(P[0],P[1],z*S); o=v3(i*3.7,j*5.1,0.); wv=v3(fbm3(p*2.2+o,171,5,.56),fbm3(p*2.2+o+4.,173,5,.56),fbm3(p*2.2+o+8.,175,5,.56)); fr=2.3+.5*i
                    w1=worley3((p+wv*.30)*fr+o,211+i,.95); w2=worley3((p+wv*.22)*fr*2.7+o,221+i,.95); e1=(w1[1]-w1[0])*.5/fr; e2=(w2[1]-w2[0])*.5/fr/2.7
                    br=ss(-.05,.50,fbm3(p*2.6+o*2.,191+i,3)+.06)*(1-ss(.012,.004,hp)*(.75-1.3*ti.min(ridge3((p+wv*.4)*34.+o,205,4),.9))); m2=.5+.5*fbm3l(p*17.+o,195,hp*17.,4,.62); th=.0022+.0085*br*m2; de=ti.max(hp*.95,th); de2=ti.max(hp*.90,th*.45); lim=ti.min(1/ti.max(z/Rs,.45),2.)*ss(0.,.25,z/Rs)
                    f=ti.exp(-(e1/de)**1.6)*(.25+1.1*m2)*br*ti.min(1.,th/hp*1.4); g=ti.exp(-(e2/de2)**1.6)*(.2+1.0*m2)*br*br*.55*ti.min(1.,th*.45/hp*1.4); sk=ti.exp(-ti.abs(e1-de*1.9)/(de*.8))*br*.16; hue=ss(-.32,.30,fbm3(p*1.7+o,197,3)+.10); d=(f+g)*lim; a=1-ti.exp(-d*ti.select(j<3,.35,.95)); dep=ti.select(j<3,.32,.80)
                    t*=1-a*.75; C=C*(1-a*.75)+((v3(.88,.32,.13)*hue+v3(.72,.50,.36)*(1-hue))*d*(.55+.6*m2)+v3(.40,.62,.70)*(sk*lim+g*(1-hue)*.6))*dep
            s.im[y,x]=C; s.tr[y,x]=t
    def draw(s,fw,cx,cy,kind,T,ex=1.,ey=1.,rot=0.): s._vela(fw,cx,cy,T) if kind==0 else s._crab(fw,cx,cy,T,ex,ey,rot); return s.im.to_numpy(),s.tr.to_numpy()
@njit(fastmath=True,cache=True,parallel=True)
def _threads(o,x,y,c,s,B):
    """并行地铺细光点：画面切成 B 条横带，各带只管自己的行。c 为总光通量"""
    H,W=o.shape[:2]
    for b in prange(B):
        y0,y1=H*b//B,H*(b+1)//B; g=np.empty(128,np.float32)
        for i in range(len(x)):
            r=min(3.*s[i]+1.,60.); q0=max(int(y[i]-r),y0); q1=min(int(y[i]+r)+1,y1); p0=max(int(x[i]-r),0); p1=min(int(x[i]+r)+1,W)
            if q1<=q0 or p1<=p0: continue
            k=.5/(s[i]*s[i]); a=k/np.pi
            for p in range(p0,p1): g[p-p0]=np.exp(-k*(p+.5-x[i])**2)
            for q in range(q0,q1):
                e=a*np.exp(-k*(q+.5-y[i])**2)
                for p in range(p0,p1): f=e*g[p-p0]; o[q,p,0]+=f*c[i,0]; o[q,p,1]+=f*c[i,1]; o[q,p,2]+=f*c[i,2]
class Fingers:
    """瑞利—泰勒指：较重的喷出物被星风顶着，向脉冲星方向垂下来的一束束手指。每一指是二十来股拧在一起的细丝，根部散开、指尖收拢成结；指与指的根部由向外鼓的弧相连，合起来就是那张笼子的网眼。
    坐标单位为光年。丝是有真实粗细的光学薄辉光，沿视线叠加；只存折线，投影后用细光点连成，所以拉远时自然变细变暗，不闪。"""
    def __init__(s,seed=12):
        r=np.random.default_rng(seed); G=[[],[],[],[],[]]   # 位置、段长、粗细、亮度、颜色
        def nz(n,k,g=.55,o=5): # 一维多倍频噪声，k 为基频的周期数
            v=np.zeros(n); a=1.
            for i in range(o): m=max(int(k*2**i),1)+3; v+=a*np.interp(np.linspace(0,m-1.001,n),np.arange(m),r.normal(0,1,m)); a*=g
            return v
        def smooth(v,k): q=np.ones(k)/k; return np.convolve(np.pad(v,k,mode='edge'),q,'same')[k:-k]
        def put(P,wd,br,col): G[0].append(P); G[1].append(np.r_[0,np.linalg.norm(np.diff(P,axis=0),axis=1)]); G[2].append(np.broadcast_to(wd,len(P))); G[3].append(np.broadcast_to(br,len(P))); G[4].append(np.broadcast_to(col,(len(P),3)))
        OR,RD,PA,CY=np.array([1.,.40,.15]),np.array([.62,.16,.055]),np.array([1.,.74,.52]),np.array([.44,.66,.72])
        def bundle(A,B,R0,n,N,tip,gain): # 从 A 到 B 的一束；R0 根部半径
            L=np.linalg.norm(B-A); N=int(np.clip(L*N,360,3200));  d=(B-A)/L; e1=np.cross(d,[.2,.1,1.]); e1/=np.linalg.norm(e1); e2=np.cross(d,e1); u=np.linspace(0,1,N); w=.10*L; sl=np.sin(np.pi*np.minimum(u*1.05,1))
            c=A+np.outer(u,B-A)+np.outer(smooth(nz(N,2,.46,5),N//50)*w*(.25+sl),e1)+np.outer(smooth(nz(N,2,.46,5),N//50)*w*(.25+sl),e2); R=(R0*(1-u)**.75*(1+.35*nz(N,4,.5,3))+.007*L**.5) if tip else R0*(.35+.65*np.abs(2*u-1)**1.5); R=np.maximum(R,.004)
            tw=r.choice([-1,1])*r.uniform(1.2,2.4); body=smooth(np.exp(.9*nz(N,7,.62,5)),N//60); kn=np.zeros(N)
            for k in r.uniform(.25,1.,7): kn+=r.uniform(.4,1.5)*np.exp(-((u-k)/r.uniform(.006,.022))**2)
            if tip: kn+=.9*np.exp(-((1-u)/.03)**2)
            put(c,R*.55+.004,.030*gain*body*(.4+u),RD*.9); put(c,R*.22+.003,.10*gain*body*(.35+kn),OR*.8+RD*.2)
            for i in range(n):
                f=(i+.5)/n; ph=r.uniform(0,6.283)+tw*6.283*u*(1 if i%3 else -.7)+.8*nz(N,5,.5,4); q=np.clip(.25+.75*f**.6+.22*nz(N,5,.5,4),.02,1.7); pe=r.random()<.30; q=q+(np.maximum(u-r.uniform(.3,.8),0)*r.uniform(1.,4.)*(R0/np.maximum(R,.01))*.5 if pe else 0); a0,a1=(0,1) if r.random()<.5 else np.sort(r.uniform(-.1,1.1,2)); en=np.clip((u-a0)/.05,0,1)*np.clip((a1-u)/.05,0,1)*np.clip(u/.18,0,1) if tip else np.clip((u-a0)/.1,0,1)*np.clip((a1-u)/.1,0,1)
                P=c+(R*q*np.cos(ph))[:,None]*e1+(R*q*np.sin(ph))[:,None]*e2+.0045*L**.5*np.stack([nz(N,22,.6,4) for _ in range(3)],-1); b=np.exp(1.05*nz(N,16,.66,5)-.9); b*=en*(.45+.9*body)*(1+.7*kn)*gain*r.uniform(.35,1.1); wd=.0016*L**.35*np.exp(.35*nz(N,9,.5,3))*r.uniform(.6,1.7)*(1+.5*np.minimum(kn,1.5)); h=np.clip(.5+.35*nz(N,4,.5,3),0,1)[:,None]; col=(OR*h+RD*(1-h))*1.; hot=np.clip(b/gain/4.2-.10,0,.75)[:,None]; col=col*(1-hot)+PA*hot*.92; col=CY*r.uniform(.6,1.) if f>.72 and r.random()<.6 else col; put(P,wd,b*(.62 if f>.72 else 1.)*.52,col)
        th=np.array([.42,1.02,1.32,2.05,2.62,3.05,3.55,4.02,4.45,5.02,5.42,5.95])+r.normal(0,.05,12); T1=np.array([.80,.60,.46,.62,.72,.92,.78,.60,.50,.44,.60,.74]); ro=[]
        for ring,(ths,tips,N,n) in enumerate(((th,T1,1300,24),(np.linspace(0,6.283,19)[:-1]+r.normal(0,.10,18),r.uniform(1.35,2.2,18),560,20),(np.linspace(0,6.283,27)[:-1]+r.normal(0,.09,26),r.uniform(2.5,3.6,26),380,16))):
            pr=None; rt=[]
            for a,t in zip(ths,tips):
                R=t*r.uniform(1.6,3.0) if ring==0 else t*r.uniform(1.35,1.75); k=r.normal(0,.42); z=r.uniform(-1,1)*t*.9; A=np.array([R*np.cos(a+k)*1.12,R*np.sin(a+k)*.92,z*1.4]); B=np.array([t*np.cos(a),t*np.sin(a)*.86,z*.8]); rt.append(A); g=r.uniform(.022,.095); bundle(A,B,R*g,int(n*(.5+g*7)),N,True,.25*r.uniform(.5,1.25))
            for i in range(len(rt)): # 相邻两指根部之间的弧
                if r.random()<.85 and np.linalg.norm(rt[i]-rt[(i+1)%len(rt)])<1.1*np.linalg.norm(rt[i]): X,Y=rt[i],rt[(i+1)%len(rt)]; M=(X+Y)*.5*r.uniform(1.12,1.40)+r.normal(0,.10,3)*np.linalg.norm(X); g=np.linalg.norm(X)*r.uniform(.02,.07); bundle(X,M,g,13,N,False,.20); bundle(M,Y,g*.8,13,N,False,.20)
        for i in range(70): # 散落的细丝，方向各异
            a=r.uniform(0,6.283); t=.55+3.*r.random()**1.4; A=np.array([t*np.cos(a),t*.9*np.sin(a),r.uniform(-1,1)*t]); q=r.normal(0,1,3); q[2]*=.4; q-=.5*A/np.linalg.norm(A)*(q@A)/np.linalg.norm(A); bundle(A,A+q/np.linalg.norm(q)*t*r.uniform(.25,.8),t*r.uniform(.008,.03),int(r.integers(2,7)),700,False,.20*r.uniform(.5,1.2))
        s.p,s.l,s.w,s.b,s.c=[np.concatenate(v).astype(np.float32) for v in G]; s.p[:,:2]*=1.
    def draw(s,W,H,fw,cx,cy,T):
        u=W/fw; k=1+.0025*T; x=s.p[:,0]*u*k+cx; y=cy-s.p[:,1]*u*k; w=s.w*u; m=(x>-w*3-4)&(x<W+w*3+4)&(y>-w*3-4)&(y<H+w*3+4)&(s.l>0); x,y,w=x[m],y[m],w[m]; dep=np.clip(.86+.10*s.p[m,2],.55,1.15); f=s.b[m]*dep*s.l[m]*u*w*2.5066; S=np.maximum(w,.62*max(W/1920,.6)); o=np.zeros((H,W,3),np.float32); _threads(o,x,y,s.c[m]*f[:,None],S.astype(np.float32),16); t=np.exp(-cv2.GaussianBlur(o[...,0],(0,0),W*.0016)*.75); return o,t
@ti.data_oriented
class Synch:
    """蟹状星云内部的同步辐射：烟一样的蓝白纤维，沿磁场缠绕"""
    def __init__(s,W,H): s.W,s.H=W,H; s.im=ti.Vector.field(3,ti.f32,(H,W))
    @ti.kernel
    def _d(s,fw:ti.f32,cx:ti.f32,cy:ti.f32,T:ti.f32,ex:ti.f32,ey:ti.f32,rot:ti.f32):
        px=fw/s.W
        for y,x in s.im:
            Q=rot2(v2((x+.5-cx)*px,(cy-y-.5)*px),-rot); P=v2(Q[0]/ex,Q[1]/ey); r=P.norm(); w=v2(fbm2(P*1.5+v2(T*.02,0.),251,4),fbm2(P*1.5+v2(3.,T*.02),253,4)); a=ti.atan2(P[1],P[0]); r2=r*(1+.18*w[0]); e=ti.sqrt(ti.max(1-(r2/.93)**2,0.)); f=ridge2(P*3.2+w*1.5,255,6,.60); g=ridge2(v2(r*7.+w[0]*2.6,a*1.5+w[1]*1.4),257,5,.55); I=e*(.20+.55*f*f+.50*g*g)*(.40+.75*ti.exp(-(r/.40)**2)); s.im[y,x]=v3(.56,.70,.86)*I+v3(.36,.24,.16)*I*r*.8
    def draw(s,fw,cx,cy,T,ex,ey,rot): s._d(fw,cx,cy,T,ex,ey,rot); return s.im.to_numpy()
