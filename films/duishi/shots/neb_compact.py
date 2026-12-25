"""中子星、脉冲星风和超新星遗迹的着色。
中子星：表面光线按史瓦西几何弯曲（Beloborodov 近似），能看到的表面超过一半；自转在快门期间积分，所以热斑拉成弧。
脉冲星风：以自转轴为对称轴的体积发光，双环、喷流和圆环波，按相对论束射增亮朝镜头来的一侧。射电与 X 射线辐射在这里转译成可见光。
遗迹碎丝：激波面是起皱的薄壳，只有切着看才亮。用噪声的零值线得到粗细恒定的丝，外缘锐利，内侧拖着弥散的尾。"""
import numpy as np, taichi as ti
from shortkit.tix import *; from rnoise import *
@ti.func
def orth(a): b=ti.Vector([0.,0.,1.]).cross(a); b=b.normalized(); return b,a.cross(b)
@ti.data_oriented
class Neutron:
    def __init__(s,W,H): s.W,s.H=W,H; s.im=ti.Vector.field(3,ti.f32,(H,W)); s.a=ti.field(ti.f32,(H,W))
    @ti.kernel
    def _d(s,px:ti.f32,cx:ti.f32,cy:ti.f32,ph:ti.f32,dph:ti.f32,ax:ti.f32,ay:ti.f32,az:ti.f32,tilt:ti.f32,crack:ti.f32,grow:ti.f32,mag:ti.f32,base:ti.f32,T:ti.f32,nr:ti.i32):
        """px：每像素多少个恒星视半径。crack>0 画磁星的星壳裂纹"""
        A=v3(ax,ay,az).normalized(); u,v=orth(A); U=.36
        for y,x in s.im:
            X=v2((x+.5-cx)*px,(cy-y-.5)*px); r=X.norm(); C=v3(0.,0.,0.); cov=0.
            if r<1.02:
                ca=ti.sqrt(ti.max(1-r*r,0.)); cp=1-(1-ca)/(1-U); sp=ti.sqrt(ti.max(1-cp*cp,0.)); e=X/ti.max(r,1e-5); n=v3(e[0]*sp,e[1]*sp,cp); cov=sat((1-r)/px*.8+.5); acc=0.; ck=0.; tx=0.
                for k in range(nr):
                    a=ph+dph*((k+.5)/nr-.5); q=v3(n.dot(u)*ti.cos(a)+n.dot(v)*ti.sin(a),-n.dot(u)*ti.sin(a)+n.dot(v)*ti.cos(a),n.dot(A)); m=v3(ti.sin(tilt),0.,ti.cos(tilt)); c1=q.dot(m); acc+=ti.exp((c1-1)/.028)*1.5+ti.exp((c1-1)/.14)*.35+ti.exp((-c1-1)/.028)*1.5+ti.exp((-c1-1)/.14)*.35
                    pl=px/ti.max(ca,.10); tx+=(fbm3l(q*7.,131,pl*8.,5,.6)*.5+.35*fbm3l(q*2.2,133,pl*2.5,3,.5))*ss(0.,.35,ca)
                    if crack>0.:
                        w=worley3(q*2.3+.30*v3(fbm3(q*6.,135,3),fbm3(q*6.+3.,137,3),fbm3(q*6.+7.,139,3)),141); w2=worley3(q*8.3+.12*fbm3(q*19.,143,3),145); th=ti.acos(ti.max(ti.min(c1,1.),-1.)); on=ss(0.,.35,grow*1.55-th*(1+.5*tx/nr)); ck+=(ti.exp(-ti.max(w[1]-w[0],0.)/(.013+.009*grow))*1.0+ti.exp(-ti.max(w2[1]-w2[0],0.)/.020)*.13*ss(.5,1.,grow))*on
                acc/=nr; ck/=nr; tx/=nr; limb=.42+.58*ca; I=base*limb*(.72+1.1*tx)+acc*limb*base*3.0
                C=v3(.66,.85,1.22)*I+v3(1.05,1.12,1.25)*ck*crack
            # 磁层：偶极场线与极轴的光束，自转平均后只剩极淡的弧
            if mag>0. and r<9.:
                g=0.; bm=0.; N=26
                for k in range(N):
                    z=(k+.5)/N*8-4; 
                    if r<1. and z<0.: continue
                    P=v3(X[0],X[1],z); R=P.norm()
                    if R>1.02:
                        for kk in range(3):
                            a=ph+dph*((kk+.5)/3-.5); q=v3(P.dot(u)*ti.cos(a)+P.dot(v)*ti.sin(a),-P.dot(u)*ti.sin(a)+P.dot(v)*ti.cos(a),P.dot(A)); m=v3(ti.sin(tilt),0.,ti.cos(tilt)); c1=q.dot(m)/R; s2=ti.max(1-c1*c1,1e-4); L=R/s2; b1,b2=orth(m); az_=ti.atan2(q.dot(b2),q.dot(b1)); h=.5+.5*ti.cos(az_*7.+1.3*L); g+=(ti.exp(-((L-1.75)/.10)**2)+.8*ti.exp(-((L-2.6)/.13)**2)+.55*ti.exp(-((L-3.9)/.20)**2))*h**6/(R*R)*1.6
                            wd=.055*ti.sqrt(R)+.03; an=ti.acos(ti.min(ti.abs(c1),1.)); bm+=ti.exp(-(an/wd)**2)/(R*R)*1.2
                o=ss(9.,3.,r); C+=(v3(.42,.60,.86)*g+v3(.70,.86,1.12)*bm)*(8./N/3.)*mag*o
            s.im[y,x]=C; s.a[y,x]=cov
    def draw(s,px,cx,cy,ph,dph,axis,tilt=1.13,crack=0.,grow=0.,mag=.3,base=.8,T=0.,nr=17): s._d(px,cx,cy,ph,dph,*axis,tilt,crack,grow,mag,base,T,nr); return s.im.to_numpy(),s.a.to_numpy()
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
