"""活的组织：神经元和血管，彩色的体积渲染。几何、光照网格、分层景深都用凝胶（gel.py）那一套，这里多了颜色：光穿过血变红，穿过细胞略微散开。
从下往上依次是：反光膜和视杆的林子（由 retina.py 画，当作最后面的底）、神经网、神经纤维、血管。镜头在它们上方往后退，近处的退得快、虚得厉害，退到比它们高以后它们才从四边收进画面，所以不需要任何出入场。
两盏灯：反光膜的蓝绿光从下面透上来，把细胞照成剪影和亮边；一盏低低的暖光从左上方斜扫过来，让胞体、血管壁有明暗面和湿润的高光。长度单位微米。"""
import numpy as np, cv2, taichi as ti
from shortkit import lens; from shortkit.tix import *; from shortkit.silver import n3; from gel import Gel, NS, LS, LB, SUB
KAPPA=1.15      # 镜头离反光膜多少个画面宽
WALL=.13        # 血管壁占半径的比例
@ti.data_oriented
class Tissue(Gel):
    def __init__(s,W,H,q=1.):
        super().__init__(W,H,q); s.TT=ti.Vector.field(4,ti.f32,(NS,H,W)); s.off=ti.Vector.field(4,ti.f32,(H,W)); s.V=ti.Vector.field(4,ti.f32,(H,W)); s.t3=ti.Vector.field(4,ti.f32,(H,W)); s.kc=ti.Vector.field(3,ti.f32,8); s.Sh=ti.field(ti.f32,(s.gn[0],s.gn[1]))
    @ti.func
    def tube(s,p,c,P:ti.template(),Q:ti.template(),I:ti.template(),J:ti.template(),soft): # 0 神经元 1 轴突 2 血管。返回柔和距离、梯度、深浅、浓淡系数、芯、下一步还能走多远，以及最近那根管子上的位置（路程、横向、深度、编号）和它的粗细、种类
        S=v3(1e-20); G=ti.Matrix.zero(ti.f32,3,3); at=v3(0.); fa=v3(0.); far=v3(1e3); core=0.; cd=1e3; u=v4(0.); best=1e-19; rb=v2(1.,0.); st=1e3
        for m in range(J[c],J[c+1]):
            n=I[m]; up=p[2]-P[n,8]
            if up>s.q[34]+soft: far=ti.min(far,v3(up)); cd=ti.min(cd,up); break
            k=ti.cast(Q[n,0],ti.i32); cut=5.*s.M[ti.min(k,3),0]+soft if k<3 else 2.6*P[n,3]
            if P[n,9]-p[2]>cut: continue
            if up>cut:
                for o in ti.static(range(3)):
                    if k==o: far[o]=ti.min(far[o],up)
                if k>2: cd=ti.min(cd,up)
                continue
            a=v3(P[n,0],P[n,1],P[n,2]); e=v3(P[n,4],P[n,5],P[n,6])-a; q=p-a; t=sat(q.dot(e)/(e.dot(e)+1e-9)); g=q-e*t; l=g.norm()+1e-6; r=mix(P[n,3],P[n,7],t)
            if k<3:
                b=s.M[k,0]; d=l-r
                for o in ti.static(range(3)):
                    if k==o: far[o]=ti.min(far[o],d)
                if d<b*5.+soft:
                    v=Q[n,3]*ti.exp(ti.min(-d/b,40.)); core+=Q[n,2]*ti.exp(-(l/(.45*r))**2)
                    if v>best: best=v; L=ti.sqrt(e[0]*e[0]+e[1]*e[1])+1e-6; u=v4(mix(Q[n,5],Q[n,6],t),(e[0]*g[1]-e[1]*g[0])/L,g[2],Q[n,7]); rb=v2(r,Q[n,8])
                    for o in ti.static(range(3)):
                        if k==o:
                            S[o]+=v; at[o]+=v*Q[n,1]; fa[o]+=v*Q[n,4]
                            for x in ti.static(range(3)): G[o,x]+=v*g[x]/l
            else: core+=Q[n,2]*ti.exp(-(l/r)**2); cd=ti.min(cd,l-2.*r)
        d=v3(0.)
        for o in ti.static(range(3)): d[o]=-s.M[o,0]*ti.log(S[o]) if S[o]>1.1e-20 else far[o]; st=ti.min(st,d[o] if S[o]>1.1e-20 else far[o]-2.5*s.M[o,0]); at[o]/=S[o]; fa[o]/=S[o]
        return d,G,at,fa,core,ti.min(st,cd),u,rb
    @ti.func
    def thick(s,d,fa,h): # 三种材质的浓度
        r=v3(0.)
        for o in ti.static(range(3)): r[o]=s.M[o,2]*fa[o]*ss(h,-h-s.M[o,3],d[o])*(1+s.M[o,4]*ti.exp(-((d[o]+s.M[o,3]*.5)/(s.M[o,3]*.5+h))**2))
        return r
    @ti.kernel
    def bakeT(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),I:ti.types.ndarray(dtype=ti.i32,ndim=1),J:ti.types.ndarray(dtype=ti.i32,ndim=1)):
        dz=(s.q[9]-s.q[8])/s.gn[2]; h=ti.max(s.q[6]/s.gn[0],.5*dz)*1.1
        for K in ti.grouped(s.D):
            p=s.gp(K); c=s.tile(p[0],p[1]); r=0.; z=p[2]
            if c>=0:
                if J[c]<J[c+1]:
                    for m in range(SUB):
                        p[2]=z+((m+.5)/SUB-.5)*dz; d,G,at,fa,core,st,u,rb=s.tube(p,c,P,Q,I,J,h); e=s.thick(d,fa,h); r+=e[0]+e[1]+s.q[35]*fa[2]*ss(h,-h,d[2]+WALL*rb[0])
                        if ti.min(d[0],ti.min(d[1],d[2]))>h+dz: break      # 离什么都远，这一格是空的
            s.D[K]=r/SUB
    @ti.func
    def cells(s,u,r,kind,px,F,v): # 血管里的红细胞，返回浓淡。毛细血管里排成单列，粗的血管里挤成一缕缕。血流得太快、一格快门里就错开好几个细胞时，自然抹匀
        id=ti.cast(u[3],ti.i32); den=1.; rho=ti.sqrt(u[1]*u[1]+u[2]*u[2])/r
        if kind<.5:
            x=(u[0]-F*95.)/12.5; f0=ti.floor(x); K=ti.cast(f0,ti.i32); f=x-f0-.5-.25*(rnd2(K,id,141)-.5); on=.35+.65*rnd2(K,id,142); on=on if rnd2(K,id,143)>.12 else 0.; b=1/(1+(v*95./30./5.)**2); e2=(f/.40)**2+(rho*(.88+.25*f))**2; l=sat(1.6-3.2*px/8.)*b; den=mix(.62,.16+1.25*on*ss(1.35,.45,e2),l)
        else:
            dr=1. if kind<1.5 else -.62; b=1/(1+(v*ti.abs(dr)*300./30./9.)**2); q=v3(u[0]-300.*dr*F,u[1],u[2]); w3=sat(1.6-3.2*px*s.G/7.5)*b; w1=sat(1.6-3.2*px*s.G/40.)
            den=1+.30*w1*n3(v3(q[0]/46.,q[1]/11.,q[2]/11.+id*.37),143)+.85*w3*n3(q/v3(5.6,4.2,4.2),146)+.45*w3*n3(q/v3(2.9,2.4,2.4),147)
        return ti.max(den,.05)
    @ti.kernel
    def blood(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),I:ti.types.ndarray(dtype=ti.i32,ndim=1),J:ti.types.ndarray(dtype=ti.i32,ndim=1),Z:ti.types.ndarray(dtype=ti.f32,ndim=2),t0:ti.types.ndarray(dtype=ti.f32,ndim=2),ls:v3,lb:v3,edge:ti.types.ndarray(dtype=ti.f32,ndim=1),T_:ti.f32,F:ti.f32,vel:ti.f32,V:ti.f32):
        H=(ls+v3(0.,0.,1.)).normalized(); K=s.kc[0]; B=s.kc[1]; Am=s.kc[2]
        for y,x in ti.ndrange(s.H,s.W):
            px=s.q[0]/s.W; pr=px*s.G; p0=v2((x+.5-s.W*.5)*px,(s.H*.5-y-.5)*px); c=s.tile(p0[0],p0[1]); T=v3(1.); C=v3(0.); Ts0=v3(1.); sl=0; off=v2(0.); wet=0.; z=Z[c,0]; zb=ti.max(Z[c,1],s.q[8]-20.); skip=1; j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y))
            for k in range(NS): s.S[k,y,x]=v4(0.); s.TT[k,y,x]=v4(0.)
            if J[c]<J[c+1]:
                for it in range(s.maxit):
                    Ta=(T[0]+T[1]+T[2])/3
                    if z<zb or Ta<.01: break
                    p=v3(p0[0],p0[1],z); h=.9*pr+s.q[26]*ti.abs(z-s.q[27])*.30; d,G,at,fa,core,st,u,rb=s.tube(p,c,P,Q,I,J,h); dm=st-h
                    if dm>1e-3: z-=ti.max(dm*.92,.7*pr); skip=1; wet=0.; continue
                    ds=1e3
                    for o in ti.static(range(3)):
                        if d[o]<h*1.5+s.M[o,3]: q=ti.min(s.M[o,5],.30*rb[0]) if o<2 else ti.max(.22*rb[0],.5); ds=ti.min(ds,ti.max(q if d[o]<-1.5*s.M[o,3]-h else ti.min(q,.30*s.M[o,3]),.30*h))
                    ds=ti.max(ti.min(ds,6.),.7*pr)
                    if skip==1: skip=0; z-=ds*j; continue
                    r=s.thick(d,fa,h); lum=0.; den=1.; kind=rb[1]
                    if d[2]<h: lum=fa[2]*ss(h,-h-.04*rb[0],d[2]+WALL*rb[0]); den=s.cells(u,rb[0],kind,px,F,vel) if lum>.01 else 1.
                    cw=turn(p*.16,3); cw[2]+=s.q[17]*.12; cl=ti.max(1+.45*n3(cw,71)+.35*n3(cw*2.6,72)*sat(1.6-px*s.G*.42*3.),.2); r[0]*=cl; r[1]*=mix(1.,cl,.5); r[2]*=ti.min(ti.max(12./rb[0],1.),1.6)
                    ab=mix(v3(.0270,.076,.074),v3(.0160,.060,.058),1. if kind<1.5 else 0.)*(3.4 if kind<.5 else mix(1.15,.62,ss(8.,40.,rb[0])))*den*lum*(.66+.34*s.q[37]); tot=r[0]+r[1]+r[2]; sc=ab[1]*v3(1.45,.055,.040)*s.q[37]      # 血：红光大多被弹开而不是吸收，所以薄处是透亮的红
                    if tot+ab[1]>1e-5:
                        n=v3(0.);
                        for o in ti.static(range(3)): g=v3(G[o,0],G[o,1],G[o,2]); n+=g/(g.norm()+1e-9)*(r[o]+(ab[1] if o==2 else 0.))
                        n=(n/(tot+ab[1])+v3(0.,0.,1e-3)); sk=ti.exp(-ti.max(-ti.min(d[0],ti.min(d[1],d[2]))-h*.5,0.)/(.10*rb[0]+h))
                        if sk>.02: n+=.16*s.rough(p,px)
                        n=n.normalized(); Ls=s.gs(s.Ts,p); Lb=s.gs(s.Tb,p); ao=s.gs(s.Am,p); w1=sat((n.dot(ls)+.30)/1.30); w1*=ti.sqrt(w1); bk=sat((n.dot(lb)+.35)/1.35); fr=ti.pow(sat(1-ti.abs(n[2])),3.); nh=ti.max(n.dot(H),0.)
                        lit=K*Ls*(.04+.80*w1)+B*Lb*(.10+1.45*bk*bk)+Am*ao; rim=B*fr*(.50*Lb+.05)
                        e=0.; id=ti.cast(ti.round(u[3]),ti.i32)
                        if (r[0]+r[1])>.3*tot and id>=0 and id<t0.shape[0]:
                            for a in ti.static(range(2)): xl=u[0]-V*(T_-t0[id,a]); e+=ti.exp(-(xl/(26. if xl>0 else 85.))**2)
                        cy=mix(v3(1.05,.93,.74),v3(.92,.98,1.0),sat(at[0]))      # 胞质里有线粒体，微微发黄；细枝近乎无色
                        cr=sat(core*1.2); a0=1-ti.exp(-(r[0]+r[1])*ds); a2=1-ti.exp(-r[2]*ds)
                        C+=T*(a0*(cy*lit*(mix(1.,.38,cr)+2.2*sat(core-1.3))+rim*1.5*sk+e*v3(1.1,.86,.56)*s.q[36]*(.35+.65*sk))+a2*(v3(.95,.80,.72)*lit*.24+rim*1.2*sk))
                        dn=ti.min(d[0],ti.min(d[1],d[2]))
                        if wet<.5 and dn<.0: # 湿润的表面：每碰到一层，反射一次灯
                            f=mix(.30*sat(fa[0]+fa[1]),1.,sat(fa[2]*2.) if d[2]<.0 else 0.)*sat(rb[0]/(2.*pr)-.5); wet=1.; off-=v2(n[0],n[1])*rb[0]*mix(1.5,.5,sat(fa[2]))*sat(rb[0]/(2.*pr)-.5); R=v3(2*n[2]*n[0],2*n[2]*n[1],2*n[2]*n[2]-1); gw=.055+.9*pr/rb[0]; en=(ti.exp(-((R[2]-.56)/gw)**2)*.055/gw+.22*ti.exp(-((R[2]-.50)/.22)**2))*sat(.10+1.3*(R[1]*.80-R[0]*.35))*sat(.45+1.5*n3(v3(p[0]/70.,p[1]/70.,3.),75)); C+=T*f*s.q[37]*(K*(.12*Ls*ti.pow(nh,14.)+(.25+.75*Ls)*mix(1.4,2.6,ss(8.,24.,rb[0]))*en)+B*fr*.10)
                        red=(K*(.02+.80*w1)*ti.pow(Ls,.6)+v3(.34,.13,.07)*(.10+bk)*ti.sqrt(Lb)+Am*ao)*mix(.03,1.,ti.exp(ti.min(d[2]+WALL*rb[0],0.)/(.17*rb[0])));      # 越往管子中心越深：边上薄，透亮的红；中间厚，沉成石榴色
                        C+=T*(1-ti.exp(-sc*ds))*red
                        T*=ti.exp(-(v3(tot)*.80+ab)*ds); off+=(1-sat(d[2]/h+1.))*v2(n[0],n[1])*ds*.11*ti.min(lum+.2,1.)*fa[2]
                    while sl<NS-1 and z<edge[sl]: Tm=(Ts0[0]+Ts0[1]+Ts0[2])/3; s.S[sl,y,x]=v4(C[0],C[1],C[2],1-Tm); s.TT[sl,y,x]=v4(Ts0[0]-T[0],Ts0[1]-T[1],Ts0[2]-T[2],0.); C=v3(0.); Ts0=T; sl+=1
                    z-=ds
            Tm=(Ts0[0]+Ts0[1]+Ts0[2])/3; s.S[sl,y,x]=v4(C[0],C[1],C[2],1-Tm); s.TT[sl,y,x]=v4(Ts0[0]-T[0],Ts0[1]-T[1],Ts0[2]-T[2],0.)
            for k in range(sl+1,NS): s.S[k,y,x]=v4(0.,0.,0.,1-(T[0]+T[1]+T[2])/3)
            s.off[y,x]=v4(off[0],off[1],0.,0.); s.V[y,x]=v4(T[0],T[1],T[2],0.)
    @ti.kernel
    def drop(s,lx:ti.f32,ly:ti.f32,n:ti.i32,D:ti.f32): # 从瞳孔进来的光落在反光膜上，被血管和细胞挡住的地方留下一片柔和的影子。网格里的坐标已经乘过近大远小，要按高度换回去；快到网格边上时淡掉，影子才会跟着东西一点点进来，不会忽然冒出一大片
        for x,y in ti.ndrange(s.gn[0],s.gn[1]):
            p=s.gp(ti.Vector([x,y,0])); t=0.; dz=(s.q[9]-2.)/n
            for k in range(n): z=2.+(k+.5)*dz; m=1/ti.max(1-z/D,.1); u=v2(p[0]+lx*z,p[1]+ly*z)*m; e=ti.max(ti.abs(u[0])/s.q[6],ti.abs(u[1])/s.q[7]); t+=s.gs(s.D,v3(u[0],u[1],z))*dz*ss(.95,.72,e)*ss(.62,.30,z/D)
            s.Sh[x,y]=ti.exp(-t)
    @ti.func
    def shadow(s,p):
        u=(p[0]/s.q[6]*.5+.5)*s.gn[0]-.5; v=(p[1]/s.q[7]*.5+.5)*s.gn[1]-.5; i=ti.floor(u); j=ti.floor(v); a=u-i; b=v-j; a=a*a*(3-2*a); b=b*b*(3-2*b); r=0.
        for d,e in ti.static(ti.ndrange(2,2)): r+=(a if d else 1-a)*(b if e else 1-b)*s.Sh[ti.max(ti.min(ti.cast(i,ti.i32)+d,s.gn[0]-1),0),ti.max(ti.min(ti.cast(j,ti.i32)+e,s.gn[1]-1),0)]
        return r
    @ti.kernel
    def floor(s,Fo:ti.template(),mid:ti.types.ndarray(dtype=ti.f32,ndim=1),a:ti.f32,zf:ti.f32,D:ti.f32): # 最后面的底（颜色, 高度）按它自己的弥散圆分给相邻的两层：焦点移动时虚实是连着变的，不会一级一级地跳
        for y,x in s.V:
            f=Fo[y,x]; T=s.V[y,x]; Tm=(T[0]+T[1]+T[2])/3; c=a*(f[3]-zf)/ti.max(1-f[3]/D,.2); k=0
            while k<NS-2 and c<mid[k+1]: k+=1
            w=sat((mid[k]-c)/ti.max(mid[k]-mid[k+1],1e-6))
            for m in ti.static(range(3)): s.S[k,y,x][m]+=f[m]*T[m]*(1-w); s.TT[k,y,x][m]+=T[m]*(1-w); s.S[k+1,y,x][m]+=f[m]*T[m]*w; s.TT[k+1,y,x][m]+=T[m]*w
            s.S[k+1,y,x][3]=ti.min(s.S[k+1,y,x][3]+Tm*(1-w),1.)
            for l in range(k+2,NS): s.S[l,y,x][3]=1.
    @ti.kernel
    def specks(s,B:ti.types.ndarray(dtype=ti.f32,ndim=2),edge:ti.types.ndarray(dtype=ti.f32,ndim=1)): # 悬浮的微粒
        K=s.kc[0]; Bk=s.kc[1]
        for n in range(B.shape[0]):
            p=v3(B[n,0],B[n,1],B[n,2]); x=(p[0]/s.q[0]+.5)*s.W; y=s.H*.5-p[1]/s.q[0]*s.W; r=B[n,3]; sl=0; m=ti.cast(ti.ceil(r*2.6),ti.i32); i0=ti.cast(ti.floor(y),ti.i32); j0=ti.cast(ti.floor(x),ti.i32)
            while sl<NS-1 and p[2]<edge[sl]: sl+=1
            e=B[n,4]*(K*s.gs(s.Ts,p)+.6*Bk*s.gs(s.Tb,p))
            for i in range(ti.max(i0-m,0),ti.min(i0+m+1,s.H)):
                for j in range(ti.max(j0-m,0),ti.min(j0+m+1,s.W)):
                    g=ti.exp(-((j+.5-x)**2+(i+.5-y)**2)/(r*r))*(1-s.S[sl,i,j][3])
                    for a in ti.static(range(3)): s.S[sl,i,j][a]+=g*e[a]
    @ti.kernel
    def grab2(s,k:ti.i32,a:ti.template(),b:ti.template()):
        for y,x in a: a[y,x]=s.S[k,y,x]; b[y,x]=s.TT[k,y,x]
    @ti.kernel
    def over2(s,a:ti.template(),b:ti.template()): # 从前往后叠，红绿蓝各有各的透过率；被挡住没画的部分按比例补回来
        for I in ti.grouped(s.V):
            q=a[I]; t=b[I]; f=ti.min(1/ti.max(1-q[3],.05),20.); C=s.Nn[I]; V=s.V[I]
            for m in ti.static(range(3)): C[m]+=V[m]*q[m]*f; V[m]*=1-ti.min(t[m]*f,1.)
            s.Nn[I]=C; s.V[I]=V
    def round_(s,a,r): # 按半径 r 像素的圆形光圈化开；大的先缩小再化
        b,m=s.t2,1
        if r<=.35: return a
        src=a
        if r>9.: s.shrink(a,s.half[0][0]); a,b=s.half[0]; m=2
        if r>22.: s.shrink(a,s.half[1][0]); a,b=s.half[1]; m=4
        r/=m; n=int(np.clip(r*r*1.3,20,88)); g=max(1.2*r/np.sqrt(n),.45) if r>1.6 else .55*r; s.gau(a,b,1,0,g); s.gau(b,a,0,1,g)
        if r>1.6: s.iris(a,b,float(np.sqrt(max(r*r-2.6*g*g,.1))),n); a,b=b,a
        if m>1: s.grow(a,src,m); return src
        if a is not src: src.copy_from(a)
        return src
    def dust(s,w,T,zf,kp,A): # 离镜头太近的微粒不画；镜头退过去时从零开始显出来，不是忽然冒出一粒
        B=super().dust(w,T,zf,kp,A); m=1/(1-np.clip((B[:,2]-zf)/(kp*w),-4.,.70)); B[:,4]*=lens.sm(2.58,1.6,m); return B
    maxit=220
    def render(s,P,Q,w,zr,look,Fo,t0,T,F,vel,spd):
        """Fo：场 (H,W) 的 vec4：底的颜色与高度，由 bg(off) 先画好。返回 (H,W,3)"""
        g=lambda k,d:float(look.get(k,d)); s.w=w
        zf=g('zf',0.); D=KAPPA*w; a=g('coc',.024)*s.W/w; cm=g('cmax',.045)*s.W; cc=lambda z:a*(z-zf)/max(1-z/D,.2); e=np.array([1.,.52,.18,-.12,-.36,-.75])*min(cm,max(cc(min(zr[1],.8*D)),cc(zr[0])*-1.,1e-3)); inv=lambda c:(c/a+zf)/(1+c/a/D); s.edge=np.array([inv(c) for c in e],np.float32); m=np.array([max(min(e[0]*1.5,cm),(e[0]+e[1])/2+1e-3),(e[0]+e[1])/2,(e[1]+e[2])/2,0.,(e[3]+e[4])/2,(e[4]+e[5])/2,e[5]*1.3],np.float32); s.mid=np.abs(m)
        s.S.fill(0.); s.TT.fill(0.)
        for k,v in enumerate(look['light']): s.kc[k]=ti.Vector([float(x) for x in v])
        if len(P)==0: P=np.zeros((1,8),np.float32); Q=np.zeros((1,9),np.float32)
        px=w/s.W; s.ts=int(np.clip(2**round(np.log2(max(look.get('cell',4.)/px,1.))),8,64)); pd=int(np.ceil(.13*s.W/s.ts))*s.ts; s.pad=(pd,pd); s.tn=(-(-(s.W+2*pd)//s.ts),-(-(s.H+2*pd)//s.ts)); mk=np.array([3.*m[0] for m in look['mat']]+[0.,0.]); I,J,Z,P=s.tiles(P.astype(np.float64),2.*px+.05+mk[Q[:,0].astype(int)])
        M=np.zeros((4,8),np.float32)
        for k,v in enumerate(look['mat']): M[k,:len(v)]=v
        s.M.from_numpy(M); q=[w,pd,pd,s.ts,s.tn[0],s.tn[1],.60*w,.60*w*s.gn[1]/s.gn[0],zr[0],zr[1],0.,.5,0.,.5,1.,0.,g('fr',.35),T,0.,0.,0.,0.,0.,0.,0.,.1,g('coc',.024),zf,0.,0.,0.,0.,1.,0.,5.*max(m[0] for m in look['mat']),g('shade',.05),g('spark',.5),g('blood',1.)]
        for k,v in enumerate(q): s.q[k]=float(v)
        Q=np.ascontiguousarray(Q,np.float32); s.bakeT(P,Q,I,J); s.light(ti.Vector(LS),ti.Vector(LB),18,.22,.045*w); s.drop(-.42,.30,48,D); s.Sh.from_numpy(cv2.GaussianBlur(s.Sh.to_numpy(),(0,0),1.5)); s.blood(P,Q,I,J,Z,np.ascontiguousarray(t0,np.float32),ti.Vector(LS),ti.Vector(LB),s.edge,T,F,vel,spd)
        s.floor(Fo(s.off),m,a,zf,D)
        if g('dust',0.)>0: B=s.dust(w,T,.15*w,KAPPA,g('dust',0.)); s.specks(B,s.edge)
        s.Nn.fill(0.); s.V.fill(1.)
        for k in range(NS): s.grab2(k,s.t1,s.t3); s.over2(s.round_(s.t1,s.mid[k]),s.round_(s.t3,s.mid[k]))
        return s.Nn.to_numpy()[...,:3]
