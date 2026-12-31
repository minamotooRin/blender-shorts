"""凝胶：分子与蛋白共用的体积渲染器。电子云的收尾、视黄醛、信号级联三段都由它成像，所以同一个东西前后只有一种样子。
分子不是石膏像，是一团团电子密度泡在水里：没有硬壳，光进得去也出得来。所以这里不求“表面”，而是沿视线把密度一点点积起来——
越靠边越薄，逆光从薄处漏出来，自然就是一圈亮边；越往里越浓，看得见原子核、主链这些更密的芯。布光照暗场摄影的办法：一盏低低的侧光，一盏从背后斜射的强光，其余全是黑的。
几何是一串圆头圆柱（一颗原子就是两端重合的圆柱），同一种材质之间柔和地融在一起；视线都是竖直的，近大远小在进来之前就乘进坐标里，所以按图块分好名单以后每个像素只看很少几个物体。
景深：视线上的光按离焦的远近分进几层，各层按各自的弥散圆化开再归一，亮点会变成真正的光斑。没有随机采样，帧间稳定。长度单位纳米。"""
import numpy as np, taichi as ti; from shortkit import lens; from shortkit.stage import detail
from shortkit.tix import *; from shortkit.silver import n3
LS=np.array([-.80,.50,.36]); LS/=np.linalg.norm(LS)      # 侧光：左上方，压得很低
LB=np.array([.46,-.40,-.80]); LB/=np.linalg.norm(LB)      # 逆光：从右下方的背后射过来
NM=4      # 材质：0 分子的电子云，1 主链（浓的芯），2 侧链与水，3 裹着整个蛋白的水合层
NS=7      # 景深分几层
SUB=4      # 算光照的格子上下多厚，就在这个厚度里取几处平均；取一处的话，格子在细分子上滑过时会一明一暗
def seat(B,edge): # 微粒落在景深的哪一层：多一列层号。靠近两层的交界时按远近分给两层，一层渐渐让给另一层，免得穿过交界的那一格里忽然变实、冒出一个亮点
    e=np.asarray(edge,float); g=-np.diff(e); h=.3*np.minimum(np.r_[g[0],g],np.r_[g,g[-1]]); z=B[:,2]; O=[]
    u=np.clip((z[:,None]-e)/h*.5+.5,0,1); u=u*u*(3-2*u); w=np.c_[u[:,:1],u[:,1:]*(1-u[:,:-1]),1-u[:,-1:]]      # u：在第几条交界之前占几成；w：分到各层的份
    for q in range(len(e)+1): i=w[:,q]>1e-4; O.append(np.c_[B[i,:4],B[i,4]*w[i,q],np.full(i.sum(),q)])
    return np.ascontiguousarray(np.concatenate(O),np.float32)
@ti.data_oriented
class Gel:
    def __init__(s,W,H,q=1.):
        s.W,s.H,s.G=W,H,detail(W); g=int(np.clip(W/9,72,176)*q); s.gn=(g,int(g*max(.60,H/W+.04)),56); f3=lambda n:ti.field(ti.f32,n); s.D,s.Ts,s.Tb,s.Am=[f3(s.gn) for _ in range(4)]
        s.M=ti.field(ti.f32,(NM,8)); s.q=ti.field(ti.f32,40); s.S=ti.Vector.field(4,ti.f32,(NS,H,W)); s.t1=ti.Vector.field(4,ti.f32,(H,W)); s.t2=ti.Vector.field(4,ti.f32,(H,W)); s.Nn=ti.Vector.field(4,ti.f32,(H,W)); s.Hm=ti.Vector.field(4,ti.f32,(H,W)); s.half=[(ti.Vector.field(4,ti.f32,(H//k,W//k)),ti.Vector.field(4,ti.f32,(H//k,W//k))) for k in (2,4)]; s.Fg=ti.Vector.field(4,ti.f32,(NS,s.gn[0],s.gn[1]))
    # ---------- 名单 ----------
    def tiles(s,P,mg): # 每个图块里有谁。画幅四边各多留一截，画外的东西也要挡光。返回 (名单, 每块的起点, 每块的最高最低处)
        w=s.w; p=w/s.W; ts=s.ts; pw,ph=s.pad; tw,th=s.tn; R=np.maximum(P[:,3],P[:,7])+mg; x0,x1=np.minimum(P[:,0],P[:,4])-R,np.maximum(P[:,0],P[:,4])+R; y0,y1=np.minimum(P[:,1],P[:,5])-R,np.maximum(P[:,1],P[:,5])+R; f=lambda v,o,n:np.clip(np.floor((v/p+o)/ts),-1,n).astype(np.int64); X,Y=s.W/2+pw,s.H/2+ph
        a,b,c,d=f(x0,X,tw),f(x1,X,tw),f(-y1,Y,th),f(-y0,Y,th); a,c=np.maximum(a,0),np.maximum(c,0); nx,ny=np.minimum(b,tw-1)-a+1,np.minimum(d,th-1)-c+1; m=np.flatnonzero((nx>0)&(ny>0)&(P[:,3]+P[:,7]>0)); n=nx[m]*ny[m]; i=np.repeat(m,n); o=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n); t=(c[i]+o//nx[i])*tw+a[i]+o%nx[i]; hi=np.maximum(P[:,2],P[:,6])+np.maximum(P[:,3],P[:,7]); lo=np.minimum(P[:,2],P[:,6])-np.maximum(P[:,3],P[:,7]); g=np.lexsort((-hi[i],t)); i,t=i[g],t[g]; J=np.searchsorted(t,np.arange(tw*th+1)).astype(np.int32)
        Z=np.full((tw*th,2),(-1e6,1e6),np.float32)
        if len(i): k=np.flatnonzero(np.diff(J)>0); Z[k,0]=np.maximum.reduceat((hi+mg)[i],J[k]); Z[k,1]=np.minimum.reduceat((lo-mg)[i],J[k])      # 每块里从高到低排好：视线从上往下走，遇到还够不着的就可以停
        return (i if len(i) else np.zeros(1)).astype(np.int32),J,Z,np.c_[P,hi,lo].astype(np.float32)
    @ti.func
    def field(s,p,c,P:ti.template(),Q:ti.template(),I:ti.template(),J:ti.template(),soft): # p 处各材质的柔和距离（负值在里面）与梯度、芯的浓度、深浅。soft：离焦时把边缘放宽多少
        S=ti.Vector([1e-20,1e-20,1e-20,1e-20]); G=ti.Matrix.zero(ti.f32,4,3); at=ti.Vector([0.,0.,0.,0.]); ex=ti.Vector([0.,0.,0.,0.]); core=0.; far=ti.Vector([9.,9.,9.,9.]); cd=v2(9.,1.)
        for m in range(J[c],J[c+1]):
            n=I[m]; up=p[2]-P[n,8]
            if up>s.q[34]+soft: far=ti.min(far,up); cd=v2(ti.min(cd[0],up),cd[1]); break
            k=ti.cast(Q[n,0],ti.i32); cut=5.*s.M[ti.min(k,3),0]+soft if k<4 else 3.*P[n,3]
            if P[n,9]-p[2]>cut: continue
            if up>cut:
                for o in ti.static(range(4)):
                    if k==o: far[o]=ti.min(far[o],up)
                if k>3 and up<cd[0]: cd=v2(up,P[n,3])
                continue
            a=v3(P[n,0],P[n,1],P[n,2]); e=v3(P[n,4],P[n,5],P[n,6])-a; q=p-a; t=sat(q.dot(e)/(e.dot(e)+1e-12)); g=q-e*t; l=g.norm()+1e-7; r=mix(P[n,3],P[n,7],t)
            if k<4:
                b=s.M[k,0]; d=l-r
                for o in ti.static(range(4)):
                    if k==o: far[o]=ti.min(far[o],d)      # 太远的不进求和，但要记着还有多远，步子才不会跨过去
                if d<b*5.+soft:
                    v=Q[n,3]*ti.exp(ti.min(-d/b,40.)); g/=l; rc=s.M[k,1]*r; core+=Q[n,2]*ti.exp(-(l/rc)**2) if rc>0. else 0.
                    for o in ti.static(range(4)):
                        if k==o:
                            S[o]+=v; at[o]+=v*Q[n,1]; ex[o]+=v*Q[n,4]
                            for x in ti.static(range(3)): G[o,x]+=v*g[x]
            else: # 只有芯没有外形：原子核和键
                core+=Q[n,2]*(.55*ti.exp(-(l/r)**2)+1.3*ti.exp(-l/(.22*r)))      # 靠近原子核有个尖
                if l-2.2*r<cd[0]: cd=v2(l-2.2*r,r)
        d=ti.Vector([0.,0.,0.,0.]); st=9.
        for o in ti.static(range(4)): d[o]=-s.M[o,0]*ti.log(S[o]) if S[o]>1.1e-20 else far[o]; st=ti.min(st,d[o] if S[o]>1.1e-20 else far[o]-2.5*s.M[o,0]); at[o]/=S[o]; ex[o]/=S[o]
        return d,G,at,ex,core,cd,st
    @ti.func
    def rough(s,p,px): # 表面极轻的起伏，只推法线不改外形：让高光碎成水光，而不是塑料那种整片的亮斑
        r=v3(0.); f=s.q[16]; a=1.
        for o in range(4):
            g=sat(1.6-px*s.G*f*3.)
            if g>0.: u=turn(p*f,o)+3.7*o; u[2]+=s.q[17]*(1+.4*o); r+=a*g*v3(n3(u,21+o),n3(u+9.1,31+o),n3(u+17.3,41+o))
            f*=2.1; a*=.62
        return r
    @ti.func
    def dens(s,d,core,h): # 各材质的浓度：从边缘往里慢慢变浓，没有硬壳
        r=ti.Vector([0.,0.,0.,0.,0.])
        for o in ti.static(range(4)): r[o]=s.M[o,2]*ss(h,-h-s.M[o,3],d[o])*(1+s.M[o,4]*ti.exp(-((d[o]+s.M[o,3]*.5)/(s.M[o,3]*.5+h))**2))
        r[4]=s.q[15]*core; return r
    # ---------- 光 ----------
    @ti.func
    def tile(s,x,y): # 世界坐标 → 图块编号，画幅外多留的一截以外返回 -1
        i=ti.cast(ti.floor((x/s.q[0]*s.W+s.W*.5+s.q[1])/s.q[3]),ti.i32); j=ti.cast(ti.floor((-y/s.q[0]*s.W+s.H*.5+s.q[2])/s.q[3]),ti.i32); tw=ti.cast(s.q[4],ti.i32); th=ti.cast(s.q[5],ti.i32); r=-1
        if i>=0 and i<tw and j>=0 and j<th: r=j*tw+i
        return r
    @ti.func
    def gp(s,I): n=v3(s.gn[0],s.gn[1],s.gn[2]); u=(I.cast(ti.f32)+.5)/n; return v3((u[0]*2-1)*s.q[6],(u[1]*2-1)*s.q[7],mix(s.q[8],s.q[9],u[2]))
    @ti.func
    def gs(s,f,p): # 三线性，网格外夹住
        n=v3(s.gn[0],s.gn[1],s.gn[2]); u=v3(p[0]/s.q[6]*.5+.5,p[1]/s.q[7]*.5+.5,(p[2]-s.q[8])/(s.q[9]-s.q[8]))*n-.5; i=ti.floor(u); w=u-i; K=i.cast(ti.i32); r=0.; m=ti.Vector([s.gn[0]-1,s.gn[1]-1,s.gn[2]-1])
        for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=(w[0] if a else 1-w[0])*(w[1] if b else 1-w[1])*(w[2] if c else 1-w[2])*f[ti.max(ti.min(K+ti.Vector([a,b,c]),m),0)]
        return r
    @ti.kernel
    def bake(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),I:ti.types.ndarray(dtype=ti.i32,ndim=1),J:ti.types.ndarray(dtype=ti.i32,ndim=1)):
        dz=(s.q[9]-s.q[8])/s.gn[2]; h=ti.max(s.q[6]/s.gn[0],.5*dz)*1.1
        for K in ti.grouped(s.D):
            p=s.gp(K); c=s.tile(p[0],p[1]); r=0.; z=p[2]; on=1 if c>=0 else 0
            for m in range(SUB): # 一格上下各处都取到再平均：格子随画面放宽在物体上滑过时，总量不变，明暗才不会一格一闪
                p[2]=z+((m+.5)/SUB-.5)*dz
                if on==1:
                    if J[c]<J[c+1]: d,G,at,ex,core,cd,st=s.field(p,c,P,Q,I,J,h); u=s.dens(d,core,h); r+=u[0]+u[1]+u[2]+u[3]+.3*u[4]; on=0 if ti.min(st,cd[0])>h+dz else 1      # 离什么都远，这一格是空的
                if s.q[10]>0.: r+=s.q[11]*ss(h,-h-.2,p[2]-s.sheet(v2(p[0],p[1]))[0])
            s.D[K]=r/SUB
    @ti.kernel
    def spread(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),a:ti.f32): # 画面宽到光照网格的一格比蛋白还粗时，逐点取样会漏：改成把每颗的质量摊进周围八格。a：换过来多少
        n=v3(s.gn[0],s.gn[1],s.gn[2]); c=v3(2*s.q[6]/n[0],2*s.q[7]/n[1],(s.q[9]-s.q[8])/n[2]); V=c[0]*c[1]*c[2]
        for I in ti.grouped(s.D): s.D[I]*=1-a
        for m in range(P.shape[0]):
            k=ti.cast(Q[m,0],ti.i32)
            if k<4:
                r=.5*(P[m,3]+P[m,7]); L=(v3(P[m,4],P[m,5],P[m,6])-v3(P[m,0],P[m,1],P[m,2])).norm(); w=a*.62*s.M[k,2]*Q[m,3]*3.1416*r*r*(1.333*r+L)/V; g=(v3(P[m,0]+P[m,4],P[m,1]+P[m,5],P[m,2]+P[m,6])*.5-v3(-s.q[6],-s.q[7],s.q[8]))/c-.5; i=ti.floor(g); f=g-i; K=i.cast(ti.i32)
                for x,y,z in ti.static(ti.ndrange(2,2,2)):
                    J=K+ti.Vector([x,y,z])
                    if 0<=J[0]<s.gn[0] and 0<=J[1]<s.gn[1] and 0<=J[2]<s.gn[2]: s.D[J]+=w*(f[0] if x else 1-f[0])*(f[1] if y else 1-f[1])*(f[2] if z else 1-f[2])
    @ti.kernel
    def light(s,ls:v3,lb:v3,n:ti.i32,ms:ti.f32,ra:ti.f32):
        h=2*s.q[6]/s.gn[0]
        for K in ti.grouped(s.Ts):
            p=s.gp(K); a=0.; b=0.; t=h*.9
            for k in range(n):
                dt=h*(1+k*.16); q=p+ls*t
                if q[2]<s.q[9] and ti.abs(q[1])<s.q[7]*1.1 and ti.abs(q[0])<s.q[6]*1.1: a+=s.gs(s.D,q)*dt
                q=p+lb*t
                if q[2]>s.q[8] and ti.abs(q[1])<s.q[7]*1.1 and ti.abs(q[0])<s.q[6]*1.1: b+=s.gs(s.D,q)*dt
                t+=dt
            s.Ts[K]=(ti.exp(-a)+ms*ti.exp(-a*.22))/(1+ms); s.Tb[K]=(ti.exp(-b)+ms*ti.exp(-b*.22))/(1+ms); o=0.
            for x in ti.static(range(3)):
                for e in ti.static((-1.,1.)): g=v3(0.); g[x]=e*ra; o+=s.gs(s.D,p+g)+.7*s.gs(s.D,p+g*2.3)
            s.Am[K]=ti.exp(-o*ra*.28)
        for x,y in ti.ndrange(s.gn[0],s.gn[1]): # 上下相邻三层匀一匀：一层层的落差小了，物体在层与层之间时明暗就接得上
            for f in ti.static((s.Ts,s.Tb,s.Am)):
                a=f[x,y,0]
                for z in range(s.gn[2]): b=f[x,y,z]; c=f[x,y,ti.min(z+1,s.gn[2]-1)]; f[x,y,z]=.25*a+.5*b+.25*c; a=b
    # ---------- 膜 ----------
    @ti.func
    def sheet(s,p): # 膜面的高低：液晶一样的双分子层，慢慢起伏
        T=s.q[17]; u=p/s.q[14]; return v2(s.q[12]+s.q[13]*(.55*n3(v3(u[0]*.11,u[1]*.11,T*.22),15)+.24*n3(v3(u[0]*.33,u[1]*.33,T*.35),16)),0.)
    @ti.func
    def heads(s,w,f,T,sd): # 脂质的头部：一粒粒圆丘，各自慢慢晃。返回到最近一粒中心的距离（以间距为 1）与它的编号
        c=ti.floor(w); I=c.cast(ti.i32); a=9.; b=9.; h=0.
        for m in range(9):
            i=I[0]+m%3-1; j=I[1]+m//3-1; e=v2(rnd2(i,j,sd),rnd2(i,j,sd+1)); o=v2(i+.5,j+.5)+.42*v2(ti.sin(e[0]*6.28+T*f*(1+e[1])),ti.sin(e[1]*6.28+T*f*(1.3+e[0]))); d=(o-w).norm()
            if d<a: b=a; a=d; h=e[0]
            elif d<b: b=d
        return v3(a,b,h)
    @ti.kernel
    def film(s,G:ti.types.ndarray(dtype=ti.f32,ndim=2)): # 膜面的高度和斜率。视线竖直，先逐像素算好
        T=s.q[17]
        for y,x in s.Hm:
            px=s.q[0]/s.W; q=v2((x+.5-s.W*.5)*px,(s.H*.5-y-.5)*px); u=q/s.q[14]; h=s.sheet(q)[0]; w=u+.5*v2(n3(v3(u[0]*.31,u[1]*.31,T*.5),17),n3(v3(u[0]*.31+4.1,u[1]*.31,T*.5),18)); id=.5
            for o in range(2):
                l=mix(.80,.34,ti.cast(o,ti.f32)); lo=sat(1.6-px/s.q[14]/l*3.)
                if lo>0.: c=s.heads(w/l,1.2+.8*o,T,19+4*o); h+=lo*s.q[14]*l*(.34-.22*o)*(ti.sqrt(ti.max(1-(c[0]/.80)**2,0.))-.6)*(.6+.8*c[2]); id=mix(id,c[2],lo*.5)
            for k in range(G.shape[0]): # 裂开时激起的涟漪
                a=G[k,2]
                if a>0.: r=(q-v2(G[k,0],G[k,1])).norm(); v=(r-26.*a)/(3.2+7.*a); h+=ti.exp(-a/1.1)*(1-ti.exp(-a/.08))*.9*ti.exp(-v*v)*ti.cos(v*4.2)/(1+r*.02)
            hole=s.q[18]*(1-ss(.62,1.45,ti.sqrt(((q[0]-.05)/1.95)**2+((q[1]-.10)/1.50)**2)))      # 正中那个蛋白占着的地方没有膜
            s.t1[y,x]=v4(h-6.*hole,hole,id,0.)
        for y,x in s.Hm: px=s.q[0]/s.W; a=s.t1[y,x]; b=s.t1[y,ti.min(x+1,s.W-1)]; c=s.t1[y,ti.max(x-1,0)]; d=s.t1[ti.max(y-1,0),x]; e=s.t1[ti.min(y+1,s.H-1),x]; s.Hm[y,x]=v4(a[0],(b[0]-c[0])/(2*px),(d[0]-e[0])/(2*px),a[1])
    # ---------- 沿视线积分 ----------
    # pr：物体边缘化开多宽、步子多细，按 1080p 的一个像素算。按 4K 的像素算的话，发亮的那层薄边会细一半，整张暗下去将近一成，步数也不够走到底
    @ti.kernel
    def march(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),I:ti.types.ndarray(dtype=ti.i32,ndim=1),J:ti.types.ndarray(dtype=ti.i32,ndim=1),Z:ti.types.ndarray(dtype=ti.f32,ndim=2),ls:v3,lb:v3,edge:ti.types.ndarray(dtype=ti.f32,ndim=1)):
        H=(ls+v3(0.,0.,1.)).normalized(); ks,kb,ka,ksp,krm=s.q[20],s.q[21],s.q[22],s.q[23],s.q[24]; mem=s.q[10]
        for y,x in ti.ndrange(s.H,s.W):
            px=s.q[0]/s.W; pr=px*s.G; p0=v2((x+.5-s.W*.5)*px,(s.H*.5-y-.5)*px); c=s.tile(p0[0],p0[1]); z=-1e6; zb=1e6; T=1.; E=v2(0.,0.); wt=0.; sl=0; hm=s.Hm[y,x]; spot=mix(s.q[32],1.,ti.exp(-(p0.norm()/(.40*s.q[0]))**2)); any_=J[c]<J[c+1]
            for k in range(NS): s.S[k,y,x]=v4(0.)
            if any_: z=Z[c,0]; zb=Z[c,1]
            if mem>0.: z=ti.max(z,hm[0]+.1); zb=ti.min(zb,hm[0]-s.q[19])
            j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); skip=1
            for it in range(s.maxit):
                if z<zb or T<.012: break
                p=v3(p0[0],p0[1],z); cc=s.q[26]*ti.abs(z-s.q[27])*.35; h=.5*pr+cc; dm=1e6; ds=1e6; d=ti.Vector([9.,9.,9.,9.]); G=ti.Matrix.zero(ti.f32,4,3); at=ti.Vector([0.,0.,0.,0.]); ex=at; core=0.
                if any_ and z<Z[c,0] and z>Z[c,1]:
                    d,G,at,ex,core,cd,st=s.field(p,c,P,Q,I,J,h)
                    dm=ti.min(dm,st-h)      # 离得远时，几个物体融在一起会鼓出来一点，步子留出余量
                    for o in ti.static(range(4)):
                        if d[o]<h*1.5+s.M[o,3]: ds=ti.min(ds,s.M[o,5] if d[o]<-1.5*s.M[o,3]-h else ti.min(s.M[o,5],ti.max(.17*s.M[o,3],.30*h)))      # 表层浓度变得快，步子要密
                    dm=ti.min(dm,cd[0]); ds=ti.min(ds,ti.max(.30*(cd[0]+2.2*cd[1]),.10*cd[1])) if cd[0]<1e-4 else ds
                elif any_ and z>=Z[c,0]: dm=z-Z[c,0]+1e-4
                if mem>0.: e=(z-hm[0]); dm=ti.min(dm,ti.max(e-h,0.)*.8+(1e-3 if e>h else 0.)); ds=ti.min(ds,.07*s.q[14] if e<h else 1e6)
                if dm>1e-5: z-=ti.max(dm*.92,.7*pr); skip=1; continue
                ds=ti.max(ti.min(ds,s.q[25]*6.),.7*pr)
                if skip==1: skip=0; z-=ds*j; continue      # 刚进到东西里：起点错开不到一步，步子的印子才不会在表面上连成一圈圈细纹
                r=s.dens(d,core,h); rm=0.; u=turn(p*s.q[16]*.42,3); u[2]+=s.q[17]*.35; cl=ti.max(1+s.q[33]*(1.1*n3(u,71)+.7*n3(u*2.3,72)),.15)      # 胶里面本来就有疏有密
                for o in ti.static(range(4)): r[o]*=cl
                if mem>0.: rm=s.q[11]*ss(h,-h-.35*s.q[14],z-hm[0])*(1-hm[3])
                tot=r[0]+r[1]+r[2]+r[3]+r[4]+rm
                if tot>1e-4:
                    a=1-ti.exp(-tot*ds)
                    if a*T>2e-4:
                        n=v3(0.); al=0.; tr=0.; sk=0.; exc=0.
                        for o in ti.static(range(4)): g=v3(G[o,0],G[o,1],G[o,2]); f=r[o]/tot; n+=g/(g.norm()+1e-9)*f; al+=f*s.M[o,6]*(.55+.9*at[o]); exc+=f*ex[o]; tr+=f*s.M[o,7]; sk+=f*ti.exp(-ti.max(-d[o]-h*.5,0.)/(s.M[o,3]*.30+h))
                        nm=v3(-hm[1],-hm[2],1.).normalized(); f=rm/tot; n+=nm*f; al+=f*s.q[28]; tr+=f*s.q[29]; sk+=f*ti.exp(-ti.max(hm[0]-z-h*.5,0.)/(.12*s.q[14]+h)); cr=r[4]/tot; al+=cr*s.q[30]; tr+=cr
                        n+=v3(0.,0.,1e-3)
                        if sk*a*T>.006: n+=s.q[31]*s.rough(p,px)*(1-cr)
                        n=n.normalized(); Ts=s.gs(s.Ts,p); Tb=s.gs(s.Tb,p); ao=s.gs(s.Am,p)
                        w1=sat((n.dot(ls)+.25)/1.25); w1=mix(w1*ti.sqrt(w1),.55,cr); bk=sat((n.dot(lb)+.25)/1.25); fr=ti.pow(sat(1-ti.abs(n[2])),3.); nh=ti.max(n.dot(H),0.)
                        cool=al*(ks*Ts*(.04+.96*w1)+ka*ao*(.62+.30*n[1]))+sk*ksp*Ts*(.55*ti.pow(nh,14.)+1.3*ti.pow(nh,90.))
                        warm=al*kb*Tb*(.11*tr+krm*bk*bk*(.12+.88*sk))+sk*fr*kb*(.55*Tb+.03)*(1-.6*f)
                        e=v2(cool,warm)*(1+exc*1.1)*spot+exc*al*.10
                        while sl<NS-1 and z<edge[sl]: s.S[sl,y,x]=v4(E[0],E[1],wt,T); E=v2(0.,0.); wt=0.; sl+=1
                        E+=T*a*e; wt+=T*a
                    T*=1-a
                z-=ds
            s.S[sl,y,x]=v4(E[0],E[1],wt,T)
            for k in range(sl+1,NS): s.S[k,y,x][3]=T
    # ---------- 弥漫在水里的光 ----------
    @ti.kernel
    def fog(s,k:ti.f32,edge:ti.types.ndarray(dtype=ti.f32,ndim=1)): # 光柱：侧光和逆光照亮水里的微粒，被蛋白挡住的地方是暗的。按景深的层分别记，与物体同一套前后关系
        for x,y in ti.ndrange(s.gn[0],s.gn[1]):
            T=1.; sl=0; C=v4(0.); dz=(s.q[9]-s.q[8])/s.gn[2]
            for m in range(NS): s.Fg[m,x,y]=v4(0.)
            for i in range(s.gn[2]):
                K=ti.Vector([x,y,s.gn[2]-1-i]); p=s.gp(K)
                while sl<NS-1 and p[2]<edge[sl]: s.Fg[sl,x,y]=C; C=v4(0.); sl+=1
                u=p/s.q[0]; m=.55+.9*n3(v3(u[0]*2.3,u[1]*2.3,u[2]*2.+s.q[17]*.05),61)+.5*n3(v3(u[0]*6.,u[1]*6.,u[2]*5.+s.q[17]*.08),62); a=k*dz*ti.max(m,.05)**2; C+=T*a*v4(.55*s.Ts[K],1.25*s.Tb[K],0.,0.); T*=ti.exp(-s.D[K]*dz-a*.3)
            s.Fg[sl,x,y]+=C
    @ti.kernel
    def haze(s): # 光柱叠进各层
        for k,y,x in s.S:
            px=s.q[0]/s.W; u=((x+.5-s.W*.5)*px/s.q[6]*.5+.5)*s.gn[0]-.5; v=((s.H*.5-y-.5)*px/s.q[7]*.5+.5)*s.gn[1]-.5; i=ti.floor(u); j=ti.floor(v); a=u-i; b=v-j; i0=ti.cast(i,ti.i32); j0=ti.cast(j,ti.i32); r=v4(0.)
            for d,e in ti.static(ti.ndrange(2,2)): r+=(a if d else 1-a)*(b if e else 1-b)*s.Fg[k,ti.max(ti.min(i0+d,s.gn[0]-1),0),ti.max(ti.min(j0+e,s.gn[1]-1),0)]
            s.S[k,y,x]+=r
    @ti.kernel
    def motes(s,B:ti.types.ndarray(dtype=ti.f32,ndim=2)): # 水里悬着的微粒：被光照到才亮，被前面的东西挡住就看不见。落在哪一层，就跟那一层一起虚化成光斑。B：x y z 半径（像素） 亮度 层
        for n in range(B.shape[0]):
            p=v3(B[n,0],B[n,1],B[n,2]); x=(p[0]/s.q[0]+.5)*s.W; y=s.H*.5-p[1]/s.q[0]*s.W; r=B[n,3]; sl=ti.cast(B[n,5],ti.i32); m=ti.cast(ti.ceil(r*2.6),ti.i32); i0=ti.cast(ti.floor(y),ti.i32); j0=ti.cast(ti.floor(x),ti.i32)
            e=B[n,4]*v2(.55*s.gs(s.Ts,p),1.1*s.gs(s.Tb,p))
            for i in range(ti.max(i0-m,0),ti.min(i0+m+1,s.H)):
                for j in range(ti.max(j0-m,0),ti.min(j0+m+1,s.W)):
                    g=ti.exp(-((j+.5-x)**2+(i+.5-y)**2)/(r*r)); T=s.S[ti.max(sl-1,0),i,j][3] if sl>0 else 1.; s.S[sl,i,j][0]+=g*T*e[0]; s.S[sl,i,j][1]+=g*T*e[1]
    # ---------- 景深 ----------
    @ti.kernel
    def grab(s,k:ti.i32,o:ti.template()):
        for y,x in o: q=s.S[k,y,x]; o[y,x]=v4(q[0],q[1],q[2],1-(s.S[k-1,y,x][3] if k>0 else 1.))      # 最后一项：这一层有多少被前面的东西挡着
    @ti.kernel
    def shrink(s,a:ti.template(),b:ti.template()):
        for y,x in b: b[y,x]=.25*(a[2*y,2*x]+a[2*y+1,2*x]+a[2*y,2*x+1]+a[2*y+1,2*x+1])
    @ti.kernel
    def grow(s,a:ti.template(),b:ti.template(),k:ti.i32): # 放大回来：双线性
        for y,x in b:
            v=(y+.5)/k-.5; u=(x+.5)/k-.5; i=ti.floor(v); j=ti.floor(u); q=v-i; p=u-j; I=ti.cast(i,ti.i32); K=ti.cast(j,ti.i32); r=v4(0.)
            for d,e in ti.static(ti.ndrange(2,2)): r+=(q if d else 1-q)*(p if e else 1-p)*a[ti.max(ti.min(I+d,a.shape[0]-1),0),ti.max(ti.min(K+e,a.shape[1]-1),0)]
            b[y,x]=r
    @ti.kernel
    def gau(s,a:ti.template(),b:ti.template(),dx:ti.i32,dy:ti.i32,sg:ti.f32):
        n=ti.cast(ti.ceil(2.8*sg),ti.i32)
        for y,x in a:
            r=v4(0.); w=0.
            for q in range(-n,n+1): g=ti.exp(-.5*(q/sg)**2); r+=g*a[ti.max(ti.min(y+dy*q,a.shape[0]-1),0),ti.max(ti.min(x+dx*q,a.shape[1]-1),0)]; w+=g
            b[y,x]=r/w
    @ti.kernel
    def iris(s,a:ti.template(),b:ti.template(),c:ti.f32,n:ti.i32): # 圆形光圈
        for y,x in a:
            r=v4(0.)
            for q in range(n): d=c*ti.sqrt((q+.5)/n); th=q*2.399963; r+=a[ti.max(ti.min(ti.cast(ti.round(y+d*ti.sin(th)),ti.i32),a.shape[0]-1),0),ti.max(ti.min(ti.cast(ti.round(x+d*ti.cos(th)),ti.i32),a.shape[1]-1),0)]
            b[y,x]=r/n
    @ti.kernel
    def over(s,a:ti.template()): # 从前往后叠。被挡住的部分没有画，化开时会缺一块，按挡住的比例补回来：清楚的物体边上不会有黑圈，层与层的切口也接得上
        for I in ti.grouped(s.Nn): q=a[I]; C=s.Nn[I]; d=ti.max(1-q[3],.05); f=ti.min(1/d,20.); C[0]+=C[2]*q[0]*f; C[1]+=C[2]*q[1]*f; C[2]*=1-ti.min(q[2]*f,1.); s.Nn[I]=C
    def defocus(s,c): # 各层按各自的弥散圆化开，再从前往后叠
        s.Nn.fill(ti.Vector([0.,0.,1.,0.]))
        for k in range(NS):
            r=c[k]; s.grab(k,s.t1); a,b,m=s.t1,s.t2,1
            if r>9.: s.shrink(a,s.half[0][0]); a,b=s.half[0]; m=2
            if r>22.: s.shrink(a,s.half[1][0]); a,b=s.half[1]; m=4
            r/=m
            if r>.35:
                n=int(np.clip(r*r*1.3,20,72)); g=max(1.2*r/np.sqrt(n),.45) if r>1.6 else .55*r; s.gau(a,b,1,0,g); s.gau(b,a,0,1,g)
                if r>1.6: s.iris(a,b,float(np.sqrt(max(r*r-2.6*g*g,.1))),n); a,b=b,a
            if m>1: s.grow(a,s.t2,m); a=s.t2
            s.over(a)
    def dust(s,w,T,zf,kp,A): # 微粒钉在世界里慢慢漂。每一级大小只在合适的画面宽度里看得见，两端平滑进出；数目与画面宽无关
        O=[]; l=np.log2(w)
        for k in range(int(np.floor(l))-1,int(np.floor(l))+3): # 第 k 级：格子边长 2^k 的一片，粒子大小与它成比例
            a=np.clip(1-abs(l-k)/1.6,0,1); a=a*a*(3-2*a); c=2.**k
            if a<=0: continue
            g=np.random.default_rng(1000+k); n=900; p=g.uniform(-1,1,(n,3))*np.array([1.5,.9,1.15]); f=g.uniform(0,6.283,(n,6)); p=p+.012*np.sin(T*(.5+.4*f[:,:3]/6.28)+f[:,:3])+.007*np.sin(T*1.7+f[:,3:]); p=p*c*np.array([1.,1.,1.]); p[:,2]+=zf
            m=1/(1-np.clip((p[:,2]-zf)/(kp*w),-4.,.70)); p[:,0]*=m; p[:,1]*=m; b=np.minimum(g.pareto(1.9,n)+.2,4.5); r=(1.3+1.1*np.sqrt(b))*c/w*m*s.W/1920*1.5; q=r/np.maximum(r,.62); r=np.maximum(r,.62); ok=(np.abs(p[:,0])<.56*w)&(np.abs(p[:,1])<.34*w)&(m<2.6); O.append(np.c_[p,r,A*b*a*q*q*lens.sm(2.58,1.6,m)][ok])   # 贴近镜头的微粒先淡尽再出画
        return np.ascontiguousarray(np.concatenate(O),np.float32)
    maxit=260
    def draw(s,P,Q,w,zr,look,film=None,T=0.,G=None,coc=None):
        """P (n,8) 圆头圆柱；Q (n,5) 材质、深浅、芯、权重、激发；w 画面宽；zr (低, 高) 光照网格的上下界；look 参数。返回 (H,W,2)：侧光、逆光两份亮度"""
        s.w=w; px=w/s.W; s.ts=int(np.clip(2**round(np.log2(max(look.get('cell',.05)/px,1.))),8,64)); s.pad=(int(np.ceil(.13*s.W/s.ts))*s.ts,int(np.ceil(.13*s.W/s.ts))*s.ts); s.tn=(-(-(s.W+2*s.pad[0])//s.ts),-(-(s.H+2*s.pad[1])//s.ts)); ok=Q[:,3]>.004; P=np.ascontiguousarray(P[ok],np.float32); Q=np.ascontiguousarray(Q[ok],np.float32); mk=np.array([3.*m[0] for m in look['mat']]+[0.]); I,J,Z,P=s.tiles(P,look.get('margin',.05)+2.*w/s.W*s.G+mk[Q[:,0].astype(int)])
        M=np.zeros((NM,8),np.float32)
        for k,v in enumerate(look['mat']): M[k]=v
        s.M.from_numpy(M); g=lambda k,d:float(look.get(k,d)); mem=film or {}; q=[w,s.pad[0],s.pad[1],s.ts,s.tn[0],s.tn[1],.60*w,.60*w*s.gn[1]/s.gn[0],zr[0],zr[1],1. if film else 0.,mem.get('sig',.5),mem.get('z',0.),mem.get('amp',.5),mem.get('unit',1.),g('sigcore',60.),g('fr',8.),T,mem.get('hole',0.),mem.get('deep',3.),g('side',2.2),g('back',3.4),g('amb',.05),g('spec',.35),g('rim',1.6),g('ds',.01),g('coc',.03),g('zf',0.),mem.get('al',.3),mem.get('tr',.4),g('alcore',1.4),g('ruf',.10),g('pool',.45),g('milk',.55),max(5.*max(m[0] for m in look['mat']),.03)]
        for k,v in enumerate(q): s.q[k]=float(v)
        if film: s.film(np.ascontiguousarray(G if G is not None else np.zeros((1,3)),np.float32))
        s.bake(P,Q,I,J); a=g('splat',0.)
        if a>0: s.spread(P,Q,a)
        s.light(ti.Vector(LS),ti.Vector(LB),look.get('ln',18),g('ms',.30),g('ra',.05)*w)
        zf=g('zf',0.); a=g('coc',.03)*s.W/w; cm=g('cmax',.030)*s.W; far=max(zr[1]-zf,zf-zr[0],1e-3); C=min(a*far,cm); e=np.array([1.,.55,.20,-.20,-.55,-1.])*C/a; edge=(zf+e).astype(np.float32); mid=np.array([1.35,.78,.37,.0,.37,.78,1.35])*C      # 层的切口按弥散圆的大小等分
        s.march(P,Q,I,J,Z,ti.Vector(LS),ti.Vector(LB),edge); f=g('fog',0.)
        if f>0: s.fog(f/w,edge); s.haze()
        if look.get('dust',0.)>0: s.motes(seat(s.dust(w,T,zf,look.get('persp',1.7),look['dust']),edge))
        s.defocus(mid); return s.Nn.to_numpy()[...,:2]
