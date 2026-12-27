"""视黄醛与信号级联：从膜盘正上方看视紫红质，画面宽从半纳米到几百纳米，同一个空间、同一个渲染器。画面单位纳米。
近处按原子画：分子、蛋白、转导蛋白都是带细颗粒的圆头圆柱和小球，合成一张高度图再打侧光；远到原子只剩两三个像素时，高度图平滑地落到残基级的表面上。
依据：视紫红质成对排成双排（原子力显微镜，双排间距约 8.4 纳米，同排间距约 3.8 纳米），平均约每平方微米两万多个；激活时第 6 根螺旋外移约 1 纳米；
一个激活的视紫红质先后启动约 16 个转导蛋白，它们裂成两半沿膜散开。抖动、涟漪的幅度与亮度是外观转译。此处比可见光波长小，所以没有颜色。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
from electrons import grain, lump, GF; import retinal as rt, retinal_mol as mol
LOOK={'cascade':[[0,{'ev':-.10,'contrast':1.2,'sat':1.}],[4,{'ev':.05,'contrast':1.22,'sat':1.}],[8,{'ev':.25,'contrast':1.22,'sat':1.}],[10,{'ev':.62,'contrast':1.18,'sat':1.}]]}
def spiral(p0,n,rise=.15,r=.23,ph=0.): a=np.arange(n)*1.745+ph; return np.stack([p0[0]+r*np.cos(a),p0[1]+r*np.sin(a),p0[2]-np.arange(n)*rise],-1)
def curve(P,n): P=np.array(P,float); t=np.linspace(0,1,len(P)); u=np.linspace(0,1,n); from scipy.interpolate import CubicSpline; return CubicSpline(t,P)(u)
HX=np.array([(1.95,.25),(1.25,-.95),(.15,-.55),(.35,-1.75),(-1.15,-1.35),(-1.45,.25),(-.15,.95)])   # 七根跨膜螺旋在胞质面的位置
def dart(n,box,seed,d0): # 投点：彼此至少相隔 d0，疏密自然，不成格子
    g=np.random.default_rng(seed); o=[]
    for p in g.uniform(-1,1,(n*30,2))*box:
        if (p[0]/box[0])**2+(p[1]/box[1])**2<1 and all((p[0]-q[0])**2+(p[1]-q[1])**2>d0*d0 for q in o): o.append(p)
        if len(o)==n: break
    return np.array(o)
def opsin(open_,v=0): # 残基级的表面：(x,y,z,r)。open_: 激活程度；v: 第几种构象（螺旋的倾斜、环的走向、尾巴的位置都不同）
    g=np.random.default_rng(40+v); h=HX*(1+g.normal(0,.05,2))+g.normal(0,.16,HX.shape)*(v>0); h[5]=h[5]*(1+.62*open_)+np.array([-.25,.15])*open_; zt=np.array([.70,.62,.55,.66,1.02,1.08,.60])+g.normal(0,.20,7)*(v>0); B=[]
    for i,c in enumerate(h): p=spiral((c[0],c[1],zt[i]),6,rise=.20,ph=i*1.3+v); B.append(np.c_[p,g.uniform(.44,.66,6)])
    def loop(i,j,up,out,n,r): m=(h[i]+h[j])/2; d=m/(np.hypot(*m)+1e-6)*out+g.normal(0,.22,2); q=curve([(*h[i],zt[i]+.05),(*(m+d),up+g.normal(0,.12)),(*h[j],zt[j]+.05)],n); B.append(np.c_[q,g.uniform(.38,.62,n)*r])
    loop(0,1,1.0,.35,5,1.); loop(2,3,1.12,.30,7,1.); loop(4,5,1.42+.05*open_,.55+.5*open_,8,1.05); q=np.cumsum(g.normal(0,.34,(9,2))+np.array([[.10,.16]]),0)*np.array([.8,.55]); B.append(np.c_[h[6]+np.array([.35,.35])+q*(.6+.5*(v%3)),.80-.05*np.arange(9)+g.normal(0,.12,9),g.uniform(.34,.56,9)])   # 最后一段是柔软的尾巴
    p=dart(52,(2.60,2.15),70+v,.42); p*=(1+.13*np.sin(2*np.arctan2(p[:,1],p[:,0])+v*1.7)+.09*np.sin(3*np.arctan2(p[:,1],p[:,0])+v*2.9))[:,None]; d=np.hypot(p[:,None,0]-h[None,:,0],p[:,None,1]-h[None,:,1]).min(1); z=.66-.36*np.clip(d-.35,0,1.2)-.17*(p**2).sum(1)/4+g.normal(0,.15,len(p)); B.append(np.c_[p[:,0],p[:,1]-.25,z,g.uniform(.42,.86,len(p))])   # 填在螺旋之间的侧链，让它是一个实体而不是七根管子
    a=np.arange(13)*2*np.pi/13+v; B.append(np.c_[2.05*np.cos(a),1.75*np.sin(a)-.25,g.uniform(-.75,-.35,13),g.uniform(.75,1.0,13)])   # 埋进膜里的一圈，侧壁由此接到脂质
    return np.concatenate(B)
def body(L,seed,n,ridges=5): # 球状蛋白：几个相连的结构域 L=[(x,y,z,rx,ry,rz)]，表面残基大小不一，外加几道贴着表面的螺旋
    g=np.random.default_rng(seed); L=np.array(L,float); V=L[:,3]*L[:,4]; O=[]
    f=lambda p:min(np.sqrt((((p-l[:3])/l[3:])**2).sum()) for l in L)
    for k,l in enumerate(L):
        m=int(n*V[k]/V.sum()); d=g.normal(0,1,(m,3)); d/=np.linalg.norm(d,axis=1,keepdims=True); r=g.uniform(.46,.98,m)*max(.80,min(1.,l[3:].min()/1.6)); w=1+.13*np.sin(d@g.normal(0,3.2,3)+g.uniform(0,6))+.09*np.sin(d@g.normal(0,6.,3)); p=l[:3]+d*(l[3:]*w[:,None]-r[:,None]*.75); O.append(np.c_[p,r]); O.append(np.r_[l[:3],l[3:].min()*.90][None])
        for _ in range(ridges): # 螺旋：贴着表面的一小段隆起
            e=g.normal(0,1,3); e/=np.linalg.norm(e); u=np.cross(e,g.normal(0,1,3)); u/=np.linalg.norm(u); t=np.linspace(-.62,.62,8)[:,None]; q=e*np.cos(t)+u*np.sin(t); O.append(np.c_[l[:3]+q*(l[3:]*.90),np.full(8,.50)*g.uniform(.85,1.15,8)])
    O=np.concatenate(O); keep=np.array([f(p[:3])>.42 or p[3]>1.05 for p in O]); O=O[keep]; O[:,:3]-=L[:,:3].mean(0); return O
def rot3(a,b,c): # 绕 x、y、z 依次转
    ca,sa,cb,sb,cc,sc=np.cos(a),np.sin(a),np.cos(b),np.sin(b),np.cos(c),np.sin(c); return np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]])@np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
def turnz(P,R): q=P.copy(); q[:,:3]=P[:,:3]@R.T; return q
def warp(x,y,q): # 片区边界的蜿蜒：几层不同波长的正弦叠在一起
    return 13*np.sin(x*.021+1.3*np.sin(y*.017)+q)+8*np.sin(y*.049+x*.013+2*q)+4.5*np.sin((x+.6*y)*.105+3*q)+2.5*np.sin((x-y*.8)*.21+q)
@ti.func
def crag(q,px): # 蛋白表面的起伏（纳米；q 以埃计）：几层大小不同的疙瘩和沟，越小越浅
    r=0.; f=.42; a=.034
    for o in range(5):
        g=sat(1.7-px*f*3.)
        if g>0.: n=noise3(turn(q*f,o)+3.7*o,41+o); r+=a*g*(n+.55*(.32-ti.abs(n)))
        f*=2.05; a*=.56
    return r
GN=30; GR=.0035; FN=.0170      # 分子的外形比圆柱胖出多少（纳米）、颗粒细到画面的几分之一为止：都照着电子云那一段的末尾量
PAD=1.24; LV=np.array([-.78,.50,.62]); LN=LV/np.linalg.norm(LV); lg=np.log; e_=lambda a,b,x:float(lens.sm(lg(a),lg(b),lg(x)))
@ti.data_oriented
class Atoms(Relief):
    """原子级的表面。画幅比成片四边各多出一截，画外的东西也能投影进来"""
    def __init__(s,W,H,ss=2):
        super().__init__(W,H,ss); sh=(s.H,s.W); f=lambda n:ti.Vector.field(n,ti.f32,sh) if n>1 else ti.field(ti.f32,sh); s.Zm,s.S2,s.Zn,s.own,s.nz=f(1),f(1),f(1),f(1),f(1); s.B,s.An=f(4),f(4); s.Dm=f(3); s.Wa=f(2); s.C2=f(3)
    @ti.kernel
    def wipe(s): # 轮廓的细小起伏：按世界坐标把取样点轻轻推开，圆柱的边就不是死直的
        for i,j in s.Zm:
            q=s.xy(i,j); px=s.px(); r=v2(0.,0.); f=1/.34; a=.0095
            for o in range(4):
                g=sat(1.6-px*f*3.)
                if g>0.: r+=a*g*v2(noise2(q*f+3.*o,301+o),noise2(q*f+7.7+3.*o,311+o))
                f*=2.1; a*=.52
            s.Wa[i,j]=r*1.6
    def tubes(s,P,Q,D,k): # 先按图块分好谁落在哪一块，再逐像素并行：近景一颗原子占上百万像素，也不会拖住一个线程
        p=float(s.fw[None])/s.W; ts=int(np.clip(2**round(np.log2(.065/p)),16,128)); tw,th=-(-s.W//ts),-(-s.H//ts); R=np.maximum(P[:,3],P[:,7])+.03+p; x0,x1=np.minimum(P[:,0],P[:,4])-R,np.maximum(P[:,0],P[:,4])+R; y0,y1=np.minimum(P[:,1],P[:,5])-R,np.maximum(P[:,1],P[:,5])+R; f=lambda v,n:np.clip(np.floor(v/p/ts),-1,n).astype(np.int64)
        a,b,c,d=f(x0+s.W*p/2,tw),f(x1+s.W*p/2,tw),f(s.H*p/2-y1,th),f(s.H*p/2-y0,th); a,c=np.maximum(a,0),np.maximum(c,0); nx,ny=np.minimum(b,tw-1)-a+1,np.minimum(d,th-1)-c+1; m=np.flatnonzero((nx>0)&(ny>0)&(R>.0302+p)); n=nx[m]*ny[m]; i=np.repeat(m,n); o=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n); t=(c[i]+o//nx[i])*tw+a[i]+o%nx[i]; g=np.argsort(t,kind='stable'); s._tubes(P,Q,D,i[g].astype(np.int32),np.searchsorted(t[g],np.arange(tw*th+1)).astype(np.int32),ts,tw,k)
    @ti.kernel
    def _tubes(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),Q:ti.types.ndarray(dtype=ti.f32,ndim=2),D:ti.types.ndarray(dtype=ti.f32,ndim=2),I:ti.types.ndarray(dtype=ti.i32,ndim=1),J:ti.types.ndarray(dtype=ti.i32,ndim=1),ts:ti.i32,tw:ti.i32,k:ti.f32):
        """圆头圆柱的并集，接缝处按 k 磨圆。P：两端 x y z r；Q：分子、深浅、激发、种类；D：两端离开原位的位移，颗粒跟着走。每个像素先比出最高处，再在它附近求对数和"""
        for i,j in s.Zm:
            c=(i//ts)*tw+j//ts; p=s.px(); xy=s.xy(i,j); wa=s.Wa[i,j]; zm=-1e8; S=0.; B=v4(0.); M=v3(0.); C=0.
            for ps in range(2):
                for m in range(J[c],J[c+1]):
                    n=I[m]; a=v2(P[n,0],P[n,1]); e2=v2(P[n,4],P[n,5])-a; ra=P[n,3]; rb=P[n,7]; rm=ti.max(ra,rb); q=xy+wa*(1-Q[n,0])-a; t=sat(q.dot(e2)/(e2.dot(e2)+1e-12)); r=mix(ra,rb,t); g2=(q-t*e2).norm(); lk=k
                    if g2<ti.max(r*1.25+.008,.9*p):
                        if Q[n,0]>.5: # 分子：外形的起伏和颗粒与电子云那一段是同一套
                            lk=.0055; u=(v3(xy,mix(P[n,2],P[n,6],t)+.42)-v3(mix(D[n,0],D[n,3],t),mix(D[n,1],D[n,4],t),mix(D[n,2],D[n,5],t)))*10; g=grain(u,GF,ti.max(p*12,s.fw[None]*FN),1,7); b=2*t-1; r+=(.1*lump(u)+GR+.0025*b*b*b*b if r>.02 else 0.)+.0045*(g[0]*.85+g[1]*.42)*ss(.6,.95,g2/r)
                        d2=(g2/ti.max(r,.9*p))**2
                        if d2<1.:
                            h=mix(P[n,2],P[n,6],t)+r*ti.sqrt(1-d2)
                            if ps==0: zm=ti.max(zm,h)
                            elif h>zm-14*lk: e=ti.exp((h-zm)/lk)*(1. if rm>.9*p else (rm/(.9*p))**2); S+=e; C+=e*ti.sqrt(1-d2); B+=e*v4(Q[n,0],Q[n,1],Q[n,2],Q[n,3]); M+=e*v3(mix(D[n,0],D[n,3],t),mix(D[n,1],D[n,4],t),mix(D[n,2],D[n,5],t))
            s.Zm[i,j]=zm; s.S2[i,j]=S; s.nz[i,j]=C/ti.max(S,1e-9); s.B[i,j]=B; s.Dm[i,j]=M
    @ti.kernel
    def pebble(s,m:ti.f32): # 脂质的头部也是一粒粒原子：在脂质高度图（Z）上密铺小球，高低跟着它走。结果放进 Zn，再由 take0 搬回
        for i,j in s.Z:
            p=s.xy(i,j)+s.Wa[i,j]; l=.235; q=p/l; c=ti.floor(q); I=c.cast(ti.i32); h=-9.; px=s.px(); g=sat(1.7-px/l*4.)*m
            if g>0. and s.Z[i,j]>-2.:
                for a in range(-1,2):
                    for b in range(-1,2):
                        for o in range(2):
                            u=I[0]+a; v=I[1]+b; e=(v2(u+.5*o,v+.5*o)+v2(rnd2(u,v,61+o),rnd2(u,v,63+o))*.75+.12)*l; r=l*(.50+.16*rnd2(u,v,65+o)); d=(p-e).norm_sqr(); 
                            if d<r*r: h=ti.max(h,s.z((e[0]+s.fw[None]*.5)/px-.5,s.H*.5-e[1]/px-.5)+(rnd2(u,v,67+o)-.6)*.16+ti.sqrt(r*r-d))
            s.Zn[i,j]=mix(s.Z[i,j],h-.06,g) if h>-8. else s.Z[i,j]-.06*g
    @ti.kernel
    def take0(s):
        for I in ti.grouped(s.Z): s.Z[I]=s.Zn[I]
    @ti.kernel
    def seat(s,k:ti.f32,far:ti.f32,void:ti.f32,part:ti.i32):
        """part 0：把原子表面放到脂质上（Z、A 里此刻只有脂质），再加上颗粒；part 1：远处与残基级的表面（Z、A）按 far 取中间高度"""
        for I in ti.grouped(s.Z):
            if part==0:
                z=ti.max(s.Z[I],void); A=s.A[I]; o=1. if s.Z[I]>void else 2.; B=v4(0.)
                if s.S2[I]>0.:
                    za=s.Zm[I]+mix(k,.0055,s.B[I][0]/s.S2[I])*ti.log(ti.max(s.S2[I],1e-3))
                    if za>z:
                        B=s.B[I]/s.S2[I]; px=s.px()*10; O=v3(0.,0.,.42)-s.Dm[I]/s.S2[I]; p2=s.xy(I[0],I[1])
                        if B[0]>.5: # 分子：颗粒的分界面与电子云那一段是同一个隐式面，从上往下找第一处交点
                            q=ti.max(s.nz[I],.3); h=.0105/q; z0=za+h; v0=-1.; z=za-h
                            for m in range(GN):
                                z1=za+h*(1-2.*(m+1)/GN); g=grain((v3(p2[0],p2[1],z1)+O)*10,GF,ti.max(px*1.2,s.fw[None]*FN),0,8); v1=(za-z1)*q/.009+g[0]*.85+g[1]*.42
                                if v1>0: # 夹住以后再收紧几次。步子粗或只插值一次，陡处会留下一道道与轮廓平行的细波纹
                                    for _ in range(3):
                                        z2=z1+(z0-z1)*ti.max(ti.min(v1/ti.max(v1-v0,1e-6),.9),.1); g=grain((v3(p2[0],p2[1],z2)+O)*10,GF,ti.max(px*1.2,s.fw[None]*FN),0,8); v2_=(za-z2)*q/.009+g[0]*.85+g[1]*.42
                                        if v2_>0: z1=z2; v1=v2_
                                        else: z0=z2; v0=v2_
                                    z=za+.70*(z1+(z0-z1)*v1/ti.max(v1-v0,1e-6)-za); break
                                z0=z1; v0=v1
                        else: q=(v3(p2[0],p2[1],za)+O)*10; g=grain(q,GF,ti.max(px*1.2,s.fw[None]*.0098),0,8); z=za+.0075*(g[0]*.85+g[1]*.42)+crag(q,px)
                        A=v4(B[3],B[2],0.,B[1]); o=0.
                s.Zn[I]=z; s.An[I]=A; s.own[I]=o; s.B[I]=B
            else: m=far; s.Z[I]=mix(s.Zn[I],s.Z[I],m); s.A[I]=mix(s.An[I],s.A[I],m)
    @ti.kernel
    def take(s):
        for I in ti.grouped(s.Z): s.Z[I]=s.Zn[I]; s.A[I]=s.An[I]
    @ti.kernel
    def cast(s,P:ti.types.ndarray(dtype=ti.f32,ndim=2),n:ti.i32,lx:ti.f32,ly:ti.f32,lz:ti.f32): # 分子悬在口袋里，高度图投不出悬空的影子：沿光线逐根圆柱求最近距离
        L=v3(lx,ly,lz)
        for i,j in s.Z:
            if s.B[i,j][0]>.5 and s.own[i,j]<.5:
                o=v3(s.xy(i,j),s.Z[i,j]); sh=1.
                for m in range(n):
                    a=v3(P[m,0],P[m,1],P[m,2]); d=v3(P[m,4],P[m,5],P[m,6])-a; r=o-a; e=d.dot(d)+1e-9; f=d.dot(r); c=L.dot(r); b=L.dot(d); q=ti.max((b*f-c*e)/ti.max(e-b*b,1e-9),0.); u=sat((b*q+f)/e); q=ti.max(u*b-c,0.); R=mix(P[m,3],P[m,7],u)
                    if q>.3*R and R>.02: k_=ss(.3,.75,q/R); g=(r+L*q-d*u).norm()/R; w=ti.min(.10+.5*q,.42); sh*=1-ss(1+.5*w,1-.9*w,g)*(1-.25*w)*k_
                s.sh[i,j]=sh
    @ti.kernel
    def lamp(s,lx:ti.f32,ly:ti.f32,lz:ti.f32):
        L=v3(lx,ly,lz)
        for I in ti.grouped(s.Z): s.t1[I]=sat((s.N[I].dot(L)+.07)/1.07)**1.35*s.sh[I]
    @ti.kernel
    def skin(s,lx:ti.f32,ly:ti.f32,lz:ti.f32): # 与电子云末尾相同的打光公式；t1 为直射光，th 为在表层里散开以后的光
        L=v3(lx,ly,lz); H=(L+v3(0.,0.,1.)).normalized()
        for I in ti.grouped(s.Z):
            n=s.N[I]; A=s.A[I]; B=s.B[I]; lig=sat(B[0]); pr=sat(A[0]); ir=mix(s.t1[I],s.th[I],.22); ao=s.ao[I]; z=s.Z[I]; f=mix(mix(.16,1.,ss(-1.5,1.1,z))*mix(1.,1.12,ss(1.4,3.4,z)),1.,lig); al=mix(mix(.12,.36*(.50+.90*A[3]),pr)*(1+.5*sat(A[1])),.52,lig)
            e=al*(1.6*(1.05*ir+.10*ao)+(.12*(.62+.25*n[1]-.18*n[0])+.26*sat(n.dot(v3(.76,-.44,.48))))*ao)+mix(.35,1.,pr)*(.22*ti.pow(ti.max(n.dot(H),0.),24.)*s.t1[I]+.16*ti.pow(1-n[2],2.5)*ao); e=mix(e*f,0.,1. if s.own[I]>1.5 else 0.)+.006; s.C2[I]=v3(e)
    @ti.kernel
    def merge(s,m:ti.f32):
        for I in ti.grouped(s.C): s.C[I]=mix(s.C2[I],s.C[I],m) if m>0. else s.C2[I]
@ti.data_oriented
class Cascade(Shot):
    def setup(s):
        lumen.init(); s.Wp,s.Hp=[int(v*PAD/2)*2 for v in (s.W,s.H)]; s.R=Atoms(s.Wp,s.Hp,2); s.f=s.ctx.film; g=np.random.default_rng(5); s.g=g
        # 膜盘上的分布：几个取向不同的片区，片区里是双排
        seeds=np.array([(0,0,.32),(118,42,1.35),(-126,30,-.5),(70,-98,2.4),(-62,-105,.9),(-30,112,1.9),(205,-60,.1),(-215,-70,1.6),(190,110,.7),(-190,125,2.7)]); M=[]
        for q,(x0,y0,an) in enumerate(seeds):
            i,j=np.meshgrid(np.arange(-30,31),np.arange(-56,57),indexing='ij'); i,j=i.ravel(),j.ravel()
            for m in (0,1):
                bend=.0022*(1 if q%2 else -1); u=i*8.4+(1.85 if m else -1.85)+.55*np.sin(j*.23+i*1.7+q)+.30*np.sin(j*.61+i*2.9); v=j*3.85+(1.9 if m else 0)+i*.35+.6*np.sin(i*2.1+q)+.35*np.sin(j*.47+i); u=u+bend*v*v; x=x0+u*np.cos(an)-v*np.sin(an); y=y0+u*np.sin(an)+v*np.cos(an)   # 双排略微弯曲
                X,Y=x+warp(x,y,.4),y+warp(y,x,2.1); d=np.hypot(X[:,None]-seeds[None,:,0],Y[:,None]-seeds[None,:,1]); e=np.sort(d,1); gap=e[:,1]-e[:,0]; ok=d.argmin(1)==q
                nz=np.sin(x*.045+q)+np.sin(y*.052+1.7*q)+.7*np.sin((x+y)*.083+q)+.6*np.sin((x-y)*.11)+.5*np.sin(x*.19+1.3*np.sin(y*.15)); pr=np.clip((gap-2)/16,0,1)*np.clip((nz+.35)/1.1,0,1); keep=ok&((g.random(len(x))<.93*pr)|(g.random(len(x))<.10)|(np.hypot(x,y)<11)); M.append(np.stack([x[keep],y[keep],np.full(keep.sum(),an+(np.pi if m else 0)),np.full(keep.sum(),q)],-1))   # 片区边缘越来越稀，不留直边
        M=np.concatenate(M); M=M[(np.abs(M[:,0])<235)&(np.abs(M[:,1])<140)]; o=np.argmin(np.hypot(M[:,0],M[:,1])); M=np.concatenate([M[o:o+1],np.delete(M,o,0)]); M[:,:2]-=M[0,:2]; M[1:,:2]+=g.normal(0,.34,(len(M)-1,2)); M=M[np.r_[True,np.hypot(M[1:,0],M[1:,1])>3.6]]
        N=len(M); s.M=M; s.ph=g.uniform(0,6.28,(N,6)); s.var=np.r_[0,g.integers(1,9,N-1)]; tl=g.normal(0,.24,(N,2)); yw=g.normal(0,.95,N); tl[0]=0; yw[0]=0; s.Rm=np.stack([rot3(tl[k,0],tl[k,1],yw[k]) for k in range(N)]); s.sz=np.r_[1.,np.clip(g.normal(.96,.075,N-1),.80,1.14)]; s.dz=np.r_[0.,np.clip(g.normal(0,.36,N-1),-.8,.9)]
        s.wd=g.normal(0,1,(N,3,3)); s.wd*=np.array([.75,1.35,2.3])[None,:,None]/np.linalg.norm(s.wd,axis=-1,keepdims=True); s.wp=g.uniform(0,6.28,(N,3)); s.wa=g.normal(0,1,(N,3,3)); s.wa*=np.array([.34,.24,.17])[None,:,None]/np.linalg.norm(s.wa,axis=-1,keepdims=True); s.wa[0]=0; s.an=1+g.normal(0,.075,(N,3)); s.an[0]=1; s.rk=g.uniform(.72,1.26,1<<17); s.tone=np.r_[.62,np.clip(g.normal(.5,.27,N-1),0.,1.)]   # 每个分子自己的形变、粗细和深浅：找不出两个一样的
        s.V=np.stack([opsin(0.,v)[:1000] for v in range(9)])
        # 近处的蛋白按原子画：螺旋和侧链，加上缀满残基表面的原子，外形与远处用的残基级表面一致。0 号是正中那个，口袋里躺着视黄醛；其余八种只留从上面看得见的原子
        s.lig=rt.Ligand(); s.U=[]; s.cut={}; s.C0,_=mol.shape(s.lig.X0,s.lig.nn0); r9=np.random.default_rng(9); dr=r9.normal(0,1,(40,3)); dr/=np.linalg.norm(dr,axis=1,keepdims=True)
        for v in range(9):
            path=s.lig.path if v==0 else None; A,H=rt.protein(np.random.default_rng(5+v),path); q=A[:,:3]/10-[0,0,.42]; r=.104+.030*r9.uniform(-1,1,len(A)); B=opsin(0.,v); n=len(B); C=(B[:,None,:3]+(dr[None]+r9.normal(0,.25,(n,40,3)))*(B[:,3]-.05)[:,None,None]).reshape(-1,3); own=np.repeat(np.arange(n),40); d=np.linalg.norm(C[:,None]-B[None,:,:3],axis=-1)-B[None,:,3]; d[np.arange(len(C)),own]=0; ok=(d.min(1)>-.16)&(C[:,2]>(-1.2 if v==0 else -.10))
            C=np.r_[C[ok],B[:,:3]]; Cr=np.r_[r9.uniform(.09,.165,ok.sum()),np.minimum(B[:,3]-.2,.27) if v==0 else B[:,3]-.09]; hx=np.r_[own[ok],np.arange(n)]; hx=np.where(hx<42,hx//6,7)
            if v==0: k=rt.clear(C*10+[0,0,4.2],path,Cr*10-1.2); C,Cr,hx=C[k],Cr[k],hx[k]
            else: k=(np.linalg.norm(q[:,None]-B[None,:,:3],axis=-1)-B[None,:,3]).min(1)<.04; new=np.cumsum(k)-1; A[:,4]=[new[int(m)] if m>=0 and k[int(m)] else -1 for m in A[:,4]]; A,q,r=A[k],q[k],r[k]      # 邻居：高出残基表面的侧链不要，每个蛋白都是一个个独立的小丘
            q=np.r_[q,C]; r=np.r_[r,Cr]; j=np.r_[A[:,4],-np.ones(len(C))].astype(int); hx=np.r_[A[:,5],hx]
            if v==0: s.hx=hx; s.H0=H/10; s.d0=np.linalg.norm(q[:,None]*10+[0,0,4.2]-s.lig.X0[None],axis=-1); s.ap=r9.uniform(0,6.28,(len(q),3))
            else: # 从上往下拍一张深度图，谁露在外面就留谁
                n=280; px=6.4/n; Zb=np.full((n,n),-9.); I=np.full((n,n),-1); g1=(np.arange(n)+.5)*px-3.2; gx,gy=np.meshgrid(g1,g1)
                for k,(c,ri) in enumerate(zip(q,r)):
                    x0,x1,y0,y1=[int(np.clip((c[m]+o*ri+3.2)/px+(o>0),0,n)) for m in (0,1) for o in (-1,1)]
                    if x1<=x0 or y1<=y0: continue
                    d=(gx[y0:y1,x0:x1]-c[0])**2+(gy[y0:y1,x0:x1]-c[1])**2; h=np.where(d<ri**2,c[2]+np.sqrt(np.maximum(ri**2-d,0)),-9); m=h>Zb[y0:y1,x0:x1]; Zb[y0:y1,x0:x1][m]=h[m]; I[y0:y1,x0:x1][m]=k
                on=np.bincount(I[I>=0],minlength=len(q))>3; on|=np.isin(np.arange(len(q)),j[on&(j>=0)]); new=np.cumsum(on)-1; j=np.array([new[k] if k>=0 and on[k] else -1 for k in j])[on]; q,r=q[on],r[on]
            s.U.append((q,r,j))
        # 16 个转导蛋白：由近到远先后启动
        k=np.arange(16); s.Gt=3.3+4.3*k/15.; wd=np.array([s.f.width(57+x)*1e9 for x in s.Gt]); a=k*2.399963+.8; r=np.maximum(4.6+.5*k,.36*wd)*(1+.10*g.uniform(-1,1,16)); s.Gp=np.stack([r*np.cos(a),r*np.sin(a)*.50],-1); s.Ga=g.uniform(0,6.28,16)
        s.al=[body([(0,0,0,1.75,1.55,1.45),(1.7,1.2,.15,1.25,1.05,1.05)],3+v,150,5) for v in range(3)]                    # α：类 Ras 域加螺旋域
        tor=[(1.05*np.cos(a),1.05*np.sin(a),0,.95,.95,.85) for a in np.arange(7)*2*np.pi/7]; s.be=[body(tor+[(1.9,-1.1,-.1,.85,.6,.55)],13+v,150,1) for v in range(3)]   # βγ：七叶的环，旁边搭着 γ
        s.pd=[body([(-2.6,.3,0,2.3,2.0,2.0),(2.6,-.3,0,2.3,2.0,2.0),(-1.4,2.6,.7,1.9,1.7,1.7),(1.5,2.4,.7,1.9,1.7,1.7),(0,4.4,1.1,1.8,1.5,1.5)],23+v,330,5) for v in range(2)]   # 磷酸二酯酶：两条臂，15 纳米长
        s.Ra=[[rot3(*g.normal(0,.55,2),g.uniform(0,6.28)) for _ in range(2)] for _ in range(16)]
        n=34; s.Pp=np.stack([g.uniform(-215,215,n),g.uniform(-125,125,n)],-1); s.Pp=s.Pp[np.hypot(s.Pp[:,0],s.Pp[:,1]*1.6)>19]; s.Rp=[rot3(*g.normal(0,.35,2),g.uniform(0,6.28)) for _ in s.Pp]
        s.dec=g.normal(0,1,(90*4,7,3)); s.jp=g.uniform(0,6.28,(4096,3)); s.jf=g.uniform(.7,1.5,(4096,3))
    def jit(s,n,T,a,f=9.): # n：个数，或各自固定的编号（画面里多出别的分子时，原有的不会换步子）
        n=np.arange(n) if np.isscalar(n) else n; i=n%4096; k=(n//4096)*1.7; return a*(np.sin(T*f*s.jf[i]+s.jp[i]+k[:,None])+np.sin(T*f*1.83*s.jf[i][:,::-1]+2*s.jp[i][:,::-1]+k[:,None]))*.7
    def place(s,T,w): # 画面里有哪些视紫红质，各自的位置和微微的晃动
        lim=w*PAD*.5+4; M=s.M; vis=(np.abs(M[:,0])<lim)&(np.abs(M[:,1])<lim*.5625+3); vis[0]=True; idx=np.flatnonzero(vis); m=M[idx]; ph=s.ph[idx]; an=m[:,2]+.09*np.sin(T*1.7+ph[:,0])+.05*np.sin(T*3.9+ph[:,1]); wx=.22*np.sin(T*1.3+ph[:,2])+.14*np.sin(T*2.9+ph[:,3]); wy=.22*np.sin(T*1.1+ph[:,4])+.14*np.sin(T*3.3+ph[:,5]); wz=.16*np.sin(T*2.1+ph[:,0]); own=float(lens.sm(np.log(8.),np.log(20.),np.log(w))); sway=.12+.88*e_(12.,150.,w)      # 晃动的幅度跟着看得见的尺度走，近处只是微微颤
        return (idx,m,*[np.where(idx==0,q*(own*sway if k else 0.),m[:,2]+(q-m[:,2])*sway if k==0 else q*sway) for k,q in enumerate((an,wx,wy,wz))])
    def bodies(s,t,w): # 转导蛋白：早就停在膜上，随画面放宽从四边露出来，慢慢靠近，启动时一亮，裂成两半散开；磷酸二酯酶稀疏地伏在膜上。返回 [(珠子 xyzr, 属性)]
        T=t+3; O=[]; lim=w*PAD*.5+6; gone=-.08*float(np.log(np.exp(-w/160/.08)+np.exp(-1/.08))); sway=.10+.90*e_(60.,200.,w)      # 散开的距离跟着画面宽长大，在画面上走得很慢；两百纳米以后就是真实的距离
        for i in range(16):
            a=t-s.Gt[i]; sp=max(a,0.); go=(6.5*(np.sqrt(sp+.09)-.3)+3.2*sp)*gone; h=s.Ga[i]+.8*(np.sin(i)+(np.sin(T*.7+i)-np.sin(i))*sway); d=np.array([np.cos(s.Ga[i]+.7*np.sin(i)),np.sin(s.Ga[i]+.7*np.sin(i))]); hot=float(np.exp(-max(a,0)/.55)*(a>0)*(1-np.exp(-max(a,0)/.13))); lift=1.25*hot; far=s.Gp[i]/(np.hypot(*s.Gp[i])+1e-6)*3.5*(1-float(lens.sm(-2.2,0.,a)))
            for kk,(bd,sg) in enumerate(((s.al[i%3],1.),(s.be[(i+i//3)%3],-1.))):
                bd=turnz(bd,s.Ra[i][kk]); c_,s_=np.cos(h),np.sin(h); x=bd[:,0]*c_-bd[:,1]*s_; y=bd[:,0]*s_+bd[:,1]*c_; off=d*sg*(2.15+go*(1.15 if sg>0 else .8)); wob=np.array([np.sin(T*1.9+i*2+sg),np.cos(T*1.6+i*3+sg)])*.35*sway
                p=np.stack([s.Gp[i,0]+far[0]+off[0]+wob[0]+x,s.Gp[i,1]+far[1]+off[1]+wob[1]+y,bd[:,2]+1.75+lift],-1)+s.jit(len(bd),T+i,.05*sway); q=np.zeros((len(p),4)); q[:,0]=2.; q[:,1]=(.45+.80*float(lens.sm(np.log(12.),np.log(34.),np.log(w))))*np.exp(-max(a,0)/.8)*(a>0)*(1-np.exp(-max(a,0)/.12)); q[:,3]=.35+.5*((i*.618)%1); O.append((np.c_[p,bd[:,3]],q))
        for i,c in enumerate(s.Pp):
            if abs(c[0])>lim+6 or abs(c[1])>lim*.5625+9: continue
            bd=turnz(s.pd[i%2],s.Rp[i]); b=.10*np.sin(T*.8+i); c_,s_=np.cos(b),np.sin(b); p=np.stack([c[0]+.5*sway*np.sin(T*.9+i)+bd[:,0]*c_-bd[:,1]*s_,c[1]+.5*sway*np.cos(T*.7+2*i)+bd[:,0]*s_+bd[:,1]*c_,bd[:,2]+1.9],-1)+s.jit(len(bd),T+i*1.3,.05*sway); q=np.zeros((len(p),4)); q[:,0]=1.55; q[:,3]=(i*.37)%1; O.append((np.c_[p,bd[:,3]],q))
        return O
    def beads(s,t,w): # 残基级的表面，远处用
        T=t+3; act=float(lens.sm(-.02,.9,t)); idx,m,an,wx,wy,wz=s.place(T,w); n=s.V.shape[1]
        Bf=s.V[s.var[idx]].copy(); Bf[0]=opsin(act); Bf[0,:,:2]*=1+.05*act; Bf[0,:,2]+=.25*act; Bf*=s.sz[idx][:,None,None]
        x0=Bf[...,:3]*s.an[idx][:,None]; pw=np.einsum('kmc,knc->knm',s.wd[idx],x0)+s.wp[idx][:,None]; Bf[...,:3]=x0+np.einsum('knm,kmc->knc',np.sin(pw),s.wa[idx]); rk=s.rk[(idx[:,None]*7919+np.arange(n)[None])%len(s.rk)]; rk[idx==0]=1.; Bf[...,3]*=rk; Bf[...,2]+=(rk-1.)*.45*(Bf[...,2]>0)
        B=np.einsum('kij,knj->kni',s.Rm[idx],Bf[...,:3]); ca,sa=np.cos(an)[:,None],np.sin(an)[:,None]; X=m[:,0:1]+wx[:,None]+B[...,0]*ca-B[...,1]*sa; Y=m[:,1:2]+wy[:,None]+B[...,0]*sa+B[...,1]*ca; Z=B[...,2]+(wz+s.dz[idx])[:,None]
        C=np.stack([X,Y,Z],-1).reshape(-1,3)+s.jit((idx[:,None]*n+np.arange(n)).ravel(),T,.045); at=np.zeros((len(C),4)); at[:,0]=1.; at[:,1]=np.where(np.arange(len(C))<n,act*(.35+.65*np.exp(-max(t-.6,0)/1.4)),0.); at[:,3]=np.repeat(s.tone[idx],n); O=[(np.concatenate([C,Bf[...,3].reshape(-1,1)],-1),at)]+s.bodies(t,w)
        return [np.concatenate(x).astype(np.float32) for x in zip(*O)]
    def atoms(s,t,w): # 原子级的表面：圆头圆柱和小球。返回 两端、属性（分子、深浅、激发、种类）、离开原位的位移
        T=t+3; tr=t+10; tau=s.f.real(57+t); P,Q,D=[],[],[]
        def add(c,r,j,q,d=None,bond=.92): # 一串原子：每个一粒小球，与上一个原子之间连一段圆柱
            d=np.zeros_like(c) if d is None else d; k=np.flatnonzero((j>=0)&(r>0)&(r[j]>0)); u=j[k]; P.append(np.c_[c,r,c,r]); D.append(np.c_[d,d]); Q.append(q)
            if bond>.02 and len(k): P.append(np.c_[c[u],r[u]*bond,c[k],r[k]*bond]); D.append(np.c_[d[u],d[k]]); Q.append(q[k])
        act=float(lens.sm(0.,3.2,t)); idx,m,an,wx,wy,wz=s.place(T,w);  thin=.92*(1-e_(45.,110.,w))
        # 视黄醛：一直留在口袋里，随画面缩小，直到远处的残基级表面整个接手（far=1）；不能到某个宽度就拿掉，那时它还有几十个像素长
        X,nn=s.lig.pose(s.lig.iso(tr)); d=(mol.shape(X,nn)[0]-s.C0)/10; X=X+mol.wobble(tau,len(X)); C=mol.shape(X,nn)[0]/10; s.nl=len(C);      # 颗粒跟着扭转走，不跟着热振动走：与电子云那一段一样
        o=np.array([wx[0],wy[0],wz[0]-.42]); C[:,:3]+=o; C[:,4:7]+=o; q=np.tile([1.,.62,0.,1.],(len(C),1)); P.append(C); Q.append(q); D.append(np.c_[d[:,:3],d[:,4:7]]); c=X/10+o; r=np.full(len(c),.0038); P.append(np.c_[c,r,c,r]); D.append(np.c_[X-s.lig.X0,X-s.lig.X0]/10); Q.append(np.tile([1.,.62,0.,1.],(len(c),1)))   # 裹着原子核的 1s 云，缩成中缝里一粒粒亮点
        c,r,j=s.U[0]; X=s.lig.pose(s.lig.iso(tr))[0]; d=rt.shake(c*10+[0,0,4.2],s.d0,X,s.lig.X0,tr,tau,s.ap)/10; h=s.H0[5]-s.H0.mean(0); d[:,:2]+=(s.hx==5)[:,None]*h/np.hypot(*h)*.50*act*lens.sm(-.9,1.2,c[:,2])[:,None]; q=np.tile([0.,s.tone[0],.35*act,1.],(len(c),1)); add(c+d+[wx[0],wy[0],wz[0]],r,j,q,d,thin)      # 第 6 根螺旋慢慢向外摆开
        for k in range(len(idx)):
            i=idx[k]
            if i==0: continue
            c,r,j=s.U[int(s.var[i])]; o=np.array([m[k,0]+wx[k],m[k,1]+wy[k],wz[k]+s.dz[i]*.6]); c=(c*s.sz[i])@s.Rm[i].T
            if np.hypot(*m[k,:2])<7.: # 邻居伸进正中口袋里的部分不要
                if i not in s.cut: x=m[k,2]; e=np.c_[m[k,0]+c[:,0]*np.cos(x)-c[:,1]*np.sin(x),m[k,1]+c[:,0]*np.sin(x)+c[:,1]*np.cos(x),c[:,2]+s.dz[i]*.6]; s.cut[i]=rt.clear(e*10+[0,0,4.2],s.lig.path,r*10+1.)
                r=r*s.cut[i]
            ck,sk=np.cos(an[k]),np.sin(an[k]); c=np.stack([c[:,0]*ck-c[:,1]*sk,c[:,0]*sk+c[:,1]*ck,c[:,2]],-1)+.009*np.sin(tau*(3.+s.ph[i,0]*.3)+np.arange(len(c))[:,None]*1.7+[0.,2.,4.]); add(c+o,r,j,np.tile([0.,s.tone[i],0.,1.],(len(c),1)),np.tile(o,(len(c),1)),thin)
        for n,(b,q) in enumerate(s.bodies(t,w)): # 转导蛋白和磷酸二酯酶：表面残基上再缀一层原子
            c=b[:,:3]; hw=w*PAD*.5+1.
            if (np.abs(c[:,0])>hw).all() or (np.abs(c[:,1])>hw*.5625).all(): continue
            o=c.mean(0); g=np.arange(len(c))*7+n*31; u=np.concatenate([s.dec[(g+v)%len(s.dec)] for v in (0,101,211,47,163)],1); u=u/np.linalg.norm(u,axis=-1,keepdims=True); u[...,2]=np.abs(u[...,2]); z=(c[:,None]+u*(b[:,3]-.06)[:,None,None]).reshape(-1,3); q=q[:,[0,3,1,0]]; q[:,0]=0.; d=np.tile(np.r_[o,o],(len(c),1)); P.append(np.c_[c,b[:,3]-.10,c,b[:,3]-.10]); Q.append(q); D.append(d); k=u.shape[1]; rr=.125+.035*((np.arange(len(z))*.618)%1); P.append(np.c_[z,rr,z,rr]); Q.append(np.repeat(q,k,0)); D.append(np.repeat(d,k,0))
        return [np.concatenate(x).astype(np.float32) for x in (P,Q,D)]
    @ti.kernel
    def lipids(s,T:ti.f32,k:ti.f32,zr:ti.f32,open_:ti.f32,G:ti.types.ndarray(dtype=ti.f32,ndim=2)): # open_=1：正中那个蛋白所占的地方没有脂质
        R=s.R
        for i,j in R.S:
            p=R.xy(i,j); px=R.px(); u=p+.62*v2(noise3(v3(p*.23,T*.8),17),noise3(v3(p*.23+4.1,T*.8),18))+.15*v2(noise3(v3(p*.52,T*1.3),11),noise3(v3(p*.52+7.7,T*1.3),12))+.05*v2(noise3(v3(p*1.6,T*3.),13),noise3(v3(p*1.6+3.3,T*3.),14)); c=hexcell(u/.86,21,.98); lod=sat(1.5-px/.86*2.2); d=v2(c[0],c[1]).norm()
            tk=.55+.45*ss(-.35,.35,noise3(v3(p*.16,T*.3),19)); hd=ti.sqrt(ti.max(1-(d/(.44+.20*c[3]))**2,0.))*.42*tk+.22*(c[3]-.5)*tk; f=worley3(v3(u/.30,T*.8),31); lo=sat(1.5-px/.30*2.2); hd+=lo*.10*(1-f[0]*1.6)
            h=(hd*lod+.20*(1-lod))-.42+.30*noise3(v3(p*.11,T*.5),15)+.16*noise3(v3(p*.33,T*.8),16)
            for g in range(16): # 裂开时激起的涟漪
                a=G[g,2]
                if a>0: r=(p-v2(G[g,0],G[g,1])).norm(); e=ti.exp(-a/1.1)*(1-ti.exp(-a/.08)); q=(r-26.*a)/(3.2+7.*a); h+=e*1.1*ti.exp(-q*q)*ti.cos(q*4.2)/(1+r*.02)
            h-=open_*4.*(1-ss(.90,1.04,ti.sqrt(((p[0]-.05)/1.95)**2+((p[1]-.10)/1.50)**2)))
            e=ti.exp(ti.max(ti.min((h-zr)/k+70.,86.),-80.)); R.S[i,j]+=e; R.A[i,j]+=e*v4(0.,0.,c[3]*lod+.5*(1-lod),0.)
    @ti.kernel
    def rough(s,far:ti.f32,lip:ti.f32): # 残基级的表面和脂质：由一颗颗重原子的电子云鼓起来，不是光滑的球。已经按原子画的地方不再加
        R=s.R
        for i,j in R.Z:
            px=R.px(); at=mix(ti.min(R.own[i,j],1.)*lip,1.,far); w1=sat(1.6-px/.21*2.6)*at; w2=sat(1.6-px/.075*2.6)*at
            if w1>0. and R.Z[i,j]>-1e8:
                q=v3(R.xy(i,j),R.Z[i,j]); m=.5+.5*noise3(q/.9,96); nr=1-ss(5.,13.,R.fw[None]); q+=mix(.13,.045,nr)*v3(noise3(q/.50,91),noise3(q/.50+5.,92),noise3(q/.50+9.,90)); f=worley3(q/.25,93,1.); g=worley3(q/.115+3.,94,1.); R.Z[i,j]+=w1*(.080+.045*m+.028*nr)*(ti.sqrt(ti.max(1-(f[0]/mix(.85,.66,nr))**2,0.))-.55)+w1*.024*(1-.6*nr)*(ti.sqrt(ti.max(1-(g[0]/.80)**2,0.))-.55)+w1*.055*fbm3(q/.62,97,3,.5)+w2*.007*noise3(q/.040,95)
    @ti.kernel
    def light(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,G:ti.types.ndarray(dtype=ti.f32,ndim=2),w:ti.f32): # 第一遍：入射光，存进 t1
        R=s.R; L=v3(lx,ly,lz).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); q3=v3(p/.17,R.Z[i,j]/.17); lo=sat(1.6-R.px()/.17*2.5); n=R.N[i,j]+lo*.17*v3(noise3(q3,71)+.6*noise3(q3*2.1,73),noise3(q3+9.1,72)+.6*noise3(q3*2.1+3.,74),0.); m3=v3(p/2.6,0.); l2=sat(1.6-R.px()/.052*2.6); l3=sat(1.6-R.px()/.019*2.6); q4=v3(p/.052,R.Z[i,j]/.052); q5=v3(p/.019,R.Z[i,j]/.019); n+=l2*.20*v3(noise3(q4,77),noise3(q4+4.,78),0.)+l3*.13*v3(noise3(q5,79),noise3(q5+6.,80),0.); far_=ss(60.,200.,w)*(1-sat(R.A[i,j][0])); n+=far_*.20*v3(noise3(v3(p/2.3,0.),81)+.6*noise3(v3(p/6.5,3.),82),noise3(v3(p/2.3,5.),83)+.6*noise3(v3(p/6.5,8.),84),0.); n=(n+.06*v3(noise3(m3,75),noise3(m3+5.,76),0.)).normalized(); R.N[i,j]=n; dif=sat((n.dot(L)+.30)/1.30); g=0.
            for q in range(16):
                a=G[q,2]
                if a>0: r=(p-v2(G[q,0],G[q,1])).norm(); u=(r-26.*a)/(3.2+7.*a); g+=ti.exp(-a/1.1)*(1-ti.exp(-a/.08))*(ti.exp(-u*u)*.55+.8*ti.exp(-(r/6.)**2-a/.25))
            R.t1[i,j]=dif*(.03+.97*R.sh[i,j])*2.5+(.16+.12*n[1])*R.ao[i,j]+g*.55*R.ao[i,j]
    @ti.kernel
    def shade(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,w:ti.f32,zb:ti.f32):
        R=s.R; L=v3(lx,ly,lz).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for i,j in R.Z:
            n=R.N[i,j]; A=R.A[i,j]; prot=sat(A[0]); g=sat(A[0]-1.); al=mix(.17,.33,prot)*mix(1.,1.22,g)*(.50+.86*A[3])*(1+.95*sat(A[1]*.8)); irr=mix(R.t1[i,j],R.th[i,j],mix(.50,.42,prot)); dp=sat((R.Z[i,j]-zb)/3.4); fog=mix(.30,.12,ss(12.,5.,w))+mix(.70,.88,ss(12.,5.,w))*dp
            sp=ti.pow(ti.max(n.dot(Hv),0.),38.)*.42*R.sh[i,j]+ti.pow(1-n[2],3.)*.26*R.ao[i,j]; e=al*irr*fog*(.55+.45*R.ao[i,j])+sp*mix(.25,1.,prot); e+=.05*sat(A[1])*prot; u=R.xy(i,j); l3=sat(1.6-R.px()/.03*2.6); e*=1+l3*.20*(noise3(v3(u/.030,R.Z[i,j]/.030),85)+.7*noise3(v3(u/.085,R.Z[i,j]/.085),86)); e*=1+(1-prot)*ss(50.,160.,w)*(.34*fbm3(v3(u/38.,1.),87,4,.6)+.26*noise3(v3(u/1.6,2.),88))
            p=R.xy(i,j)/w; v=e*(1.06-.55*p.dot(p)); R.C[i,j]=v3(v*.985,v,v*1.02)
    def frame(s,t,w):
        T=s.shot['t0']+t-57; nm=w*1e9; R=s.R; far=e_(45.,205.,nm); old=e_(14.,190.,nm); f2=e_(4.,120.,nm); W2=s.W*2; k=.170+.08*float(lens.sm(np.log(4.),np.log(60.),np.log(nm)))-.07*float(1-lens.sm(np.log(6.),np.log(30.),np.log(nm))); zr=4.2; R.begin(nm*s.Wp/s.W); R.own.fill(1.); mx=lambda a,b,q:float(np.exp(np.log(a)*(1-q)+np.log(b)*q))
        G=np.zeros((16,3),np.float32); G[:,:2]=s.Gp; G[:,2]=T-s.Gt; ka=.030+.01*f2
        if far<1: s.lipids(T+3,k,zr,1.,G); R.resolve(k,zr); R.wipe(); R.pebble(1-e_(14.,60.,nm)); R.take0(); P,Q,D=s.atoms(T,nm); lig=P[:s.nl].copy(); R.tubes(P,Q,D,ka); R.seat(ka,0.,-2.7,0)
        if far>0:
            if far<1: R._clear()
            P,Q=s.beads(T,nm); R.soft_spheres(P,Q,k,zr); s.lipids(T+3,k,zr,0.,G); R.resolve(k,zr)
            if far<1: R.seat(ka,far,-2.7,1)
        else: R.take()
        s.rough(far,e_(14.,60.,nm)); R.normals(1.); q=np.hypot(LV[0],LV[1]); u=nm/1920; R.shadow(LV[0]/q,LV[1]/q,LV[2]/q*(.85+(.72-.85)*f2),mx(.5,min(7.,nm*.35),f2),mx(.12,1.15,f2),26); R.blur(R.sh,min(mx(.010,.30,f2)/nm*W2,14.)); R.occlude(mx(max(.02,2.5*u),max(.12,2.5*u),f2),mx(.55,min(5.5,nm*.3),f2),6,1.75)
        if far<1: R.cast(lig,s.nl,*map(float,LN))      # 分子在画面里一天，影子就一直这样算；中途换成高度图的影子，链上几处会一帧之内暗下去。用单独留下的 lig：far>0 以后 P 已经换成残基级的球
        if old<1: R.lamp(*map(float,LN)); R.th.copy_from(R.t1); R.blur(R.th,min(.05/nm*W2,60.)); R.skin(*map(float,LN))
        if old>0: s.light(*map(float,LV),G,nm); R.th.copy_from(R.t1); R.blur(R.th,.55/nm*W2); s.shade(*map(float,LV),nm,-.8)
        if old<1: R.merge(old)
        zf=-.30+1.30*e_(2.2,6.,nm); c1=7.*s.K*float(lens.sm(np.log(60.),np.log(5.),np.log(nm))); c0=min(.015*1.6/nm*s.W,26.*s.K); g=e_(6.,30.,nm)      # 光圈固定：景深在世界里的大小不变；焦点从分子慢慢移到蛋白顶上。取样数跟着弥散圆的面积走：圆大而取样少时，虚化会变成几十道错开的轮廓，黑底上看得见一圈圈细纹
        cm=c0*(1-g)+c1*g; x=R.out(zf=zf,rng=1.6+1.*g,cmax=cm,free=.12+.58*g,n=max(56,int(2.4*cm*cm))); a,b=(s.Wp-s.W)//2,(s.Hp-s.H)//2; x=x[b:b+s.H,a:a+s.W]; fl=s.lig.flash(T+10)
        return ((x+.008*fl)*(1+.65*fl)).astype(np.float32)
make=Cascade
