"""开场：空间在碎裂，也在诞生。普朗克尺度没有观测，也没有公认的完整理论；这里把三个研究方向转译成同一种看得见的材料。
骨架是维度约化：因果动力三角剖分和渐近安全都算出，最短距离上的谱维度约为 2。所以第一帧几乎是平的，一面布满分形裂纹的暗镜；拉远时裂纹才倾斜、错开、长出纵深。
材料是量子多面体：圈量子引力里，自旋网络的节点可以读作有体积的多面体，相邻两块共用的面面积相等、形状却不必相同，所以接缝处处对不齐。画成半透明、棱角极利的暗色玻璃，只靠反光被看见。
点缀是惠勒的时空泡沫：全段只有两次，空间朝一点捏合成锐利的微小黑圆，周围的光被弯成一圈，随即弹开。
做法：抖动种子的加权泰森多面体（幂图），每个大块再被随机平面一次次劈开。劈开的裂缝止于上一级裂缝，成丁字口，这正是真实断裂的样子，而普通泰森多边形没有。视线逐块解析求交，没有随机采样，所以没有噪点。
结构坐标的第三维乘上 δ：δ=0 时所有断面都与视线平行，看到的是三维碎块的一张二维切片；δ=1 时就是完整的三维。
光是一条窄柔光箱。它在完好的镜面里是一道线，镜面一碎就散成千万段；等碎块的错位消失，它又合成一片柔和的微光，那就是连续的真空。"""
import numpy as np, taichi as ti
from types import SimpleNamespace
from shortkit import lens, lumen; from shortkit.stage import Shot; from shortkit.tix import *; from shortkit.tix import _h
LOOK={'foam_storm':{'ev':.25,'contrast':1.26},'foam_desert':{'ev':.25,'contrast':1.26},'landing':{'ev':.25,'contrast':1.26}}
U=1e-35      # 本镜头的长度单位（米），约 0.6 个普朗克长度
S0=1.15      # 大块的平均尺寸；再劈几次以后，碎片大多在 0.1 到 0.5 之间
NL=20        # 最多劈几层
WT=.55       # 大块的大小差别
NAMES='T px w dl tilt amp F0 near conch bev gap zc sig R key curv relief fog fill swell ox oy dmg soft pool halo hw rip blur sheen crush align'.split()
K=SimpleNamespace(**{n:i for i,n in enumerate(NAMES)})   # 参数在场里的位置，含义见 Quantum.par
@ti.func
def hv(h): # 一个散列值拆成三个 -1..1 的数
    return v3(ti.cast(h&ti.u32(1023),ti.f32),ti.cast((h>>10)&ti.u32(1023),ti.f32),ti.cast((h>>20)&ti.u32(1023),ti.f32))/511.5-1.
@ti.func
def nrm(v): return v/ti.max(v.norm(),1e-9)
@ti.func
def refl(d,n): return d-2*d.dot(n)*n
@ti.func
def nb(m): return ti.Vector([m%3-1,(m//3)%3-1,m//9-1])
@ti.func
def pair(a,b): # 两个大块之间那道墙的编号，从哪边看都一样
    return ti.cast(ti.abs((a[0]+b[0])*7+(a[1]+b[1])*13+(a[2]+b[2])*31),ti.u32)
@ti.data_oriented
class Shards:
    def __init__(s,W,H,seed=0):
        s.W,s.H,s.seed=W,H,seed; s.img=ti.Vector.field(4,ti.f32,(H,W)); s.out=ti.Vector.field(4,ti.f32,(H,W)); s.P=ti.field(ti.f32,len(NAMES)); s.PI=ti.Vector.field(4,ti.f32,3); s.nt=72
        s.R=ti.Matrix(np.linalg.qr(np.array([[.62,-.71,.33],[.55,.70,.46],[-.56,-.10,.82]]))[0].tolist())
    # ---------- 碎块 ----------
    @ti.func
    def st(s,p): return v3(p[0]+s.P[K.ox],p[1]+s.P[K.oy],p[2]*s.P[K.dl]+s.P[K.zc])   # 世界坐标 → 结构坐标
    @ti.func
    def seedp(s,I): # 种子：抖动的格点。整个格子在三维里斜着放，画面上看不出行列；第四个数是权重，权重大的块大
        h=hash3(I[0],I[1],I[2],s.seed); q=s.R@((I.cast(ti.f32)+.5+.42*hv(h))*S0); return v4(q[0],q[1],q[2],WT*(u01(_h(h+ti.u32(5)))-.5)*S0*S0)
    @ti.func
    def top(s,p): # p 在哪个大块里
        i=ti.floor(s.R.transpose()@p/S0).cast(ti.i32); b=1e9; B=i
        for m in range(27):
            g=s.seedp(i+nb(m)); e=(g.xyz-p).norm_sqr()-g[3]
            if e<b: b=e; B=i+nb(m)
        return B
    @ti.func
    def fault(s,c): # 主裂带：两族缓慢弯曲的面，离它越近碎得越细。安静的大镜面和粉碎的裂带由此并存
        x,y,z=c[0],c[1],c[2]; f1=ti.abs(ti.sin(.95*(-.48*x+.88*y+.35*z)+.70*ti.sin(.8*x+.5*z+.4)-.12))/.95; f2=ti.abs(ti.sin(.70*(.93*x+.36*y-.4*z)+.70*ti.sin(.9*y+1.7)+1.2))/.70; f=ti.min(f1,f2*1.2)
        return (.95*ti.exp(-(f/.15)**2)+.45*ti.exp(-f/.25))*s.P[K.crush]-.14
    @ti.func
    def node(s,h,sz,npv,D,q,l):
        """一次劈裂，返回 (法线, 位置) 和这一刀有多大程度被推到块外。
        碎块从不凭空出现：刀口随时间滑动，滑进来时新碎片从零长大，滑出去时缩小到零。太小看不清的、损伤不够的，也是这样退场，所以没有跳变"""
        T=s.P[K.T]; r=hv(h); h2=_h(h+ti.u32(77)); r2=hv(h2); n=nrm(r-.72*r.dot(npv)*npv+v3(1e-3,2e-3,0.)); u=.27*r2[0]+.055*ti.sin(T*(.12+.08*r2[1])+r2[2]*9.)
        q=ti.max(q,ti.max(1-ss(3.,7.,sz/s.P[K.px]),ss(.16,.30,l*.085-D))); u+=1.5*q*(1. if r2[1]>0 else -1.); return v4(n[0],n[1],n[2],u),q
    @ti.func
    def leaf(s,p,d,I): 
        """p 所在的碎片：沿 d 的出口距离、出口断面的法线和编号、截面的 (倾角, 高度)、(中心, 尺寸)、弧心、弧度。
        每一层对碎片的影响都乘以 1-q：新的一刀刚要切进来时影响为零，所以劈裂的层数随变焦和时间增减时，镜中的光不会跳"""
        h=hash3(I[0],I[1],I[2],s.seed+5); c=s.seedp(I).xyz; sz=S0*1.05; npv=v3(0.,0.,1.); D=s.P[K.dmg]+.30*(u01(h)*2-1); q=0.; ff=0.; t=1e9; n=npv; id=ti.u32(0); kap=hv(_h(h+ti.u32(9))); ra=hv(_h(h+ti.u32(311))); rb=hv(_h(h+ti.u32(911)))
        for l in range(NL):
            if l==2 or l==5 or l==8: ff=s.fault(c)
            g,q=s.node(h,sz,npv,D+ff,q,ti.cast(l,ti.f32))
            if q>=1.: break
            m=g.xyz; u=g[3]; k=m.dot(p-c)/sz-u; sd=1. if k>0 else -1.; md=m.dot(d)
            if k*md<0:
                tc=-k*sz/md
                if tc<t: t=tc; n=m; id=h
            h=_h(h*ti.u32(2654435761)+ti.cast(k>0,ti.u32)*ti.u32(40503)+ti.u32(1)); r=hv(_h(h+ti.u32(9))); f=(1-q)*ti.pow(.82,l); kap+=v3(r[0]*f*.75,r[1]*f*.75,r[2]*f*.85)   # 兄弟碎片的倾角相近，隔得远的差得多：镜中的光就一级一级地错开
            ra=mix(hv(_h(h+ti.u32(311))),ra,q); rb=mix(hv(_h(h+ti.u32(911))),rb,q); D+=(.24*sd*u*2+.13*r[2])*(1-q); c+=m*((1-q)*sz*(u+sd*.5)*.5); sz*=mix(.7937,1.,q); npv=m   # 劈下来的薄片损伤更重，下一刀更容易再碎
        return t,n,id,kap,v4(c[0]-s.P[K.ox],c[1]-s.P[K.oy],c[2],sz),ra,rb
    @ti.func
    def exit(s,p,d,I): # 大块的出口
        a=s.seedp(I); t=1e9; J=I; n=v3(0.,0.,1.)
        for m in range(27):
            if m!=13:
                b=s.seedp(I+nb(m)); g=b.xyz-a.xyz; gd=g.dot(d)
                if gd>1e-9:
                    tc=(((a+b).xyz*.5-p).dot(g)+(a[3]-b[3])*.5)/gd
                    if tc<t: t=tc; J=I+nb(m); n=g
        return ti.max(t,0.),J,nrm(n)
    @ti.func
    def step(s,ps,ds,I): # 走到这块碎片的边上：两种出口取近的；own=0 表示进了隔壁大块 J
        tx,J,nx=s.exit(ps,ds,I); t,n,id,kap,c,ra,rb=s.leaf(ps,ds,I); own=1
        if tx<t: t=tx; n=nx; own=0; id=pair(I,J)
        return t,n,id,kap,c,ra,rb,own,J
    @ti.func
    def edges(s,p,I,Nf): # 断面上的一点离最近两条棱多远（世界度量）、棱朝哪边、是第几层的裂缝
        dl=s.P[K.dl]; a=s.seedp(I); b1=1e9; e1=v3(0.,0.,0.); b2=1e9; e2=e1; i1=ti.u32(0); L1=2.; L2=2.
        for m in range(27):
            if m!=13:
                b=s.seedp(I+nb(m)); g=b.xyz-a.xyz; M=v3(g[0],g[1],dl*g[2]); L=M.norm(); M/=L; c=M.dot(Nf); w=(((a+b).xyz*.5-p).dot(g)+(a[3]-b[3])*.5)/L/ti.sqrt(ti.max(1-c*c,1e-4))
                if c*c<.9995 and w<b1: b2=b1; e2=e1; L2=L1; b1=w; e1=M; L1=2.; i1=pair(I,I+nb(m))
                elif c*c<.9995 and w<b2: b2=w; e2=M; L2=2.
        h=hash3(I[0],I[1],I[2],s.seed+5); c0=a.xyz; sz=S0*1.05; npv=v3(0.,0.,1.); D=s.P[K.dmg]+.30*(u01(h)*2-1); q=0.; ff=0.
        for l in range(NL): # 与 leaf 同一棵劈裂树
            if l==2 or l==5 or l==8: ff=s.fault(c0)
            g,q=s.node(h,sz,npv,D+ff,q,ti.cast(l,ti.f32))
            if q>=1.: break
            m=g.xyz; u=g[3]; k=m.dot(p-c0)/sz-u; sd=1. if k>0 else -1.; M=v3(m[0],m[1],dl*m[2]); L=M.norm(); M/=L; c=M.dot(Nf); w=ti.abs(k)*sz/L/ti.sqrt(ti.max(1-c*c,1e-4))
            if c*c<.9995 and w<b1: b2=b1; e2=e1; L2=L1; b1=w; e1=-sd*M; L1=l+1.+8.*q; i1=h
            elif c*c<.9995 and w<b2: b2=w; e2=-sd*M; L2=l+1.+8.*q
            h=_h(h*ti.u32(2654435761)+ti.cast(k>0,ti.u32)*ti.u32(40503)+ti.u32(1)); r=hv(_h(h+ti.u32(9))); D+=(.24*sd*u*2+.13*r[2])*(1-q); c0+=m*((1-q)*sz*(u+sd*.5)*.5); sz*=mix(.7937,1.,q); npv=m
        return b1,e1,b2,e2,i1,L1,L2
    @ti.func
    def relief(s,c): x,y=(c[0]+s.P[K.ox])/S0,(c[1]+s.P[K.oy])/S0; return s.P[K.relief]*(ti.sin(.62*x+1.1*ti.sin(.41*y+.6)+.9)+ti.sin(.55*y-.8*ti.sin(.47*x)+2.1)+.5*ti.sin(1.3*x+.9*y+.4))   # 跨越许多碎块的高低起伏
    @ti.func
    def cap(s,p,d,kap,c): # 每块碎片都有自己的一个截面，截面以下是实体：起初全部共面，拼成一面镜子；δ 长大时各自升降、倾斜。返回视线何时穿过它
        g=v2(kap[0],kap[1])*s.P[K.tilt]; f=p[2]-kap[2]*s.P[K.amp]-s.relief(c.xyz)-g[0]*(p[0]-c[0])-g[1]*(p[1]-c[1]); fd=d[2]-g[0]*d[0]-g[1]*d[1]; t=1e9
        if f<=0: t=0.
        elif fd<-1e-6: t=-f/fd
        return t,nrm(v3(-g[0],-g[1],1.))
    # ---------- 光与断面 ----------
    @ti.func
    def bar(s,x,w,e,ro): # 平顶灯带：半宽 w、软边 e；ro 为反射面在一个像素里弯掉的角度，灯随之变宽变暗，总量不变，细棱上的亮点因此不闪
        W=w+ro*.8; E=e+ro; return (1-ss(W-.3*E,W+.7*E,ti.abs(x)))*(1-.5*ti.min((x/(W+E))**2,1.))*w/W
    @ti.func
    def lamp(s,az,el,a0,wa,e0,sl): # 低处的灯：(方位上的强弱, 离灯带中线的仰角差)
        g=ti.math.fract((az-a0)/6.2831853+.5)-.5; return v2(ti.exp(-(g/wa)**2),el-e0-sl*g)
    @ti.func
    def env(s,q,r,ro): # 暗房里的几条窄灯。q 为画面坐标：灯离得近，平整的镜面上也有渐变。返回 (冷光, 暖光)
        T=s.P[K.T]; key,fill=s.P[K.key],s.P[K.fill]; d=nrm(r+v3(q[0],q[1],0.)*s.P[K.near]); o=v2(0.,0.); up=ss(-.2,.4,d[2])
        a=.95+.03*ti.sin(T*.11); x=d[0]*ti.cos(a)+d[1]*ti.sin(a)-.015-.02*ti.sin(T*.17); y=d[1]*ti.cos(a)-d[0]*ti.sin(a); hw=s.P[K.hw]; lo=ss(-.95,-.25,y)*(1-ss(.25,.95,y))
        o[0]+=(7.6*key*s.bar(x,.0080,.005,ro+s.P[K.blur])+s.P[K.halo]*ti.exp(.6-ti.sqrt((x/hw)**2+.36))+s.P[K.sheen]*ti.exp(-(x/.24)**2))*(.10+.90*lo)*up+.30*key*s.bar(x-.032,.0022,.002,ro+s.P[K.blur]*.3)*lo*up   # 主灯：一条窄柔光箱；旁边的细线是玻璃背面的重影
        az=ti.atan2(d[1],d[0]); el=ti.asin(ti.max(ti.min(d[2],1.),-1.))
        g=s.lamp(az,el,2.5,.14,.46,.25); o[0]+=6.*g[0]*s.bar(g[1],.026,.022,ro)+(.20+.55*fill)*g[0]*ti.exp(-ti.abs(g[1])/.18)    # 左侧低位的轮廓灯，外面一圈很弱的大柔光给出中间调
        g=s.lamp(az,el,-.75,.10,.16,.2); o[1]+=3.4*g[0]*s.bar(g[1],.018,.020,ro)+(.20+.40*fill)*g[0]*ti.exp(-ti.abs(g[1])/.16)   # 右下很窄的一条，略暖
        g=s.lamp(az,el,.9,.11,.95,0.); o[0]+=2.4*g[0]*s.bar(g[1],.016,.018,ro)+(.16+.30*fill)*g[0]*ti.exp(-ti.abs(g[1])/.12)
        o[0]+=s.P[K.soft]*(ti.exp(-(1-d.dot(v3(-.56,.44,.70)))/.055)+.22*ti.exp(-(1-d.dot(v3(.62,-.30,.72)))/.045))   # 长出体积以后才亮起的侧上方柔光
        m=.5+.5*ti.sin(5.1*d[0]+2.6*d[1]+1.4*ti.sin(3.1*d[1]-.8)+.6); m*=m; o[0]+=.10*(.4+fill)*m*m*up; m=.5+.5*ti.sin(6.3*d[1]-3.4*d[0]+1.2*ti.sin(4.*d[0])+2.2); m*=m; o[1]+=.06*(.4+fill)*m*m*up   # 暗房里说不清是什么的极暗反光，让黑镜面也有层次
        pl=q[0]*.56+q[1]*.83+.03; o*=mix(1.,.11+1.55*ti.exp(-(pl/.19)**2),s.P[K.pool]); o[0]+=.006+.012*ss(-.2,1.,d[1])*up; return o   # 体积阶段光只斜扫过画面中间一条，两侧沉进黑里
    @ti.func
    def shade(s,n,I,r1,r2,c,ps):
        """断面上一点的 (法线, 裂缝遮光, 一个像素里法线弯掉多少)。贝壳状断口：整面微凹，带几圈由起裂点散开的弧纹；曲率按碎片大小缩放，大小碎片都像同一种玻璃。
        棱上崩掉一串小贝壳，每一片朝向不同，所以棱上的光是断续的"""
        px,dl=s.P[K.px],s.P[K.dl]; N=n; sz=c[3]; q=ps-v3(c[0]+s.P[K.ox],c[1]+s.P[K.oy],c[2])-r1*sz*.35; q-=n*q.dot(n); sw=s.P[K.swell]
        if sw>1e-4: a1,a2=ps[0]*.085/S0,ps[1]*.085/S0; N=nrm(N+sw*v3(ti.cos(a1+1.3*ti.sin(a2*.7+.3))+.6*ti.cos(2.3*a1-1.1*a2+1.),ti.cos(a2*1.1+1.2*ti.sin(a1*.8+2.))+.6*ti.sin(1.9*a2+1.4*a1),0.))   # 碎成颗粒以后仍留着的大尺度起伏
        L=q.norm()+1e-5; k=L/sz; k/=ti.sqrt(1+k*k*.25); tn=v3(q[0],q[1],q[2]*dl)/L
        N=nrm(N+s.P[K.conch]*tn*(s.P[K.curv]*k*(r2[0]+.45*ti.max(ti.min(r2[0]*5.,1.),-1.)+1.6*k*k*r2[2])+s.P[K.rip]*ti.sin(k*(15.+9.*r2[1])+1.5*ti.sin(k*4.+r2[2]*5))*ti.exp(-k*1.4)*ss(.05,.75,k)*(1-ss(.02,.08,px/sz))))
        b1,e1,b2,e2,i1,L1,L2=s.edges(ps,I,n); rr=hv(_h(i1+ti.u32(17))); f1=ti.pow(.84,L1); tg=n.cross(e1); al=(ps[0]*tg[0]+ps[1]*tg[1]+ps[2]*tg[2]*dl)/S0; tp=.5+.5*ti.sin(al*3.1+rr[2]*7.)
        h1=al*(9.+4.*rr[0])+rr[1]*9+.9*ti.sin(al*4.3+rr[0]*5); h2=al*(31.+9.*rr[1])+rr[2]*9; ch=(.45+.80*ti.abs(ti.sin(h1)))*(.70+.45*ti.abs(ti.sin(h2)))
        bw=ti.max(s.P[K.bev]*f1*(.35+1.5*tp)*ch,2.2*px); bw2=ti.max(s.P[K.bev]*ti.pow(.84,L2),2.2*px); hl=1-ss(4.,8.,L1); be=ti.min(s.P[K.bev]*f1/(1.6*px),1.)*hl; x=sat(1-b1/bw); x2=sat(1-b2/bw2); fl=ti.cos(h1)*(1. if ti.sin(h1)>0 else -1.)+.6*ti.cos(h2)*(1. if ti.sin(h2)>0 else -1.)
        N=nrm(N+be*(e1*(x*x*1.2)+tg*(fl*.45*x)+e2*(x2*x2*.8))); gw=s.P[K.gap]*f1*f1*(.15+1.7*tp*tp)*(.75+.35*ch); g0=.55*px; gap=1-(1-ss(.5,1.,b1/ti.max(gw,g0)))*ti.min(gw/g0*1.4,1.)*hl   # 裂缝有粗有细：层级越深越细，沿长度渐渐收尖；再深就只是发丝裂，缝看不见，只有镜中的光在那里错开一点
        if N[2]>-.5: N=nrm(mix(N,v3(0.,0.,1.),s.P[K.align]))   # 错位消失，碎块的朝向归于一致
        return N,gap,(1.2*x*px/bw+.8*x2*px/bw2)*.9*be
    @ti.func
    def fres(s,c): F0=s.P[K.F0]; return F0+(1-F0)*ti.pow(1-ti.min(ti.abs(c),1.),5)
    @ti.func
    def face(s,n): return nrm(v3(n[0],n[1],n[2]*s.P[K.dl]))   # 结构坐标里的法线 → 世界里的法线
    @ti.func
    def ray(s,x,y):
        dk=1.; x0,y0=x,y
        for m in range(3): # 微视界：按透镜方程把像点换回源点；中心一颗边缘锐利的黑圆
            g=s.PI[m]
            if ti.abs(g[2])>1e-7:
                e=v2(x0-g[0],y0-g[1]); r2=e.norm_sqr()+1e-9; r=ti.sqrt(r2); f=g[2]/r2*ti.exp(-r2/(25.*ti.abs(g[2])+1e-9)); x-=e[0]*f; y-=e[1]*f
                if g[3]>0: dk*=ss(g[3]-.35/s.W,g[3]+.35/s.W,r)
        w=s.P[K.w]; e=2e-4*(1+w*.02); A=s.P[K.amp]*2.9+s.P[K.relief]*2.5+s.P[K.tilt]*1.6*S0+10*e; d=v3(0.,0.,-1.); p=v3(x*w,y*w,A); T=1.; C=v2(0.,0.); Z=0.; sg=s.P[K.sig]; I=s.top(s.st(p)); nl=v3(0.,0.,1.); il=ti.u32(0)
        for it in range(64): # 先在空处逐块往下走，直到碰上实体
            t1,n1,id1,kap,c,ra,rb,own,J=s.step(s.st(p),v3(d[0],d[1],d[2]*s.P[K.dl]),I); ts,N=s.cap(p,d,kap,c)
            if ts<t1:
                pp=p+d*ts; Z=pp[2]; T*=ti.exp(ti.min(Z,0.)*s.P[K.fog])
                if ts<=0. and it>0: N=nl; ra=hv(_h(il+ti.u32(311))); rb=hv(_h(il+ti.u32(911)))   # 不是从截面，而是从侧面的断面进去的
                if N.dot(d)>0: N=-N
                n,gap,ro=s.shade(N,I,ra,rb,c,s.st(pp))
                if n.dot(d)>-.02: n=nrm(n-d*(n.dot(d)+.02))
                cs=-n.dot(d); F=s.fres(cs); r=refl(d,n)
                # 反射光走几步，看有没有被别的碎片挡住；挡住了就在那一面上再反射一次
                p2=pp+n*e; I2=I; r2=r; F2=1.; nb2=N; hit=0
                for j in range(5):
                    if p2[2]>A and r2[2]>0: break
                    t2,n2,id2,k2,c2,ra2,rb2,ow,J2=s.step(s.st(p2),v3(r2[0],r2[1],r2[2]*s.P[K.dl]),I2)
                    if j>0:
                        t3,M=s.cap(p2,r2,k2,c2)
                        if t3<t2:
                            if t3<=0.: M=nb2
                            if M.dot(r2)>0: M=-M
                            F2=s.fres(M.dot(r2)); r2=refl(r2,M); hit=1; break
                    p2+=r2*(t2+e); nb2=s.face(n2)
                    if ow==0: I2=J2
                E=s.env(pp.xy/w,r2,ro)*F2
                if hit: E+=.30*s.env(pp.xy/w,r,ro+.05)   # 挡在前面的碎片是半透明的，灯会透过来一点
                C+=T*gap*F*E; T*=(1-F)*gap
                # 折射进去：内部的裂面隔着一层极薄的空隙，斜着看会全反射，像水银
                k=1-(1-cs*cs)/2.25; d=nrm(d/1.5+(cs/1.5-ti.sqrt(k))*n); p=pp-n*e
                for j in range(5):
                    if T<.02: break
                    t2,n2,id2,k2,c2,ra2,rb2,ow,J2=s.step(s.st(p),v3(d[0],d[1],d[2]*s.P[K.dl]),I); t2=ti.min(t2,50.); T*=ti.exp(-t2*sg); p+=d*t2
                    if T<.02: break
                    M=s.face(n2)
                    if M.dot(d)>0: M=-M
                    m,g2,ro2=s.shade(M,I,hv(_h(id2+ti.u32(311))),hv(_h(id2+ti.u32(911))),c2,s.st(p))
                    if m.dot(d)>-.02: m=nrm(m-d*(m.dot(d)+.02))
                    cc=-m.dot(d); si=2.25*(1-cc*cc); R=1.
                    if si<1: R=.08+.92*ti.pow(1-ti.sqrt(1-si),5)
                    R*=s.P[K.R]; r3=refl(d,m); es=ti.exp(-sg*ti.max(-p[2],0.)*1.2/ti.max(r3[2],.25)); ro3=r3   # es：反射光还要穿出来
                    if r3[2]>0: ro3=nrm(v3(r3[0]*1.5,r3[1]*1.5,ti.max(r3[2]*1.5-.5,.05)))
                    C+=T*R*g2*es*.9*s.env(p.xy/w,ro3,ro2+.01); T*=1-R; p+=d*e
                    if ow==0: I=J2
                break
            p+=d*(t1+e); nl=s.face(n1); il=id1
            if own==0: I=J
        return v4(C[0]*dk,C[1]*dk,Z/w,1.)
    @ti.kernel
    def render(s,spp:ti.i32): # 每个像素内的取样点固定，画面不随帧抖动
        for y,x in s.img:
            o=v4(0.,0.,0.,0.)
            for k in range(spp): o+=s.ray((x+ti.math.fract((k+.5)*.7548777)-s.W/2)/s.W,(s.H/2-y-ti.math.fract((k+.5)*.5698403))/s.W)/spp
            s.img[y,x]=o
    @ti.kernel
    def calm(s): # 已经是光滑的真空：一面完好的暗镜，不必再找碎片
        for y,x in s.img: e=s.env(v2(x+.5-s.W/2,s.H/2-y-.5)/s.W,v3(0.,0.,1.),0.)*s.fres(1.); s.img[y,x]=v4(e[0],e[1],0.,1.)
    @ti.kernel
    def bokeh(s,zf:ti.f32,k:ti.f32,rm:ti.f32): # 景深：按深度算弥散圆，亮点散成圆斑
        for y,x in s.out:
            c=s.img[y,x]; r0=ti.min(ti.abs(c[2]-zf)*k,rm); w0=1./ti.max(r0*r0,.6); o=v2(c[0],c[1])*w0; A=w0
            for i in range(1,s.nt):
                r=rm*ti.sqrt(i/float(s.nt)); th=i*2.3999632; u=ti.max(ti.min(ti.cast(ti.round(x+r*ti.cos(th)),ti.i32),s.W-1),0); v=ti.max(ti.min(ti.cast(ti.round(y+r*ti.sin(th)),ti.i32),s.H-1),0); q=s.img[v,u]; rq=ti.min(ti.abs(q[2]-zf)*k,rm)
                if q[2]<c[2]: rq=ti.min(rq,r0*1.5+.4)   # 后面的光斑不许漫到前面清楚的物体上
                w=ss(r-.8,r+.8,rq)/ti.max(rq*rq,.6); o+=w*v2(q[0],q[1]); A+=w
            s.out[y,x]=v4(o[0]/A,o[1]/A,c[2],1.)
class Quantum(Shot):
    """只是 (t, w) 的函数，不带任何上一帧的状态：t 只管极慢的滑动，样子全由画面宽 w 决定。所以片尾倒着落回来（t 从负数走到 0）时，正好停在第一帧上"""
    O=(-45.1,-47.8)   # 变焦中心落在这块空间的哪里。从一千多处里挑出来的构图：一道完整的光照在完好的暗镜上，撞到断口碎成一片星屑，到另一边又接上
    PINCH=((1.9e-35,.62,(-.05,-.02),.050),(2.24e-34,.48,(.095,.055),.026))   # 两次捏合：(峰值时的画面宽, 时长尺度, 那时在画面上的位置, 爱因斯坦半径)，长度以画面宽为 1
    def setup(s):
        lumen.init(); s.v=Shards(s.W,s.H); s.spp=max(int(round(6*getattr(s.ctx,'q',1.))),1); f=s.ctx.film; s.t0=s.shot['t0']; s.tp=[f.when(p[0]) for p in s.PINCH]   # 拉远时经过那个画面宽的时刻
    def par(s,t,w):
        x=w/U; l=float(np.log10(x)); sm=lambda a,b: float(lens.sm(a,b,l)); dl=sm(-.05,1.05); m=sm(1.05,2.7); k=(1-m)**1.6; kt=(1-m)**2.0   # dl：维度从 2 长到 3；m：碎块的错位消失，融成连续的真空
        return dict(T=t,px=x/s.W,w=x,dl=.05+.95*dl,zc=.010*t,ox=s.O[0],oy=s.O[1],     # 时间、像素、画面宽、δ、切片缓慢推进、变焦中心
            tilt=(.028+.34*dl**2.2)*kt,amp=(.002+.55*dl)*k,relief=.5*dl*k,           # 截面的倾斜、高低、大起伏
            dmg=.44-.28*sm(.1,.9),crush=1-.75*sm(.25,1.),align=sm(2.05,2.6),         # 破碎程度、裂带强弱、朝向归一
            curv=.065+.015*dl,rip=.008-.003*dl,conch=k,swell=.040*sm(1.2,2.)*(1-sm(1.95,2.4)),bev=.011*k,gap=.0075*k,   # 断面的弧度与弧纹、棱、缝
            F0=.12+.12*dl-.12*sm(2.3,3.),sig=2.6-.8*dl,R=(.8-.25*dl)*k,fog=.28*dl*k,near=.55,                         # 反射率、吸收、内部裂面、纵深里的暗
            key=1-sm(2.02,2.5),blur=.14*sm(2.15,2.65),halo=.55-.33*sm(2.2,3.4),hw=.03+.13*sm(2.1,3.4),sheen=.13+.20*sm(.15,.42)*(1-sm(.62,1.1))-.05*sm(2.2,3.2),fill=(.5+.5*dl)*(1-sm(1.3,2.3)),soft=2.4*dl**1.4*(1-sm(1.5,2.5)),pool=.85*dl*(1-sm(1.9,2.6)))   # 灯
    def pinch(s,t,w):
        """峰值跟着画面宽走：变焦曲线怎么改，都捏在同一块碎片、同一道光旁边。正着拉远时才有，片尾落回来时没有"""
        for i in range(3): s.v.PI[i]=[0.,0.,0.,0.]
        for i,(wp,d,(x,y),re) in enumerate(s.PINCH):
            u=(t-s.tp[i])/d
            if t<0 or not -1.6<u<2.4: continue
            g=float(lens.sm(-1.6,-.05,u))**4 if u<0 else float(np.exp(-(u/.42)**2)-.10*np.exp(-((u-1.05)/.38)**2))   # 慢慢收紧，猛然弹开，带一点回弹
            z=wp/w; r=re*min(z,1.5); s.v.PI[i]=[x*z,y*z,r*r*g,.85*r*max(g,0.)**.5]
    def frame(s,t,w):
        t=t+s.t0; P=s.par(t,w); l=np.log10(w/U)      # 开场、平息、片尾落回来都用同一只钟：正着是全片秒数，落回来时从负数走到 0
        for n,v in P.items(): s.v.P[getattr(K,n)]=float(v)
        s.pinch(t,w)
        if P['conch']>0: s.v.render(s.spp)
        else: s.v.calm()
        a=s.v.img.to_numpy(); k=float(lens.sm(.25,.95,l)*(1-lens.sm(1.3,2.2,l)))
        if k>0: s.v.bokeh(float(np.median(a[...,2])),k*s.W*.015,max(5.*s.K,1.)); a=s.v.out.to_numpy()   # 焦点落在整幅画面深度的中位数上
        return (a[...,:1]*np.float32([.97,1.,1.04])+a[...,1:2]*np.float32([1.035,1.,.955])).astype(np.float32)   # 银盐的中性灰，两种灯只差一点点冷暖
make=Quantum
if __name__=='__main__':
    """单看一张（先把仓库根目录加进 PYTHONPATH）：python films/duishi/shots/quantum.py 输出.png 秒 画面宽(米) [宽x高]。变焦曲线是试拍用的，正片以 film.json 为准"""
    import sys, cv2; from scipy.interpolate import PchipInterpolator; from shortkit import grade
    class Trial: # 试拍的变焦：静止起步，约 4 秒到 1e-34，7.5 秒到 1e-33，12.5 秒到 1e-30；负的时间是片尾落回来的那几秒
        f=PchipInterpolator([-6,-4,-2.4,-1.,0,1.,2.4,4,5.8,7.5,9.3,11,12.5],[-32,-33,-34,-34.75,-35,-34.9,-34.5,-34,-33.5,-33,-32.2,-31.1,-30])
        def width(s,t): return float(10**s.f(np.clip(t,-6,12.5)))
        def when(s,w): t=np.linspace(0,12.5,2000); return float(np.interp(np.log10(w),s.f(t),t))
    W,H=map(int,(sys.argv[4] if len(sys.argv)>4 else '960x540').split('x')); c=SimpleNamespace(film=Trial(),W=W,H=H,fps=30,q=1.,K=W/1920); t=float(sys.argv[2]); im=Quantum(c,{'t0':0.}).frame(t,float(sys.argv[3])); cv2.imwrite(sys.argv[1],(grade.grade(im,**LOOK['foam_storm'])[...,::-1]*255+.5).astype(np.uint8))
