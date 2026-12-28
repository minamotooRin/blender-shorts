"""冠鲸藤壶：成簇长在鲸的头部，从开口伸出羽状蔓足滤食。皮肤一段和母子一段共用（画面宽 9 米以内），叠在鲸的画面上。
依据：冠鲸藤壶直径约 2 到 6 厘米，灰白的外壳由六块壳板围成，表面是一道道向外分叉的棱；开口里是灰紫色的软膜。画面单位厘米，原点在鲸眼。"""
import numpy as np, taichi as ti
from shortkit import lens; from shortkit.stage import fine; from shortkit.relief import *
@ti.data_oriented
class Barnacles:
    def __init__(s,W,H):
        s.W,s.H=W,H; s.R=Relief(W,H,2 if fine(W,2000) else 1); s.o=ti.Vector.field(4,ti.f32,(H,W)); s.g=ti.field(ti.f32,(H,W)); s.lit=ti.field(ti.f32,(H,W)); g=np.random.default_rng(41); B=[]
        # 簇：中间几只老的挤在一起、互相压着，外围零星几只小的；大小按长尾分布，多数偏小
        for cx,cy,k,sp in ((-25.5,-10.5,11,2.3),(34.,-17.,17,4.0),(-47.,20.,6,3.2),(19.,24.,4,2.0),(61.,9.,12,4.4),(24.3,-5.9,1,.1),(-23.8,13.6,1,.1),(31.,6.,2,1.),(-35.,-25.,3,1.6),(-70.,-14.,9,3.4),(3.,-31.,5,2.0)):
            t=0; q=0; an=g.uniform(0,3.14); st=np.array([1.55,.62]) if k>3 else np.ones(2)
            while t<k and q<600:
                q+=1; e=g.normal(0,sp*(.45 if t<k*.6 else 1.05),2)*st*(k>1); p=np.array([cx+e[0]*np.cos(an)-e[1]*np.sin(an),cy+e[0]*np.sin(an)+e[1]*np.cos(an)]); r=float(np.clip(.62*(1+g.pareto(2.1)),.62,3.1)) if k>1 else g.uniform(.45,.9)
                if t==0 and k>4: r=g.uniform(2.3,3.1)
                if all(np.hypot(*(p-b[:2]))>(r+b[2])*(.80 if min(r,b[2])>1. else .93) for b in B): B.append((*p,r,g.uniform(0,6.283),g.random())); t+=1
        B=[b for b in B if np.hypot(b[0],b[1])>75.]      # 眼睛四周七十五厘米内不长藤壶：离得近时一簇簇的孔洞让人不安
        s.B=np.array(B); s.bf=ti.Vector.field(4,ti.f32,len(B)); s.bf.from_numpy(s.B[:,:4].astype(np.float32)); s.nb=len(B); n=len(B)
        z=lambda a:(lambda f:(f.from_numpy(a.astype(np.float32)),f)[1])(ti.Vector.field(4,ti.f32,n)); tl=g.normal(0,.16,(n,2)); el,ea=g.uniform(.74,1.0,n),g.uniform(0,3.14,n); s.b2=z(np.stack([el,ea,tl[:,0],tl[:,1]],-1)); q=1.3*tl/(1+1.3*np.hypot(*tl.T))[:,None]*s.B[:,2:3]*np.stack([np.ones(n),el],-1); s.mouth=np.stack([q[:,0]*np.cos(ea)-q[:,1]*np.sin(ea),q[:,0]*np.sin(ea)+q[:,1]*np.cos(ea)],-1); s.b3=z(np.stack([np.round(g.uniform(9,16,n))+0.,g.uniform(.24,.50,n),g.uniform(.30,.68,n),g.uniform(.45,1.25,n)],-1))   # 椭圆度与方向、顶口偏斜；棱数、开口、高矮、新旧
    def cirri(s,T,w): # 蔓足：六对弯曲的羽枝，一伸一收，像手抓水；每枝两侧长满细毛
        P=[]; Q=[]
        for b,mo in zip(s.B,s.mouth):
            if abs(b[0])>w/2+5 or abs(b[1])>w*.2813+5: continue
            x,y,r,a0,h=b; x+=mo[0]; y+=mo[1]; f=((T/(1.7+.9*h)+h*7)%1.); op=float(lens.sm(0,.24,f)*lens.sm(.96,.55,f))
            if op<.03: continue
            for k in range(12):
                sd=1 if k%2 else -1; j=k//2; le=r*(1.35-.12*j)*(.30+.70*op); fan=a0+sd*(.09+.15*j)*(.35+.65*op)+.22*np.sin(T*1.1+h*9); u=np.linspace(0,1,13); curl=(2.0-1.25*op)*u**1.6; c=np.cumsum(np.stack([np.cos(fan+sd*curl*.34),np.sin(fan+sd*curl*.34),.55-.95*u],-1),0)*le/13; c=c-c[0]; X=np.stack([x+.10*r*np.cos(fan)+c[:,0],y+.10*r*np.sin(fan)+c[:,1],.42*r+c[:,2]*.5,r*.030*(1-.62*u)*op**.4],-1); P.append(np.concatenate([X[:-1],X[1:]],-1)); Q.append(np.tile([0,.75,1.,h],(12,2)))
                d=np.gradient(c[:,:2],axis=0); d/=np.linalg.norm(d,axis=-1,keepdims=True)+1e-6; nn=np.stack([-d[:,1],d[:,0]],-1)
                for sg in (-1,1):
                    for e in (.0,):
                        a=X[1:]*(1-e)+X[:-1]*e; ln=((.08+.17*op)*r*np.sin(np.pi*np.minimum(u[1:]*.88+.12,1))**.7)[:,None]; tip=a[:,:2]+(nn[1:]*sg*.74+d[1:]*.67)*ln; P.append(np.concatenate([a[:,:3],a[:,3:]*.22,tip,a[:,2:3]-.03*r,a[:,3:]*.07],-1)); Q.append(np.tile([0,.75,1.,h],(12,2)))
        return (np.concatenate(P).astype(np.float32),np.concatenate(Q).astype(np.float32)) if P else (None,None)
    @ti.kernel
    def geo(s,sq:ti.f32):
        R=s.R
        for i,j in R.Z:
            p=R.xy(i,j); p[1]/=sq; zc=R.Z[i,j]; z=0.; ty=0.; tn=0.; hr=1.
            for n in range(s.nb):
                c=s.bf[n]; o=p-v2(c[0],c[1]); r=c[2]; e2=s.b2[n]; e3=s.b3[n]
                if o.dot(o)<r*r*2.1:
                    ce=ti.cos(e2[1]); se=ti.sin(e2[1]); q0=v2(o[0]*ce+o[1]*se,(o[1]*ce-o[0]*se)/e2[0]); fl=sat(1-q0.norm()/r); o=q0-v2(e2[2],e2[3])*r*fl*1.3
                    an=ti.atan2(o[1],o[0])+c[3]; cs=v2(ti.cos(an),ti.sin(an)); d=o.norm()/r*(1+.13*noise2(cs*1.1+n*3.,161)+.05*noise2(cs*3.7+n*3.,162)); hh=e3[2]*r
                    rb=ti.abs(ti.sin(an*e3[0]+1.8*noise2(cs*3.+n,163))); rb=mix(rb,.55*rb+.45*ti.abs(ti.sin(an*41.+.9*noise2(cs*4.+n,164))),ss(.62,.86,d)); op=e3[1]+.022*ti.cos(an*6.)+.03*noise2(cs*1.6+n*7.,165); seam=ti.exp(-(ti.sin(an*3.)/.085)**2)*ss(.4,.6,d)
                    if d<1.02:
                        z1=0.; t1=1.; n1=0.; h1=1.
                        if d>op: f=(1.02-d)/(1.02-op); z1=hh*ti.pow(f,.60)+.060*r*(rb-.5)*ss(op,op+.16,d)*ss(1.02,.90,d)-.055*r*seam-.010*r*ss(.2,1.,ti.sin(d*64.+4.*noise2(cs*3.,166)))*ss(.4,.6,d); n1=(.25+.75*rb)*(1-.7*seam)*e3[3]*(1-.45*ss(.1,.7,noise2(o/r*1.9+n*5.,171))); h1=ss(op,op+.05,d)
                        else: u=d/op; v=o.dot(v2(ti.cos(c[3]*3.),ti.sin(c[3]*3.)))/r; z1=hh*(.42+.30*(1-u*u)+.25*ss(.80,1.,u))-.16*hh*ti.exp(-(v/.035)**2)*ss(.95,.5,u)+.012*r*noise2(o/r*9.,167); t1=2.; n1=ss(.7,1.,u)+.5*ti.exp(-((ti.abs(v)-.07)/.035)**2)
                        if z1>z or ty<.5: z=z1; ty=t1; tn=n1; hr=h1       # 挤在一起的几只，高的盖住矮的
                    elif ty<.5: z=ti.max(z,.075*r*ti.exp(-((d-1.10)/.085)**2))        # 皮肤在壳边微微隆起
            if zc>z: z=zc; ty=3.; tn=0.
            R.Z[i,j]=z; R.A[i,j]=v4(ty,tn,hr,0.)
    @ti.kernel
    def shade(s,far:ti.f32):
        R=s.R; L=v3(-.74,.36,.56).normalized(); Hv=(L+v3(0.,0.,1.)).normalized(); n2=R.ss*R.ss
        for y,x in s.o:
            a=v4(0.,0.,0.,0.); g=0.
            for q in range(n2):
                i,j=y*R.ss+q//R.ss,x*R.ss+q%R.ss; A=R.A[i,j]; n=R.N[i,j]; p=R.xy(i,j); ty=A[0]; li=s.lit[y,x]
                if ty>.5:
                    al=v3(.255,.265,.260)*(.26+.80*A[1])*(.92+.35*noise2(p*.9,168)+.25*noise2(p*4.1,169)); al=mix(v3(.085,.095,.088),al,sat(.20+.95*A[1]))
                    if ty>1.5: al=v3(.115,.088,.112)*(.9+.4*noise2(p*3.,170))+v3(.12,.105,.115)*sat(A[1])
                    if ty>2.5: al=v3(.33,.265,.235)
                    dif=sat((n.dot(L)+.15)/1.15)*(.06+.94*R.sh[i,j]); c=al*(ti.pow(dif,1.15)*v3(1.45,1.42,1.30)*1.05*li+v3(.30,.55,.90)*.42*R.ao[i,j]*(.55+.45*n[2])); c+=(ti.pow(ti.max(n.dot(Hv),0.),70.)*.55+ti.pow(ti.max(n.dot(Hv),0.),14.)*.05)*R.sh[i,j]*li*v3(1.,.97,.9)*(1. if ty<2.5 else .3); k=.62 if ty>2.5 else 1.; a+=v4(c[0]*k,c[1]*k,c[2]*k,k)/n2
                g+=(1-.62*(1-R.sh[i,j])*ti.min(li,1.)-.45*(1-R.ao[i,j]))*(1+.10*(n.dot(L)-.56))/n2
            s.o[y,x]=a*far; s.g[y,x]=mix(1.,g,far)
    def overlay(s,out,T,w,squash=1.):
        """out：鲸的画面（线性光）；T：秒；w：画面宽（米）；squash：翻身时头部在画面里变窄的比例"""
        f=float(1-lens.sm(np.log(4.5),np.log(9.),np.log(w)))
        if f<=0: return out
        u=w*100; R=s.R; R.begin(u); P,Q=s.cirri(T,u) if u<130 else (None,None); P=P if P is None else P*np.array([1,1,1,1-lens.sm(55.,115.,u)]*2,np.float32); s.lit.from_numpy(np.clip(lens.blur(out.mean(-1).astype(np.float32),3.5/u*s.W)/.20,.30,1.25).astype(np.float32))
        if P is not None: P[:,[1,5]]*=squash; R.soft_caps(P,Q,.010,2.,.8,.8,0)
        R.resolve(.010,2.); s.geo(squash); R.normals(1.); R.shadow(-.899,.437,.68,5.,.12,22); R.occlude(max(.08,2.2*u/1920),1.6,4,1.2); s.shade(f); o=s.o.to_numpy(); return out*s.g.to_numpy()[...,None]*(1-o[...,3:])+o[...,:3]
