"""皮肤与来客：从鲸眼退到半个头，画面单位厘米。正中是定稿的鲸眼（线性图贴回原处），周围的鲸皮、水膜、藤壶和水珠逐像素着色。
依据：座头鲸皮肤光滑，留着藤壶脱落后的圆疤和同类划出的细痕；冠鲸藤壶成簇长在头部，从开口伸出羽状蔓足滤食；水珠里的甲藻受扰动时发一下蓝光。"""
import numpy as np, taichi as ti, cv2
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
LOOK={'skin':[[0,{'ev':.9,'contrast':1.13,'sat':1.1}],[7,{'ev':.55,'contrast':1.15,'sat':1.}]]}
SIMS={'eye_decal':{'script':'sims/eye_decal.py','args':['{cache}/eye_decal.npz'],'makes':'eye_decal.npz'}}
def eye_image(ctx): # 优先用整幅渲染的定稿鲸眼；其次用缓存的小图；都没有时把样张反算回线性光
    from shortkit import grade
    for p in sorted((ctx.film.dir/'out').glob('eye_*x*.exr'),key=lambda p:-p.stat().st_size): return grade.load(str(p))
    p=ctx.cache/'eye_decal.npz'
    if p.exists(): return np.load(p)['rgb'].astype(np.float32)
    a=cv2.imread(str(ctx.film.dir/'docs/stills/s14.jpg'))[...,::-1]/255.; x=np.logspace(-4,1.5,4000); c=.18*(x/.18)**1.13; v=np.clip(c*(2.51*c*.62+.03)*.62/(c*.62*(2.43*c*.62+.59)+.14),0,1)**(1/2.2); return (np.interp(a,v,x)/2**.9).astype(np.float32)
@ti.data_oriented
class Skin(Shot):
    def setup(s):
        lumen.init(); s.R=Relief(s.W,s.H,2); g=np.random.default_rng(29); s.eye=ti.Vector.field(3,ti.f32,(1080,1920)); s.eye.from_numpy(cv2.resize(eye_image(s.ctx),(1920,1080),interpolation=cv2.INTER_CUBIC).astype(np.float32))
        n=46; a=g.uniform(0,6.283,n); r=11+66*g.random(n)**.8; q=np.stack([r*np.cos(a),r*np.sin(a)*.62,g.gamma(3.,.55,n)*(.45+.55*np.minimum(r/40,1)),g.uniform(.3,1,n)],-1); s.ring=ti.Vector.field(4,ti.f32,n); s.ring.from_numpy(q.astype(np.float32))       # 藤壶留下的圆疤
        m=54; a=g.uniform(0,6.283,m); r=8+68*g.random(m); th=g.normal(.35,.5,m); L=g.gamma(2.5,2.6,m)*(.35+r/60); p=np.stack([r*np.cos(a),r*np.sin(a)*.6],-1); s.scr=ti.Vector.field(4,ti.f32,m); s.scr.from_numpy(np.concatenate([p,p+L[:,None]*np.stack([np.cos(th),np.sin(th)],-1)],-1).astype(np.float32)); s.sb=ti.field(ti.f32,m); s.sb.from_numpy(g.uniform(-.12,.12,m).astype(np.float32))
        B=[]; # 藤壶：两簇加零星几颗
        for cx,cy,k,sp in ((-24.,12.5,9,3.4),(43.,-15.,12,4.6),(17.,24.,4,2.6),(-54.,-21.,7,3.8),(8.3,6.9,1,.1),(-10.4,-6.2,1,.1),(30.,9.,1,.1),(-41.,30.,2,2.)):
            t=0
            while t<k:
                p=np.array([cx,cy])+g.normal(0,sp,2)*np.array([1.25,.8])*(k>1); r=g.uniform(.85,2.1)*(1. if k>1 else .55)
                if all(np.hypot(*(p-b[:2]))>(r+b[2])*.92 for b in B): B.append((*p,r,g.uniform(0,6.283),g.random())); t+=1
        s.B=np.array(B); s.bf=ti.Vector.field(4,ti.f32,len(B)); s.bf.from_numpy(s.B[:,:4].astype(np.float32)); s.nb=len(B)
    def cirri(s,T,w): # 蔓足：六对弯曲的羽枝，一伸一收，像手抓水
        P=[]; Q=[]
        for b in s.B:
            if abs(b[0])>w/2+4 or abs(b[1])>w*.2813+4: continue
            x,y,r,a0,h=b; f=((T/(1.5+.8*h)+h*7)%1.); op=float(lens.sm(0,.22,f)*lens.sm(.80,.45,f)); 
            if op<.02: continue
            for k in range(12):
                sd=1 if k%2 else -1; j=k//2; le=r*(1.45-.13*j)*(.35+.65*op); fan=a0+sd*(.10+.17*j)*(.35+.65*op)+.25*np.sin(T*1.1+h*9); u=np.linspace(0,1,9); curl=(1.9-1.2*op)*u**1.6; c=np.cumsum(np.stack([np.cos(fan+sd*curl*.30),np.sin(fan+sd*curl*.30),.55-.95*u],-1),0)*le/9; c=c-c[0]; X=np.stack([x+.12*r*np.cos(fan)+c[:,0],y+.12*r*np.sin(fan)+c[:,1],.62*r+c[:,2]*.55,r*.050*(1-.62*u)*op**.4],-1); P.append(np.concatenate([X[:-1],X[1:]],-1)); Q.append(np.tile([0,.75,4.,h],(8,2)))
                d=np.gradient(c[:,:2],axis=0); d/=np.linalg.norm(d,axis=-1,keepdims=True)+1e-6; nn=np.stack([-d[:,1],d[:,0]],-1)
                for sg in (-1,1): # 细毛
                    a=X[1:,:]; tip=a[:,:2]+(nn[1:]*sg*.80+d[1:]*.55)*(.20*r*np.sin(np.pi*np.minimum(u[1:]*.9+.1,1)))[:,None]; P.append(np.concatenate([a[:,:3],a[:,3:]*.45,tip,a[:,2:3]-.03*r,a[:,3:]*.18],-1)); Q.append(np.tile([0,.75,4.,h],(8,2)))
        return (np.concatenate(P).astype(np.float32),np.concatenate(Q).astype(np.float32)) if P else (None,None)
    @ti.func
    def line(s,x,T,dr): # 水边：起点对上定稿画面里的水线，随后退下去
        y=mix(-1.15,-2.40,ti.exp(-((x-1.2)/2.7)**2))-.45*ss(4.5,8.5,x)-.10*ti.max(ti.abs(x)-8.,0.)**.8; k=sat(dr*.25)
        return y-dr+k*(1.1*noise2(v2(x*.10,T*.35),151)+.5*noise2(v2(x*.31,T*.7),152))*ti.min(1.+dr*.10,3.2)+.12*noise2(v2(x*.9,T*1.1),153)*(.3+k)
    @ti.kernel
    def geo(s,T:ti.f32,dr:ti.f32,k:ti.f32,zr:ti.f32):
        R=s.R
        for i,j in R.S:
            p=R.xy(i,j); px=R.px(); r=p.norm(); far=ss(6.,16.,r)
            z=6.8*noise3(v3(p*.017,1.),154)*ss(9.,40.,r)+1.15*noise3(v3(p*.052,2.),155)*far+.16*noise3(v3(rot2(p,.4)*v2(.10,.26),4.),148)*far-.0011*p[1]*p[1]*ss(10.,60.,r)+.050*noise3(v3(p*.30,3.),156)+.011*fbm2l(rot2(p,.35)*v2(.9,2.1),157,px*1.6,4,.6)+.0028*fbm2l(p*7.,158,px*7.,3,.7)
            for q in range(3): f=p[1]*(1-.10*q)-(5.4+4.6*q)*ti.sqrt(ti.max(1-(p[0]/(15.+13.*q))**2*.8,0.))*(1. if p[1]>0 else .94)-(0. if p[1]>0 else -2.*(5.4+4.6*q)*ti.sqrt(ti.max(1-(p[0]/(15.+13.*q))**2*.8,0.))*.94); z-=(.10+.06*q)*ti.exp(-(f/(.30+.22*q))**2)*ss(1.15,.65,ti.abs(p[0])/(13.+11.*q))*far*(.45+.8*noise2(v2(p[0]*.13,q*3.),159))      # 眼周继续向外散开的软褶
            typ=0.; a1=0.
            for n in range(s.ring.shape[0]):
                c=s.ring[n]; d=(p-v2(c[0],c[1])).norm()/c[2]
                if d<1.7: e=ti.exp(-((d-1.+.05*noise2(p*2.,160))/(.13+.07*noise2(p*.9,142)))**2)*c[3]*sat(.55+1.1*noise2(p*.55+c[0],141)); z+=.030*e-.03*ss(1.,.6,d); a1=ti.max(a1,e)
            for n in range(s.scr.shape[0]):
                c=s.scr[n]; a=v2(c[0],c[1]); b=v2(c[2],c[3])-a; L=b.norm(); u=(p-a).dot(b)/(L*L); lat=((p-a)[0]*b[1]-(p-a)[1]*b[0])/L-s.sb[n]*L*4.*u*(1-u); wd=ti.max(.035+.0010*r,px*.7)
                if u>0. and u<1.: e=ti.exp(-(lat/wd)**2)*ss(0.,.15,u)*ss(1.,.7,u)*sat(.045/px*1.6)*.7; a1=ti.max(a1,e); z-=.012*e
            for n in range(s.nb):
                c=s.bf[n]; o=p-v2(c[0],c[1]); d=o.norm()/c[2]
                if d<1.5:
                    an=ti.atan2(o[1],o[0])+c[3]; pl=ti.abs(ti.sin(an*3.)); rib=.5+.5*ti.cos(an*30.+2.*ti.sin(an*3.)); opn=.36+.05*ti.cos(an*6.); h=0.
                    if d<1.+.05*noise2(v2(an*2.,n),161): h=.62*c[2]*ti.pow(ti.max(1-d*d,0.),.55)*(1-.10*rib*ss(opn,opn+.2,d))*(1-.22*ti.exp(-(pl/.10)**2)*ss(.4,.6,d)); typ=1.
                    if d<opn: h=mix(.18*c[2],h,ss(opn-.09,opn,d)); typ=mix(2.,1.,ss(opn-.10,opn,d))
                    z=ti.max(z,0.*z)+h if h>0 else z-.10*ss(1.5,1.,d); a1=mix(a1,rib,sat(typ))
            e=ti.exp(ti.max(ti.min((z-zr)/k+70.,86.),-80.)); R.S[i,j]+=e; R.A[i,j]+=e*v4(a1,0.,typ,0.)
    @ti.kernel
    def irr(s):
        R=s.R; L=v3(-.74,.36,.56).normalized()
        for I in ti.grouped(R.Z): n=R.N[I]; R.t1[I]=sat((n.dot(L)+.28)/1.28)*(.10+.90*R.sh[I])
    @ti.kernel
    def shade(s,T:ti.f32,w:ti.f32,dr:ti.f32):
        R=s.R; L=v3(-.74,.36,.56).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; n=R.N[i,j]; r=p.norm(); far=ss(7.,24.,r); ty=A[2]; barn=sat(ty)*(1-ss(1.3,1.8,ty)*(1-ss(3.,3.6,ty))); hole=ss(1.4,1.9,ty)*(1-ss(2.2,3.,ty)); cir=ss(3.,3.7,ty)
            m1=fbm3(v3(p*.033+3.,1.),162,5,.58); m2=fbm3(v3(p*.12,2.),163,4,.6); fine=fbm2l(p*2.2,164,px*2.2,4,.65); dark=v3(.066,.083,.106)*(1+.34*m1+.24*m2+.10*fine); pale=v3(.175,.215,.250)*(1+.26*m2+.12*fine); m3=fbm3(v3(p*.019+7.,3.),149,6,.62); pt=ss(.02,.42,m3+.26*m2+.10*fine)*ss(12.,34.,r)*(.55+.45*ss(-.2,.3,m1)); al=mix(dark,pale,pt*.72); al+=v3(.10,.115,.125)*A[0]*(1-barn)*(1-hole)*(1-cir)*.62
            sp0=worley2(p*.50+.22*v2(noise2(p*2.3,145),noise2(p*2.3+5.,146)),165,1.); al+=v3(.09,.105,.115)*ss(.03+.10*(sp0[0][2]-.8),.0,sp0[0][0]-.02)*(1. if sp0[0][2]>.86 else 0.)*sat(1.8-px*9.)       # 零星的浅色小斑
            al=mix(al,v3(.40,.385,.345)*(.62+.45*A[0]+.25*m2),barn); al=mix(al,v3(.030,.022,.024),hole); al=mix(al,v3(.34,.215,.150),cir)
            ir=mix(R.t1[i,j],R.th[i,j],.38)*.98*v3(.94,1.,1.02)+(.120+.05*n[1])*R.ao[i,j]*v3(.72,1.,1.32); c=al*ir
            # 水膜：一股股往下流，月光在水脊上碎成亮点
            yl=s.line(p[0],T,dr); sd=yl-p[1]; wd=ti.max(.05+.012*ti.min(dr,30.),px*1.2); fl=v2(p[0]*.30+1.1*noise3(v3(p*.10,T*.22),166)+.35*noise3(v3(p*.31,T*.4),144),p[1]*.10+T*.55); rid=ridge2(fl,167,3,.5); wetn=ss(26.+dr*.4,2.,-sd)*.85+.15; film=ss(.42,.78,rid)*wetn; e1=.05; gx=(ridge2(fl+v2(e1,0.),167,3,.5)-rid)/e1; gy=(ridge2(fl+v2(0.,e1),167,3,.5)-rid)/e1
            nw=(n*v3(.75,.75,1.)+v3(-gx*.55,-gy*.13,0.)*.16*film+.07*v3(noise3(v3(p*1.3,T*.9),168),noise3(v3(p*1.3+7.,T*.9),169),0.)*wetn).normalized(); gl=ti.pow(ti.max(nw.dot(Hv),0.),190.)*3.4+ti.pow(ti.max(nw.dot(Hv),0.),30.)*.20; fr=.020+.50*ti.pow(1-nw[2],3.); wet=(gl*(.15+.85*R.sh[i,j])*v3(1.,.96,.88)+fr*v3(.10,.17,.28)+(ti.pow(ti.max(n.dot(Hv),0.),9.)*.062+ti.pow(ti.max(n.dot(Hv),0.),34.)*.10)*(.35+.65*wetn)*(.55+.9*sat(.4+noise3(v3(p*.045,T*.06),143)))*v3(.85,.96,1.06))*(.22+.78*sat(film+.25*wetn))*(1-.75*barn)*(1-hole)*(1-.6*cir); c=c*(1-.10*film)+wet
            # 水珠：挂在皮肤上，慢慢滑落；个别里面有发光的甲藻
            for lay in range(2):
                sc=1.55 if lay==0 else .55; q=p*sc+v2(0.,T*.05*(1+lay)); cc,dv=worley2(q,171+lay*5,.85); rr=(.055+.62*ti.max(cc[2]-.80,0.))*(1. if cc[2]>.80 else 0.)*sat(1.7-px*sc*7.)*ss(4.6,7.5,v2(p[0],p[1]*1.5).norm())*ss(.2,3.,dr+ti.max(p[1],0.)*.25)*sat(.45+1.3*noise2(p*.09,147)); d=dv.norm()
                if rr>0. and d<rr*1.9 and sd<0.:
                    u=-dv/rr; dd=u.norm(); ins=ss(1.,.86,dd); lens_=c*(1.18-.55*u.dot(v2(L[0],L[1])))+v3(.03,.045,.065)*ss(.55,1.,u.dot(v2(-L[0],-L[1]))*dd)*.9; hl=ti.exp(-(u-v2(-.42,.30)).norm_sqr()/.030)*1.9; id=ti.cast(cc[2]*9e4,ti.i32); fz=ti.floor(T*.9+rnd2(id,3,4)*9.); ph=T*.9+rnd2(id,3,4)*9.-fz; on=(1. if rnd2(id,ti.cast(fz,ti.i32),8)>.90 else 0.)*ti.exp(-ph*5.5)*(1-ti.exp(-ph*40.))
                    c=mix(c*mix(1.,.80,ss(1.9,1.,dd)),lens_+hl*.55*v3(1.,.97,.9)*(.15+.85*R.sh[i,j]),ins*(1-barn)*(1-cir)); c+=v3(.015,.26,.46)*on*(ti.exp(-dd*dd*5.)*1.5+.20*ti.exp(-dd*dd*.9))*(1-cir)
            # 眼睛：定稿画面贴回正中
            uu=p[0]/15.5+.5; vv=.5-p[1]/15.5*16./9.; em=1-ss(.66,1.03,v2((p[0]-.15)/5.9,(p[1]-.25)/(3.6 if p[1]>.25 else 2.85)).norm()+.05*noise2(p*.7,172)); fc=1.
            if uu>0 and uu<1 and vv>0 and vv<1: c=mix(c,tex2c(s.eye,uu,vv),em)
            # 水面以下：折射、吸收、散射
            if sd>-3.*wd:
                dep=ti.max(sd,0.)*.55; sc=v3(.0085,.021,.048)*(1+.55*fbm3(v3(p[0]*.10,p[1]*.045,T*.2),173,4)+.35*ridge3(v3(p*.12,T*.3),174,3))+v3(.006,.020,.040)*ti.exp(-dep*.5); under=c*ti.exp(-v3(1.05,.62,.42)*dep)*.92+sc*(1-ti.exp(-v3(.50,.42,.36)*dep)); b=ss(-wd*.4,wd*.4,sd); c=mix(c,under,b)
                eg=ti.exp(-((sd-wd*.3)/wd)**2)*(.35+.65*sat(.5+noise2(v2(p[0]*1.1,T*1.5),175))); c+=eg*v3(.10,.135,.17)*.75+ti.exp(-((sd-wd*.1)/(wd*.35))**2)*v3(.5,.52,.52)*ss(.30,.62,noise2(v2(p[0]*.8+3.,T*.9),176))*.45
                nw2=v3(noise3(v3(p*.35,T*.8),177),noise3(v3(p*.35+4.,T*.8),178),6.).normalized(); c+=b*ti.pow(ti.max(nw2.dot(Hv),0.),1500.)*.35
            q=p/w; R.C[i,j]=c*(1.03-.40*q.dot(q)*far)
    def frame(s,t,w):
        u=w*100; R=s.R; k=.030; zr=2.; T=t+5.; x=max(t,0.); dr=.9*x+1.05*x**2.05; R.begin(u); s.geo(T,dr,k,zr); P,Q=s.cirri(T,u)
        if P is not None: R.soft_caps(P,Q,k*.5,zr,.8,.8,0) if 0 else R.soft_caps(P,Q,k,zr,.8,.8,0)
        R.resolve(k,zr); R.normals(1.); R.shadow(-.899,.437,.68,min(9.,u*.12),.35,26); R.occlude(max(.10,2.2*u/1920),min(3.2,u*.08),5,1.1); s.irr(); R.th.copy_from(R.t1); R.blur(R.th,.16/u*R.W); s.shade(T,u,dr); im=R.out(); return (im+lens.blur(np.minimum(im,3.),.010*s.W)*.05).astype(np.float32)
make=Skin
