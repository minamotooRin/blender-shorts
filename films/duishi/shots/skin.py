"""皮肤与来客：从鲸眼退到半个头，画面单位厘米。鲸的皮肤、圆疤、眼睛与母子一段同一个模型、同一套着色（whales.py），藤壶见 barnacles.py；
开头与鲸眼一段的定稿画面严格对齐：海水从眼睑上退下去，露出光滑的皮肤，薄薄一层水继续往下流，水珠里的甲藻偶尔闪一下蓝光。"""
import numpy as np, taichi as ti, cv2
from shortkit import lumen, lens; from shortkit.stage import Shot, Ctx; from shortkit.tix import *; import whales
LOOK={'skin':[[0,{'ev':.55,'contrast':1.13,'sat':1.08}],[3.5,{'ev':.55,'contrast':1.15,'sat':1.}]]}
SIMS={'eye_decal':{'script':'sims/eye_decal.py','args':['{cache}/eye_decal.npz'],'makes':'eye_decal.npz','deps':['shots/s14_eye.py']},'whale_wake':{'script':'sims/whale_wake.py','args':['{cache}/whale_wake.npz'],'makes':'whale_wake.npz','deps':['shots/s16_whales.py','shots/humpback.py']}}
def eye_image(ctx): # 优先用整幅渲染的定稿鲸眼；其次用缓存的小图；都没有时把样张反算回线性光
    from shortkit import grade
    for p in sorted((ctx.film.dir/'out').glob('eye_*x*.exr'),key=lambda p:-p.stat().st_size): return grade.load(str(p))
    p=ctx.cache/'eye_decal.npz'
    if p.exists(): return np.load(p)['rgb'].astype(np.float32)
    a=cv2.imread(str(ctx.film.dir/'docs/stills/s14.jpg'))[...,::-1]/255.; x=np.logspace(-4,1.5,4000); c=.18*(x/.18)**1.13; v=np.clip(c*(2.51*c*.62+.03)*.62/(c*.62*(2.43*c*.62+.59)+.14),0,1)**(1/2.2); return (np.interp(a,v,x)/2**.9).astype(np.float32)
@ti.data_oriented
class Skin(Shot):
    def setup(s):
        lumen.init(); i=lumen.init; lumen.init=lambda *a:None      # 鲸的模块里不要再初始化一次显卡
        try: s.wh=whales.make(Ctx(s.ctx.film,s.W,s.H,s.ctx.fps,s.ctx.q),s.ctx.film.key['whales'])
        finally: lumen.init=i
        e=cv2.resize(eye_image(s.ctx),(1920,1080),interpolation=cv2.INTER_AREA if s.W<=1920 else cv2.INTER_CUBIC).astype(np.float32)*1.2746; s.eye=ti.Vector.field(3,ti.f32,(1080,1920)); s.eye.from_numpy(e); f=lambda:ti.Vector.field(3,ti.f32,(s.H,s.W)); s.b,s.o=f(),f(); s.lb=ti.field(ti.f32,(s.H,s.W))
        b=s.wh.frame(-s.shot['seconds'],.155); y,x=np.mgrid[0:s.H,0:s.W]; r=np.hypot((x/s.W-.5)*15.5/4.3,(y/s.W-.28125)*15.5/2.9); m=(r>1.05)&(y<s.H*.62); y,x=np.mgrid[0:1080,0:1920]; r=np.hypot((x/1920-.5)*15.5/4.3,(y/1920-.28125)*15.5/2.9); q=(r>1.05)&(y<670); g=np.median(e[q],0)/np.maximum(np.median(b[m],0),1e-4); s.tone=v3(*[float(np.clip(v,.4,2.5)) for v in g]); print('皮肤色调对齐',np.round(g,2),flush=True)
    @ti.func
    def line0(s,x): return mix(-1.15,-2.40,ti.exp(-((x-1.2)/2.7)**2))-.45*ss(4.5,8.5,x)-.10*ti.max(ti.abs(x)-8.,0.)**.8      # 定稿画面里的水线
    @ti.func
    def line(s,x,T,dr): k=sat(dr*.25); return s.line0(x)-dr+k*(1.1*noise2(v2(x*.10,T*.35),151)+.5*noise2(v2(x*.31,T*.7),152))*ti.min(1.+dr*.10,3.2)+.12*noise2(v2(x*.9,T*1.1),153)*(.3+k)
    @ti.func
    def film(s,p,T): # 一股股往下流的薄水
        q=v2(p[0]*.26+.9*noise3(v3(p*.09,T*.20),166)+.25*noise3(v3(p*.31,T*.4),144),p[1]*.075+T*.42); return ridge2(q,167,3,.5)
    @ti.kernel
    def over(s,w:ti.f32,T:ti.f32,dr:ti.f32,t:ti.f32,tone:v3,keep:ti.f32,fm:ti.f32,re:ti.f32):
        px=w/s.W; L=v3(-.74,.36,.56).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for y,x in s.o:
            p=v2((x+.5)*px-w/2,s.H*px/2-(y+.5)*px); b=s.b[y,x]; r=p.norm(); lit=sat(s.lb[y,x]/.16); lid=ss(1.02,.88,v2((p[0]-.10)/4.35,(p[1]-.12)/2.55).norm()); lm=b.sum()/3.; c=b*mix(v3(1.),tone,keep*(1-lid)*(1-ss(.18,.42,lm)))
            yl=s.line(p[0],T,dr); sd=yl-p[1]; y0=s.line0(p[0]); wd=ti.max(.05+.012*ti.min(dr,30.),px*1.2)
            # 流动的薄水：只在水脊上留下细碎的月光
            f0=s.film(p,T); e=.10; gx=(s.film(p+v2(e,0.),T)-f0)/e; gy=(s.film(p+v2(0.,e),T)-f0)/e; wet=ss(30.+dr*.5,2.,-sd)*.8+.2; n=v3(-gx*.16+.12*noise3(v3(p*.7,T*.8),168),-gy*.10+.12*noise3(v3(p*.7+7.,T*.8),169),1.).normalized(); m=ss(.62,.90,f0)*wet*(1-lid)*sat(.35+1.3*noise2(p*.11+v2(0.,T*.05),148)); H=ti.max((n+v3(-.36,.18,0.)*(.45+.4*lit)).normalized().dot(Hv),0.); c=c*(1-.10*m)+(ti.pow(H,320.)*.62+ti.pow(H,30.)*.035)*m*(.10+.90*lit)*v3(1.,.97,.90)*ss(260.,60.,w)
            # 水珠：挂在皮肤上慢慢滑落；个别里面有发光的甲藻
            for lay in range(2):
                sc=1.25 if lay==0 else .50; q=p*sc+v2(0.,T*.045*(1+lay)); cc,dv=worley2(q,171+lay*5,.85); rr=(.05+.62*ti.max(cc[2]-.84,0.))*(1. if cc[2]>.84 else 0.)*sat(1.7-px*sc*7.)*ss(5.0,8.0,v2(p[0],p[1]*1.5).norm())*ss(.2,3.,dr+ti.max(p[1],0.)*.25)*sat(.35+1.4*noise2(p*.09,147)); d=dv.norm()
                if rr>0. and d<rr*2.2 and sd<0.:
                    u=-dv/rr; dd=u.norm(); ins=ss(1.,.84,dd); body=c*(1.10-.42*u.dot(v2(L[0],L[1])))+v3(.05,.075,.105)*ss(.55,1.,dd)*sat(u.dot(v2(-L[0],-L[1]))+.2)*lit; hl=ti.exp(-(u-v2(-.42,.30)).norm_sqr()/.020)*1.5; id=ti.cast(cc[2]*9e4,ti.i32); a=T*.55+rnd2(id,3,4)*9.; fz=ti.floor(a); ph=a-fz; on=(1. if rnd2(id,ti.cast(fz,ti.i32),8)>.86 else 0.)*ti.exp(-ph*4.5)*(1-ti.exp(-ph*40.))
                    c=mix(c*mix(1.,.84,ss(1.8,1.,dd)*lit),body+hl*(.10+.9*lit)*v3(1.,.97,.9)*.8,ins); c+=v3(.015,.24,.42)*on*(ti.exp(-dd*dd*5.)*1.3+.16*ti.exp(-dd*dd*.8))
            # 定稿画面：起初占满全幅，边缘向眼睑收拢；水线以下的部分随海水一起退走
            uu=p[0]/15.5+.5; vv=.5-p[1]/15.5*16./9.; E=v3(0.); me=0.
            if uu>0. and uu<1. and vv>0. and vv<1.: E=tex2c(s.eye,uu,vv); me=ss(0.,fm,ti.min(7.75-ti.abs(p[0]),4.36-ti.abs(p[1])))*(1-ss(re*.60,re,v2(p[0]/7.75,p[1]/4.36).norm()+.10*noise2(p*.5,172)*keep))
            dry=ss(-wd*.3,-wd*1.6,sd); me1=me*(1-dry*ss(.35,-.15,p[1]-y0)); c=mix(c,E,me1)
            if sd>-3.*wd: # 水面以下：折射、吸收、散射
                dep=ti.max(sd,0.)*.55; sc=v3(.0085,.021,.048)*(1+.55*fbm3(v3(p[0]*.10,p[1]*.045,T*.2),173,4)+.35*ridge3(v3(p*.12,T*.3),174,3))+v3(.006,.020,.040)*ti.exp(-dep*.5); cu=c/(1+2.6*ti.max(c.sum()/3.-.10,0.)); und=(cu*ti.exp(-v3(1.05,.62,.42)*dep)*.92+sc*1.2746*(1-ti.exp(-v3(.50,.42,.36)*dep))); k=ss(-wd*.4,wd*.4,sd)*(1-me1); c=mix(c,und,k)
                a=sat(dr*2.); eg=ti.exp(-((sd-wd*.3)/wd)**2)*(.35+.65*sat(.5+noise2(v2(p[0]*1.1,T*1.5),175))); c+=a*(eg*v3(.10,.135,.17)*.6+ti.exp(-((sd-wd*.1)/(wd*.35))**2)*v3(.5,.52,.52)*ss(.30,.62,noise2(v2(p[0]*.8+3.,T*.9),176))*.40)
            s.o[y,x]=c
    def frame(s,t,w):
        x=max(t,0.); u=w*100; b=s.wh.frame(t-s.shot['seconds'],w)
        if t>5.5: k=float(1-lens.sm(5.5,6.6,t))
        else: k=1.
        if k<=0: return b.astype(np.float32)
        dr=.9*x+1.05*x**2.05; s.b.from_numpy(b.astype(np.float32)); s.lb.from_numpy(lens.blur(b.mean(-1).astype(np.float32),2.2/u*s.W)); re=float(2.6+(.62-2.6)*lens.sm(-.1,2.3,t)); s.over(u,t+5.,dr,t,s.tone,float(1-lens.sm(.3,3.6,t)),float(.02+3.*lens.sm(-.05,1.,t)),re); o=s.o.to_numpy(); return (b*(1-k)+o*k).astype(np.float32)
make=Skin
