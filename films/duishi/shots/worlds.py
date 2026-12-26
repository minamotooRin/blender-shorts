"""太阳系各天体的具体着色，基类见 globes.py。每次曝光各自给足，颜色和相位有依据；程序生成的部分是云、光环细节和太阳表面。"""
import numpy as np, taichi as ti
from shortkit.tix import *; from globes import *; from rnoise import *
@ti.func
def rotz(p,a): c,s=ti.cos(a),ti.sin(a); return v3(c*p[0]-s*p[1],s*p[0]+c*p[1],p[2])
@ti.data_oriented
class Mars(Rock): # 薄大气在逆光里发蓝，尘埃使日侧偏橙；峡谷和洼地里有晨雾
    @ti.func
    def alb(s,la,lo,f): m=s.map.get(la,lo,f); m=m*m; g=m.dot(v3(.3,.55,.15)); return ti.max(m*1.12-.02,.004)*(1+.0*g)
    @ti.func
    def shade(s,X,Y,px,T):
        o,c,N,la,lo,D=s.surf(X,Y,px,T); L=s.L[None]; r=ti.sqrt(X*X+Y*Y); mu=N.dot(L); hz=.0; q=v3(0.,0.,0.)
        if D>0:
            f=px/ti.max(N[2],.12); h=s.dem.get(la,lo,f*2)[0]; hs=s.dem.get(la,lo,.05)[0]; low=ss(.00035,.0011,hs-h); p=N*60.; n=fbm3l(p+v3(T*.02,0.,T*.01),11,f*60,7,.55); dawn=ss(-.02,.05,mu)*(1-ss(.18,.42,mu)); fog=sat(low*(.9+.7*n))*dawn
            cir=sat(fbm3l(v3(N[0]*9,N[1]*22,N[2]*9)+v3(0,0,T*.004),23,f*20,6,.58)*1.3-.12)*ss(.0,.10,mu)*.55; k=sat(fog*.85+cir*.45); o=mix(o,v3(.80,.80,.84)*ti.pow(ti.max(mu,0.)+.02,.62)*1.9,k*c)
            a=1/(ti.max(N[2],0.)+.045); tr=1-ti.exp(-.020*a); lit=ss(-.13,.10,mu); fw=ti.pow(sat(1-ti.max(N[2],0.)),2.5); tint=mix(v3(.95,.66,.42),v3(.55,.72,1.05),ss(.16,-.03,mu)); o=o*(1-.6*tr)+tint*tr*lit*(.65+1.3*fw)*c
        else:
            n=v3(X,Y,0.)/r; mu=n.dot(L); h=(r-1)*3389.5; d=ti.exp(-h/11.)+.16*ti.exp(-ti.abs(h-42-6*noise3(n*7.,3))/5.); q=v3(.50,.70,1.10)*d*ss(-.16,.12,mu)*1.05
        return o+q*(1-c),c
@ti.data_oriented
class Venus(Globe): # 硫酸云：奶白，带缓慢的 Y 形卷纹；晨昏线柔和
    @ti.func
    def tone(s,N,px,T):
        z=N.dot(s.P[None]); x=N.dot(s.A[None]); y=N.dot(s.B[None]); la=ti.asin(ti.min(ti.max(z,-1.),1.)); lo=ti.atan2(y,x); sh=.10*ti.abs(la)**1.4*2.2; c=ti.cos(la); w=lo+sh+T*.010*(1-.35*z*z); p=v3(c*ti.cos(w),c*ti.sin(w),z*2.6)
        q=v3(noise3(p*1.7,5),noise3(p*1.7+3.3,6),noise3(p*1.7+7.1,7)); q2=v3(noise3(p*5+q*1.6,8),noise3(p*5+q*1.6+4.,9),0.); g=fbm3l(p*2.1+q*.85+q2*.16+v3(0,0,T*.004),12,px*3.,9,.60); e=ridge3(p*3.2+q*1.3+q2*.2,31,5,.55); return g+.30*(e-.45)
    @ti.func
    def shade(s,X,Y,px,T):
        D,p=hit(X,Y,s.P[None],0.); o=v3(0.,0.,0.); c=0.; r=ti.sqrt(X*X+Y*Y); L=s.L[None]
        if D>-px*2:
            if D<0: p=v3(X,Y,0.).normalized()
            N=p.normalized(); e=ti.max(px*1.5,.0016); t=s.tone(N,px,T); tx=s.tone((N+v3(e,0,0)).normalized(),px,T); ty=s.tone((N+v3(0,e,0)).normalized(),px,T); g=v3((tx-t)/e,(ty-t)/e,0.)*.0019; n=(N-g).normalized(); mu=n.dot(L); m=ss(-.10,.42,mu)*ti.pow(ti.max(mu*.92+.08,.0),.85); band=1+.13*t; a=mix(v3(1.0,.84,.60),v3(1.0,.95,.82),sat(.56+.62*t))*band; warm=mix(v3(1.08,.72,.42),v3(1.,1.,1.),ss(-.05,.32,mu)); lim=1-.22*ti.pow(1-ti.max(N[2],0.),3.); o=a*warm*m*.74*lim; c=limb_soft(D,px); o*=c
        n=v3(X,Y,0.)/ti.max(r,1e-4); h=(r-1)*6052; q=v3(1.,.90,.74)*ti.exp(-ti.max(h,0.)/16.)*ss(-.20,.25,n.dot(L))*.30; return o+q*(1-c),c
@ti.data_oriented
class Jupiter(Globe): # 日侧一弯金色晨光；夜侧由木卫一的月光照亮，云下有闪电，两极有极光
    NF=40
    def __init__(s,W,H,map,ss=2): super().__init__(W,H,ss); s.flat=.065; s.map=map; s.fv=ti.Vector.field(4,ti.f32,s.NF); s.fs=ti.field(ti.f32,s.NF); s.nf=0; s.ev=np.zeros((0,6))
    def storms(s,cues,T0,T1,seed=5):
        """云下闪电：每次是一小簇放电，几处先后亮起，单个光斑宽两三百到八百公里。cues: [(秒, 纬度, 经度, 大小)]，与配乐对拍；其余的弱闪随机散在带里，避开对拍时刻"""
        r=np.random.default_rng(seed); o=[]
        def burst(t,la,lo,n,amp,spread,z=1.):
            x=y=0.; g=r.normal(0,.5); d=0.
            for i in range(n):
                a=amp*(1. if i==0 else r.uniform(.35,.95)); o.append((t+d,la+y,lo+x/np.cos(la),a,r.uniform(.0030,.0052)*(1.25 if i==0 else 1.)*z,r.uniform(.045,.075))); 
                if r.random()<.45: o.append((t+d+r.uniform(.09,.16),la+y,lo+x/np.cos(la),a*.6,o[-1][4],.05))   # 同一处的回击
                d+=r.uniform(.035,.11); h=g+r.normal(0,.7); q=r.uniform(.5,1.3)*spread; x+=q*np.cos(h)*r.choice([1,1,-1]); y+=q*np.sin(h)*.55
        for t,la,lo,z in cues: burst(t,la,lo,9,1.,.020*z,z)
        t=T0
        while t<T1:
            t+=r.exponential(.30)+.05
            if min([abs(t-c[0]-.1) for c in cues]+[9])<.45: continue
            burst(t,np.radians(r.choice([-52,-41,-31,-15,13,30,41,47,52,58])+r.normal(0,2.)),r.uniform(0,6.283),r.integers(1,4),r.uniform(.12,.42),.012)
        s.ev=np.array(sorted(o))
    def draw(s,q,R,T=0.,rmax=1.4):
        e=s.ev; k=(T>=e[:,0]-1e-4)&(T<e[:,0]+.45); e=e[k]; d=np.maximum(T-e[:,0],0); I=e[:,3]*(np.exp(-d/e[:,5])+.10*np.exp(-d/.16)); m=np.argsort(-I)[:s.NF]; e=e[m]; v=np.zeros((s.NF,4),np.float32); z=np.zeros(s.NF,np.float32); n=len(m); v[:n]=np.stack([np.cos(e[:,1])*np.cos(e[:,2]),np.cos(e[:,1])*np.sin(e[:,2]),np.sin(e[:,1]),I[m]],1); z[:n]=e[:,4]; s.fv.from_numpy(v); s.fs.from_numpy(z); return super().draw(q,R,T,rmax)
    @ti.func
    def shade(s,X,Y,px,T):
        P=s.P[None]; D,p=hit(X,Y,P,s.flat); o=v3(0.,0.,0.); c=0.; L=s.L[None]; F=s.F[None]; N=normal(p,P,s.flat); d=p.normalized()
        if D>-px*2:
            la,lo=lonlat(p,s.A[None],s.B[None],P); f=px/ti.max(N[2],.12); a=s.map.get(la,lo,f); a=a*a; u=v3(ti.cos(la)*ti.cos(lo),ti.cos(la)*ti.sin(lo),ti.sin(la)); dt=fbm3l(v3(u[0]*38,u[1]*38,u[2]*120),61,f*90,6,.6); a*=1+.11*dt*(1-ss(1.1,1.4,ti.abs(la)))
            mu=N.dot(L); day=ss(-.035,.10,mu)*ti.pow(ti.max(mu,0.)+.012,.72); warm=mix(v3(1.35,.70,.36),v3(1.12,1.02,.90),ss(.02,.38,mu)); o=a*warm*day*3.4
            mf=ti.max(N.dot(F),0.); lim=ti.pow(ti.max(N[2],0.),.42); o+=a*v3(.62,.74,1.)*(ti.pow(mf,.85)*.92+.10)*lim*.36   # 木卫一的月光
            nt=1-ss(-.25,-.05,mu); fl=0.; hz=0.
            if nt>0: # 闪电在云层深处，隔着十几公里厚的云透上来：光斑被云的厚薄打碎，外面一圈极淡的散射
                for i in range(s.NF):
                    w=s.fv[i]
                    if w[3]>1e-3:
                        g=u-v3(w[0],w[1],w[2]); r2=g.dot(g); z=s.fs[i]
                        if r2<.004: fl+=w[3]*ti.exp(-r2/(z*z+px*px*.4))*z*z/(z*z+px*px*.4); hz+=w[3]*ti.exp(-ti.sqrt(r2)/(z*2.6))
                if fl+hz>1e-4: tx=sat(.55+1.5*fbm3l(v3(u[0]*210,u[1]*210,u[2]*330),87,f*300,4,.6)); tx=.18+1.5*tx*tx; o+=v3(.70,.85,1.15)*nt*(fl*1.15*tx+hz*.17*tx*(.5+2.2*(a[0]+a[1])))
            for sg in ti.static((1.,-1.)):
                m=(P*sg+(s.A[None]*.16+s.B[None]*.06)).normalized(); q=ti.acos(sat(d.dot(m))); az=ti.atan2(d.dot(s.B[None]),d.dot(s.A[None])); th=.235+.018*noise2(v2(az*2.,T*.25),4); cur=ti.exp(-((q-th)/.016)**2)*(.10+1.9*ti.pow(ridge2(v2(az*5.+T*.10,q*24.),14,4,.6),2.2))+.20*ti.exp(-((q-.15)/.07)**2)*sat(fbm3(d*22.+v3(0.,0.,T*.3),19,4,.6)+.25); o+=v3(.60,.50,.95)*cur*.15*(1-ss(-.05,.2,mu))
            c=limb_soft(D,px); o*=c
        r=ti.sqrt(X*X+Y*Y)/ti.sqrt(1-.12*(v3(X,Y,0).normalized().dot(P))**2); n=v3(X,Y,0.).normalized(); m2=n.dot(L); g=ti.exp(-ti.max(r-1,0.)/.0042); o+=(v3(1.25,.74,.40)*ss(-.42,.12,m2)*1.5+v3(.25,.36,.55)*.10)*g*(1-c); return o,c
@ti.data_oriented
class Saturn(Globe): # 环面：太阳在另一侧，光从背后透来；环影落在北半球
    R0,R1=1.10,2.36
    def __init__(s,W,H,ss=2):
        super().__init__(W,H,ss); s.flat=.098; n=16384; s.nr=n; t=s.table(n); L=[t]
        for _ in range(11): L.append((L[-1][::2]+L[-1][1::2])/2)
        s.lv=len(L); s.t=ti.field(ti.f32,sum(len(x) for x in L)); s.t.from_numpy(np.concatenate(L)); o=np.cumsum([0]+[len(x) for x in L[:-1]]); s.oo=ti.field(ti.i32,s.lv); s.oo.from_numpy(o.astype(np.int32)); s.fade=ti.field(ti.f32,()); s.gain=ti.field(ti.f32,()); s.gain[None]=1.
    def table(s,n):
        k=(s.R0+(np.arange(n)+.5)/n*(s.R1-s.R0))*60268; r=np.random.default_rng(3); sm=lambda a,b,x:np.clip((x-a)/(b-a),0,1)**2*(3-2*np.clip((x-a)/(b-a),0,1))
        def ns(wl,seed): q=np.random.default_rng(seed); m=int((k[-1]-k[0])/wl)+4; return np.interp(k,np.linspace(k[0]-wl,k[-1]+wl,m),q.uniform(-1,1,m))
        seg=lambda a,b,e=45.:np.clip((k-a)/e+.5,0,1)*np.clip((b-k)/e+.5,0,1); f=ns(2600,1)*.45+ns(900,2)*.35+ns(310,3)*.28+ns(110,4)*.20+ns(40,5)*.14
        o=seg(66900,74658)*.003+seg(74658,91975)*(.075+.045*ns(700,6)+.03*ns(180,7)+.10*sm(86000,91900,k)+.16*np.maximum(ns(1400,8)-.45,0)*2)
        o+=seg(91975,117570)*np.maximum(.95+.35*f+.95*sm(98500,100500,k)*(1+.45*f)+1.3*sm(104000,106500,k)*(1-.35*sm(110500,114000,k))*(1+.35*f)+.5*ns(520,9)*sm(92000,99000,k)*(1-sm(99000,104500,k)),.25)
        o+=seg(117930,122060)*(.075+.05*ns(420,10)+.05*sm(120000,121800,k)); w=sum(np.exp(-((k-c)/600.)**2)*np.cos((k-c)*np.abs(k-c)/2.2e4)*.22 for c in (123400,125900,128900,130900,132300,134200,135600)); o+=seg(122060,136770)*np.maximum(.50+.10*ns(1500,11)+.07*ns(260,12)+.05*ns(70,13)+w*.6+.22*np.exp(-(k-122060)/900.),.05)*(1-seg(133426,133752,20))*(1-seg(136485,136527,10)); o+=np.exp(-((k-140220)/45.)**2)*.10; return np.maximum(o,0).astype(np.float32)
    @ti.func
    def tau(s,r,foot): # foot: 径向像素大小
        x=(r-s.R0)/(s.R1-s.R0); o=0.
        if x>0 and x<1:
            l=ti.min(ti.max(ti.log(ti.max(foot*s.nr/(s.R1-s.R0),1e-6))*1.4427,0.),s.lv-1.001); i=ti.cast(l,ti.i32); f=l-i
            for d in ti.static(range(2)):
                j=ti.min(i+d,s.lv-1); n=s.nr>>j; q=x*n-.5; a=ti.cast(ti.floor(q),ti.i32); g=q-a; o+=(s.t[s.oo[j]+ti.max(a,0)]*(1-g)+s.t[s.oo[j]+ti.min(a+1,n-1)]*g)*(f if d else 1-f)
        return o
    @ti.func
    def fine(s,r,az,foot): # 放大时的更细结构：自引力尾迹与窄环
        n=0.; f=1.
        for o in range(7):
            w=sat(1.5-foot*900.*f*2.5)
            if w<=0: break
            n+=w*noise2(v2(r*900.*f,az*3.),51+o)*.8; f*=2.6
        return n
    @ti.func
    def streak(s,r,foot): # B 环反照率的细纹：宽窄不一，几百到几千公里
        n=0.; w=0.
        for o in range(5): f=26.*2.35**o; k=sat(1.6-foot*f*2.2); n+=k*.62**o*noise2(v2(r*f,3.),71+o); w+=.62**o
        return n/w*2.1
    @ti.func
    def ring(s,X,Y,px):
        P=s.P[None]; L=s.L[None]; z=-(X*P[0]+Y*P[1])/P[2]; Q=v3(X,Y,z); r=Q.norm(); a=ti.abs(P.dot(L)); b=ti.abs(P[2]); al=0.; I=0.; S=0.
        if r>s.R0 and r<s.R1:
            e=Q/r; fr=px*ti.sqrt(1+(e[2]/ti.max(ti.sqrt(1-e[2]*e[2]),.05))**2*.0+((e[0]*P[0]+e[1]*P[1])/b)**2+1e-6)*1.; t=s.tau(r,fr)*(1+.30*s.fine(r,ti.atan2(e.dot(s.B[None]),e.dot(s.A[None])),fr)*s.fade[None]); t=ti.max(t,0.); d=1.
            # 太阳在环面另一侧：A 环、C 环和卡西尼缝靠透射发亮，稠密的 B 环几乎不透光，靠土星亮面的反照和极少量多次散射显出细纹
            if P.dot(L)*P[2]>0: I=.55*a/(a+b)*(1-ti.exp(-t*(1/a+1/b)))
            else: I=1.04*a/ti.max(b-a,.02)*(ti.exp(-t/b)-ti.exp(-t/a))+.030*(1-ti.exp(-t/b))*ti.exp(-t*.55)
            Lp=(L-P*P.dot(L)).normalized(); ph=e.dot(Lp); G=.085*(1.75/r)**2.2*(.40+.60*ss(-.75,.75,ph)); gr=(1-ti.exp(-1.6*t/b))*(.50+.50*sat((t-.35)/1.7))*(1+.55*s.streak(r,fr)); S=G*gr
            k=1/(1-s.flat)**2-1; A=1+k*L.dot(P)**2; B=2*(Q.dot(L)+k*Q.dot(P)*L.dot(P)); C_=Q.dot(Q)-1; 
            if B<0: q2=ti.sqrt(ti.max(1+C_-B*B/(4*A),0.)); d=ss(.925,1.05,q2)      # 到影子圆柱轴线的距离；边缘留出柔和的半影
            al=1-ti.exp(-t/b); I=ti.max(I,0.)*mix(.15,1.,d)
        return z,al,I,r,S
    @ti.func
    def shade(s,X,Y,px,T):
        P=s.P[None]; L=s.L[None]; D,p=hit(X,Y,P,s.flat); o=v3(0.,0.,0.); c=0.; zg=-9.
        if D>-px*2:
            N=normal(p,P,s.flat); la,lo=lonlat(p,s.A[None],s.B[None],P); f=px/ti.max(N[2],.12); y=la+.010*noise2(v2(lo*5.,la*30.),3)+.004*noise2(v2(lo*17.,la*90.),4); b=.5+.30*noise2(v2(.3,y*9.),21)+.20*noise2(v2(.3,y*24.),22)+.10*noise2(v2(.7,y*62.),23)+.05*noise2(v2(lo*3.,y*140.),24); hexa=ti.exp(-((la-1.36-.012*ti.cos(6*lo))/.02)**2); a=mix(v3(.74,.50,.25),v3(1.02,.84,.55),sat(.5+(b-.5)*1.45)); a=mix(a,v3(.70,.72,.66),ss(1.05,1.45,la)*.45); a*=1-.18*hexa
            mu=N.dot(L); t=-(p.dot(P))/L.dot(P); sh=1.
            if t>0: q=p+L*t; sh=ti.exp(-s.tau(q.norm(),f*1.5)/ti.abs(L.dot(P)))
            m=ss(-.03,.10,mu)*ti.pow(ti.max(mu,0.),.80)*(.030+.970*sh); warm=mix(v3(1.15,.80,.52),v3(1.,1.,1.),ss(0.,.3,mu)); o=a*warm*m*.92*(1-.25*ti.pow(1-ti.max(N[2],0.),3.))+a*.010; c=limb_soft(D,px); o*=c; zg=p[2]
        z,al,I,r,S=s.ring(X,Y,px); g=s.gain[None]; rc=(mix(v3(.86,.80,.70),v3(1.06,.965,.845),ss(1.5,1.62,r))*I*(1+.22*ti.cast(r>1.95,ti.f32)*s.streak(r*1.31+4.,px*2.7))+v3(1.16,.88,.60)*S)*g*.80
        if z>zg or c<.5: o=o*(1-al)+rc; c=1-(1-c)*(1-al)
        elif c<1: o+=rc*(1-c)*.5
        return o,c
@ti.data_oriented
class Ices(Globe): # 天王星与海王星：kind 0/1
    def __init__(s,W,H,kind,ss=2): super().__init__(W,H,ss); s.kind=kind; s.flat=(.023,.017)[kind]
    @ti.func
    def shade(s,X,Y,px,T):
        P=s.P[None]; L=s.L[None]; D,p=hit(X,Y,P,s.flat); o=v3(0.,0.,0.); c=0.; zg=-9.
        if D>-px*2:
            N=normal(p,P,s.flat); la,lo=lonlat(p,s.A[None],s.B[None],P); mu=N.dot(L); f=px/ti.max(N[2],.12); m=ss(-.05,.14,mu)*ti.pow(ti.max(mu,0.),.82); lim=1-.42*ti.pow(1-ti.max(N[2],0.),2.4); y=la+.006*noise2(v2(lo*4.,la*20.),3); a=v3(0.,0.,0.)
            if ti.static(s.kind==0):
                b=.5*noise2(v2(.2,y*7.),31)+.3*noise2(v2(.6,y*19.),32)+.12*noise2(v2(.1,y*47.),33); cap=ss(.62,1.05,la)*(1-.25*ss(1.32,1.5,la)); a=mix(v3(.36,.72,.78),v3(.72,.92,.92),sat(.22+.55*cap+.28*b)); w=lo+T*.004; st=ss(.28,.95,fbm3l(v3(ti.cos(la)*ti.cos(w)*3.2,ti.cos(la)*ti.sin(w)*3.2,ti.sin(la)*26.),41,f*18.,8,.62)+.12)*ti.exp(-((la-.72)/.10)**2); a+=v3(.8,.85,.85)*st*.30
            else:
                b=.5*noise2(v2(.2,y*6.),36)+.35*noise2(v2(.6,y*16.),37)+.15*noise2(v2(.1,y*40.),38); a=mix(v3(.075,.19,.52),v3(.16,.36,.76),sat(.5+.65*b)); sp=v2((lo-.35-T*.003)/.24,(la+.36)/.10); e=sp.dot(sp); a*=1-.48*ti.exp(-e**1.5); w=lo+T*.006; u=v3(ti.cos(la)*ti.cos(w),ti.cos(la)*ti.sin(w),ti.sin(la)); q=v3(noise3(u*6.,43),noise3(u*6.+4.,44),0.)*.10
                st=ss(.10,1.0,fbm3l(v3(u[0]*4.+q[0]*6,u[1]*4.+q[1]*6,u[2]*30.),45,f*16.,9,.64)*1.15+.22)*(ti.exp(-((la+.52)/.10)**2)*sat(noise3(u*3.1,47)*2.2+.15)+.8*ti.exp(-((la-.45)/.09)**2)*sat(noise3(u*2.7+9.,48)*2.4-.1)+ti.exp(-((la+.24)/.035)**2)*ti.exp(-(sp[0]/1.3)**2)*1.1); a+=v3(.95,.98,1.0)*st*.85
            o=a*m*(1.12+.10*s.kind)*lim*mix(v3(.9,.8,.75),v3(1.,1.,1.),ss(0.,.3,mu)); c=limb_soft(D,px); o*=c; zg=p[2]
        r0=ti.sqrt(X*X+Y*Y); n=v3(X,Y,0.)/ti.max(r0,1e-4); g=ti.exp(-ti.max(r0/ti.sqrt(1-2*s.flat*n.dot(P)**2)-1,0.)/.006)*ss(-.15,.3,n.dot(L))*.30*(1-c); o+=(v3(.55,.85,.95) if ti.static(s.kind==0) else v3(.25,.45,1.))*g
        z=-(X*P[0]+Y*P[1])/P[2]; r=v3(X,Y,z).norm()
        if z>zg:
            I=0.
            if ti.static(s.kind==0):
                for R_,w_,b_ in ti.static(((2.006,.0024,.55),(1.863,.0008,.20),(1.834,.0008,.22),(1.786,.0010,.24),(1.750,.0010,.24),(1.652,.0007,.13),(1.60,.0007,.10))): e=ti.max(w_,px*1.5); I+=b_*w_/e*ti.exp(-((r-R_)/e)**2)*2.2
            else:
                for R_,w_,b_ in ti.static(((2.541,.0012,.10),(2.148,.0010,.07))): e=ti.max(w_,px*.8); I+=b_*w_/e*ti.exp(-((r-R_)/e)**2)*2.2
            o+=v3(.62,.68,.72)*I*.55
        return o,c
@ti.data_oriented
class Sun(Globe): # 米粒组织、黑子、临边昏暗；边缘外是色球针状体、日珥和日冕
    @ti.func
    def shade(s,X,Y,px,T):
        r=ti.sqrt(X*X+Y*Y); o=v3(0.,0.,0.); c=0.; az=ti.atan2(Y,X)
        if r<1+px*2:
            z=ti.sqrt(ti.max(1-r*r,0.)); N=v3(X,Y,z); f=px/ti.max(z,.16); g=0.; mu=z
            for k in ti.static(range(2)): # 米粒：亮胞、暗沟；镜头退远后小的一级淡出，由大一级的成团起伏接替
                G=(250.,78.)[k]; vis=sat(1.45-f*G*1.9)
                if vis>0.: q=N*G; q+=v3(noise3(q*.35+v3(0,0,T*.5),5+k),noise3(q*.35+v3(9,0,T*.5),6+k),noise3(q*.35+v3(0,9,T*.5),7+k))*.9; w=worley3(q+v3(0,0,T*.35),17+k,.95); ed=ss(.0,.40,w[1]-w[0]); g+=(ed*.52-.38+.17*(w[2]-.5)-.13*w[0]+.07*noise3(q*3.3+v3(0,0,T),8+k))*vis*(.80,.24)[k]
            nt=ridge3(N*15.+v3(0,0,T*.02),18,5,.55); sg=noise3(N*48.+v3(0,0,T*.08),9)*.022+fbm3(N*12.,10,3,.5)*.040; sp=0.; pen=0.; act=0.; cov=0.
            for k in ti.static(range(6)):
                d=v3(*((-.30,.34,.89),(-.215,.365,.905),(.42,-.28,.86),(.505,-.245,.828),(.12,.30,.947),(-.258,.310,.915))[k]).normalized(); s_=(.031,.017,.022,.011,.006,.007)[k]; q=(N-d)/s_; e0=ti.acos(sat(N.dot(d)))/s_
                act+=ti.exp(-(e0*s_/.085)**2)*(1.,.5,.8,.4,.25,.2)[k]
                if e0<2.2:
                    n1=noise3(q*.75+v3(k*3.,0,0),12); n2=noise3(q*1.9+v3(0,k*5.,0),13); e=e0*(1+.42*n1+.20*n2); a2=ti.atan2(q[1],q[0])+.42*noise3(q*.9+v3(7.,0,k*2.),15)+.10*(e-.6); m=(30.,18.,24.,13.,9.,9.)[k]; fd=v3(ti.cos(a2)*m,ti.sin(a2)*m,e*1.15-T*.10); fil=ridge3(fd,14+k,3,.62); fi2=noise3(v3(fd[0]*2.7,fd[1]*2.7,e*2.6-T*.2),24+k)
                    u=1-ss(.32,.46,e+.13*(fil-.5)+.10*n2); lb=ti.exp(-((q.dot(v3(.35,.94,0.))-.10+.16*n2)/.050)**2)*(k==0)*u; po=1-ss(.86,1.06,e+.26*(fil-.5)+.16*n2); us=(.10+.05*n1+.10*sat(noise3(q*7.,16)))*(1-lb)+.22*lb; ps=.60+.62*(fil-.5)*sat(1.3-f/s_*2.)+.10*fi2+.13*ss(.6,1.,e); t_=mix(ps,us,u); cov=ti.max(cov,po); sp=sp*(1-po)+t_*po
            pore=ss(.46,.60,fbm3(N*62.,40,3,.5))*ss(.30,.75,act)*(1-cov); I=1.05+g*(1-cov)+sg*(1-cov); I=mix(I,.42,pore*.85); I=I*(1-cov)+sp*cov
            fa=sat((ridge3(N*70.+v3(0,0,T*.1),19,4,.6)*1.7-.62)*(1.5*sat(act*1.6)+.42*ss(.45,.85,nt)*ss(.75,.25,ti.abs(N[1])))); lf=1-mu; I+=fa*(.05+1.15*lf*ss(.04,.30,mu))*(1-cov); ld=v3(1-.48*lf-.10*lf*lf,1-.70*lf-.10*lf*lf,1-.88*lf-.06*lf*lf)
            col=mix(mix(v3(.62,.12,.02),v3(1.16,.44,.09),ss(.05,.62,I)),mix(v3(1.30,.72,.30),v3(1.36,.95,.62),ss(.95,1.30,I)),ss(.52,1.0,I)); o=col*ti.pow(ti.max(I,0.),1.35)*ti.max(ld,.05)*.84; c=sat((1-r)/px+.5); o*=c
        if r>1-px*2:
            h=r-1; w=1-c; sp2=ridge2(v2(az*330.,h*70.-T*.35),27,3,.6); ch=ti.exp(-ti.max(h-.004*sp2,0.)/.0032)*(.55+.9*sp2); o+=v3(1.35,.36,.16)*ch*1.1*w; pr=0.
            for k in ti.static(range(4)):
                a0=(1.05,2.5,-.55,4.0)[k]; wd=(.085,.050,.060,.10)[k]; ht=(.115,.060,.085,.05)[k]; d=az-a0; d-=6.2831853*ti.floor(d/6.2831853+.5); q=v2(d/wd,h/ht)
                if ti.abs(q[0])<1.6 and q[1]<1.7:
                    n=v2(noise2(v2(q[0]*1.6+T*.05,q[1]*1.6-T*.10),33+k),noise2(v2(q[0]*1.6+5.,q[1]*1.6),43+k)); q+=n*.34; R_=ti.sqrt(q[0]*q[0]+q[1]*q[1]); arch=ti.exp(-((R_-.92)/.16)**2)+.45*ti.exp(-((R_-.62)/.10)**2); th=ridge2(v2(ti.atan2(q[1],q[0])*2.2,R_*8.-T*.25),53+k,5,.62)*.75+.35*noise2(v2(ti.atan2(q[1],q[0])*1.7,R_*3.),58+k); pr+=arch*ti.pow(sat(th*1.25),1.6)*.85*ss(-.05,.12,q[1]+.05)*(1-ss(1.2,1.6,R_))
            o+=v3(1.35,.42,.20)*pr*1.25*w; ca=v3(ti.cos(az),ti.sin(az),0.); b=1+.75*fbm3(ca*1.3+v3(0,0,3.+T*.01),61,3,.55); st=ridge3(ca*4.2+v3(0.,0.,ti.log(ti.max(h,1e-4)+.25)*.42-T*.03),63,5,.55); o+=v3(1.,.90,.78)*w*ti.max(b,.12)*(.30*ti.exp(-h/.13)+.10/(1+h*2.6)**2.6)*(.50+.95*st)
        return o,c
@ti.data_oriented
class Eject: # 日冕物质抛射：亮前沿、暗空腔、致密核心，按约 950 千米/秒真实比例扫过内太阳系；单位天文单位
    def __init__(s,W,H): s.W,s.H=W,H; s.im=ti.Vector.field(3,ti.f32,(H,W))
    @ti.kernel
    def _d(s,x0:ti.f32,y0:ti.f32,px:ti.f32,d:ti.f32):
        for y,x in s.im:
            p=v2((x+.5-x0)*px,(y0-y-.5)*px); r=ti.max(p.norm(),1e-4); az=ti.atan2(p[1],p[0]); a=az+.44; a-=6.2831853*ti.floor(a/6.2831853+.5); ca=v3(ti.cos(az),ti.sin(az),0.); st=.35+.65*ridge3(ca*2.6+v3(0.,0.,ti.log(r+.05)*1.1-d*.4),71,4,.5); o=v3(1.,.88,.74)*st*(.010*(r+.05)**-1.2)*ti.exp(-r/.5)
            if d>0:
                R=.55*d; w=1.02; g=ti.exp(-(a/w)**4*1.4); q=r/ti.max(R*(1-.10*a*a),1e-3); n=v2(noise3(ca*2.6+v3(0,0,q*3.),72),noise3(ca*2.6+v3(5.,0,q*3.),73)); u=q+.05*n[0]; fil=ridge3(ca*(7.+n[0]*.5)+v3(0.,0.,q*4.5+n[1]*.6),74,6,.6); front=ti.exp(-((u-1.)/(.030 if u>1 else .085))**2)*(.55+.75*fil); leg=ti.exp(-((ti.abs(a)-w*.62*ti.sqrt(sat(u)))/.10)**2)*sat(u*1.5)*(u<1)*(.3+.9*fil); core=ti.exp(-((u-.52-.06*ti.cos(a*2.))/.10)**2)*ti.exp(-(a/.42)**2)*fil*1.7; amp=.30/(R+.30)**1.15*ss(0.,.10,R)*ti.exp(-R/2.4); o+=(v3(.80,.90,1.10)*(front+leg*.7)+v3(1.05,.84,.72)*core*.8)*g*amp*.62
            s.im[y,x]=o
    def draw(s,x0,y0,px,d): s._d(x0,y0,px,d); return s.im.to_numpy()
@ti.data_oriented
class Boulders:
    """光环里的冰块，单位米。大小从几厘米到几米，按幂律分布，每一块都是松松粘在一起的霜雪堆；环厚约十米，前后分五层，只有靠前的一层合焦。
    太阳从环面另一侧斜照上来：向阳面亮，背阳的一侧靠雪里透过来的光（只透进去一二十厘米，所以小粒通体发亮、大块只亮一圈边）和土星的暖色反照托住。"""
    NS,NL,NC=5,6,16
    def __init__(s,W,H,ss=2): s.im=ti.Vector.field(4,ti.f32,(H,W)); s.hero=ti.Vector.field(4,ti.f32,s.NC)
    @ti.func
    def lump(s,w,sd,sp): # 十个大小不一的雪球粘成一块：返回 (高度, 剪影内的深度) 与法线；w 以半径为 1
        k=11.; S=0.; Z=0.; N=v3(0.,0.,0.); m=-9.
        for b in ti.static(range(10)):
            h=v3(rnd2(sd,b,1),rnd2(sd,b,2),rnd2(sd,b,3)); th=6.2831853*h[0]+sp; cz=h[1]*1.7-.85; q=ti.sqrt(1-cz*cz)*(.62-.30*h[2]) if b>0 else 0.; c=v3(q*ti.cos(th),cz*(.66-.26*h[2]),q*ti.sin(th)); R=(.20+.30*h[2]*h[2]) if b>0 else .58
            d=v2(w[0]-c[0],w[1]-c[1]); l=d.norm(); m=ti.max(m,R-l) if m<-8 else ti.log(ti.exp(12.*m)+ti.exp(12.*(R-l)))/12.; hz=ti.sqrt(ti.max(R*R-l*l,1e-4)); e=ti.exp(k*(c[2]+hz-1.)-26.*ti.max(l-R,0.)); S+=e; Z+=e*(c[2]+hz); N+=e*v3(d[0]/R,d[1]/R,hz/R)
        S=ti.max(S,1e-12); return Z/S,m,(N/S).normalized()
    @ti.kernel
    def _d(s,fw:ti.f32,T:ti.f32,L:v3,Sa:v3,haze:ti.f32):
        W,H=s.im.shape[1],s.im.shape[0]; px=fw/W
        for y,x in s.im:
            X=v2((x+.5-W/2)*px,(H/2-y-.5)*px); C=v3(0.,0.,0.); un=0.
            for l in range(s.NL): un+=1-ss(.8,2.4,9.*ti.pow(.5,l)*.16/px) # 已经小到看不清的那几级，合成一层均匀的亮度
            C+=haze*(un/s.NL)*v3(1.,.93,.83)*(1+.25*noise2(X/(fw*.07),87)+.18*noise2(X/(fw*.021),86))
            for sl in range(s.NS):
                z0=-4.5+9.*(sl+.5)/s.NS; coc=fw*.00055*ti.abs(z0-2.7)+px*.75; ba=0.; bz=-99.; bw=v2(0.,0.); br=1.; bs=0; bp=0.
                for l in range(s.NL):
                    cs=9.*ti.pow(.5,l); vis=ss(.8,2.4,cs*.16/px)
                    if vis<=0: continue
                    q=rot2(X,.6+l*1.3+sl*2.1)+v2(T*(.10+.05*sl)*(1.4-.15*l)+31.*sl,T*.03*l+17.*l); I=ti.floor(q/cs).cast(ti.i32)
                    for dd in range(9):
                        c=I+ti.Vector([dd%3-1,dd//3-1]); sd=ti.cast(hash2(c[0],c[1],sl*13+l*5+2)&ti.u32(0xfffff),ti.i32); g=rnd2(sd,7,1)
                        if g>.30-.012*l: continue
                        u=rnd2(sd,8,1); r=cs*(.075+.235*u*u*u)*(1.6-.6*vis)*ti.sqrt(vis); o=v2(rnd2(sd,9,1),rnd2(sd,9,2)); o+=.10*v2(ti.sin(T*(.5+g)+6.28*o[1]),ti.cos(T*(.6+u)+6.28*o[0])); w=rot2((q-(v2(c[0],c[1])+o)*cs)/r,-(.6+l*1.3+sl*2.1))
                        if w.dot(w)<(1.12+coc/r)**2:
                            sp=6.28*u+T*(g-.17)*.9; h_,m_,n_=s.lump(w,sd,sp); a=ss(-coc,coc,m_*r)*vis; zt=h_*r+z0+(g-.2)*3.
                            if a>.02 and (a*1.0+zt*.02*a>ba): ba=a+zt*.02*a; bw=w; br=r; bs=sd; bp=sp; bz=zt
                if sl==s.NS-1: # 靠前的一层里有一对冰块慢慢碰上，粘在一起，撞下几粒碎霜
                    for k in range(s.NC):
                        c=s.hero[k]; r=c[3]
                        if r<=0: continue
                        w=v2(X[0]-c[0],X[1]-c[1])/r
                        if w.dot(w)<(1.12+coc/r)**2:
                            sp=c[2]; h_,m_,n_=s.lump(w,9100+k,sp); a=ss(-coc,coc,m_*r)*ss(.6,2.,r/px); zt=h_*r+z0+3.
                            if a>.02 and a+zt*.02*a>ba: ba=a+zt*.02*a; bw=w; br=r; bs=9100+k; bp=sp; bz=zt
                if ba>0.:
                    h_,m_,n_=s.lump(bw,bs,bp); f0=ti.max(ti.min(br*4.2,5.2),1.8); lod=ti.max(coc,px)/br; P=v3(bw[0],bw[1],h_)+v3(rnd2(bs,3,3),rnd2(bs,4,3),0.)*31.; e=ti.max(.035,lod*.7)
                    gr=v3(0.,0.,0.); a_=1.; f=f0; v0=0.
                    for o in range(7): # 表面：厘米级的霜粒、蜂窝状小坑
                        k_=sat(1.6-lod*f*2.6)
                        if k_<=0: break
                        n0=noise3(P*f,40+o); gr+=a_*k_*v3(noise3((P+v3(e,0.,0.))*f,40+o)-n0,noise3((P+v3(0.,e,0.))*f,40+o)-n0,0.)/e; v0+=a_*k_*n0; a_*=.70; f*=2.15
                    N=(n_-v3(gr[0],gr[1],0.)*.100*(.25+.75*ss(.05,.6,n_[2]))).normalized(); al=ss(-coc,coc,(m_+.030*v0)*br)
                    nl=N.dot(L); ng=n_.dot(L); sh2=(X-v2(L[0],L[1])/ti.max(L[2],.2)*bz*1.0); sh=.16+.84*ss(-.34,.26,noise2(sh2/3.1,91)+.65*noise2(sh2/1.25,92)+.35*noise2(sh2/.5,93)*sat(1.5-px*4.)+.05*(sl-1.))
                    dif=ti.pow(sat((nl+.10)/1.10),1.15); tr=ti.exp(-2.*br*sat(-ng+.06)/.42); cre=.66+.34*ss(-.6,.4,v0+.5*(h_-.55)); tone=.80+.20*rnd2(bs,5,5); sat_=sat(.5+.5*N.dot(Sa))
                    c_=v3(1.05,.985,.90)*(dif*sh*cre)+v3(.90,.95,1.0)*(tr*(.09+.17*sh)*(1-dif)*(.7+.3*cre))+v3(1.20,.82,.50)*(.030*cre+.105*sat_*sat_*cre)+v3(.45,.62,.95)*(.020*cre)
                    c_*=tone*(.62+.10*sl); C=C*(1-al)+c_*al
                C*=1-.03*(s.NS-1-sl)
            s.im[y,x]=v4(C[0],C[1],C[2],1.)
    def draw(s,W,H,fw,T,L,P,haze=.17):
        h=np.zeros((s.NC,4),np.float32); A=np.array([-2.7,.55]); d=np.array([.93,.36]); d/=np.linalg.norm(d); rA,rB=2.35,1.45; t0=.42; gap=max(t0-T,0.)*1.5; h[0]=[*A,.4+.10*T,rA]; B=A+d*((rA+rB)*.80+gap); h[1]=[*B,2.2-.35*min(T,t0)-.05*T,rB]
        if T>t0: # 碎霜
            r=np.random.default_rng(4); c=A+d*rA*.86; n=np.array([-d[1],d[0]])
            for k in range(2,s.NC): v=n*r.choice([-1,1])*r.uniform(.5,2.2)+d*r.normal(0,.5); h[k]=[*(c+n*r.normal(0,.35)+v*(T-t0)),r.uniform(0,6)+3*T,r.uniform(.05,.17)]
        s.hero.from_numpy(h); u=lambda v:v3(*[float(q) for q in np.asarray(v,float)/np.linalg.norm(v)]); s._d(fw,T,u(L),u([-.75,-.25,-.10]),haze); a=s.im.to_numpy(); return a[...,:3],a[...,3]
@ti.data_oriented
class Arrokoth: # 两瓣贴在一起的雪人形小天体；半径单位 17 千米
    def __init__(s,W,H,ss=2): s.im=ti.Vector.field(4,ti.f32,(H,W)); s.ss=ss
    @ti.func
    def sdf(s,p,d):
        a=v3(p[0]+.42,p[1],p[2])/v3(.64,.60,.30); b=v3(p[0]-.58,p[1],p[2])/v3(.44,.42,.32); da=(a.norm()-1)*.34; db=(b.norm()-1)*.33; k=.05; h=sat(.5+.5*(db-da)/k); o=db*(1-h)+da*h-k*h*(1-h)
        if d>0: o+=.020*fbm3(p*4.,7,3,.5)+.009*fbm3(p*13.,8,4,.55)+.028*ti.exp(-((p-v3(.70,.12,.28)).norm()/.15)**2)
        return o
    @ti.kernel
    def _d(s,cx:ti.f32,cy:ti.f32,px:ti.f32,L:v3,ax:v3,bx:v3,cz:v3):
        n=ti.static(s.ss)
        for y,x in s.im:
            o=v4(0.,0.,0.,0.)
            for ij in range(n*n):
                i,j=ij%n,ij//n; X,Y=(x+(i+.5)/n-cx)*px,(cy-y-(j+.5)/n)*px
                if X*X+Y*Y<1.5:
                    q0=v3(X,Y,1.3); p0=v3(q0.dot(ax),q0.dot(bx),q0.dot(cz)); d=-v3(ax[2],bx[2],cz[2]); l=v3(L.dot(ax),L.dot(bx),L.dot(cz)); t=0.; hit_=0
                    for k in range(70):
                        h=s.sdf(p0+d*t,1)
                        if h<.0012: hit_=1; break
                        t+=h*.85
                        if t>2.8: break
                    if hit_:
                        p=p0+d*t; e=.006; N=v3(s.sdf(p+v3(e,0,0),1)-s.sdf(p-v3(e,0,0),1),s.sdf(p+v3(0,e,0),1)-s.sdf(p-v3(0,e,0),1),s.sdf(p+v3(0,0,e),1)-s.sdf(p-v3(0,0,e),1)).normalized(); sh=1.; q=.02
                        for k in range(24):
                            h=s.sdf(p+l*q,0); sh=ti.min(sh,sat(h/q*9+.3)); q+=ti.max(h,.02)
                            if q>1.6: break
                        f=ti.max(N.dot(l),0.)*sh; nk=ti.exp(-(p[0]-.13)**2/.004); al=v3(.60,.42,.32)*(1+.25*noise3(p*5.,9))*(1+.55*nk); c=al*(ti.pow(f,.85)*1.45+.012); o+=v4(c[0],c[1],c[2],1.)/(n*n)
            s.im[y,x]=o
    def draw(s,q,sun,T):
        a=.5+T*.55; b=.62; c,g=np.cos(a),np.sin(a); M=np.array([[c,g,0],[-g,c,0],[0,0,1.]]); Rx=np.array([[1,0,0],[0,np.cos(b),np.sin(b)],[0,-np.sin(b),np.cos(b)]]); M=M@Rx; f=lambda v:v3(*[float(x) for x in v]); s._d(q.cx,q.cy,q.width/s.im.shape[1]/1.7e4,f(sun),f(M[0]),f(M[1]),f(M[2])); r=s.im.to_numpy(); return r[...,:3],r[...,3]
@ti.data_oriented
class Bubble: # 日球层：终端激波约 90、日球层顶约 122 天文单位；迎风面圆，背风面拖长。亮度为转译
    def __init__(s,W,H,tab): s.fW,s.fH=W,H; k=2 if W>=640 else 1; s.W,s.H=W//k,H//k; s.im=ti.Vector.field(3,ti.f32,(s.H,s.W)); s.nose=v3(*[float(v) for v in tab['pole_nose']/np.linalg.norm(tab['pole_nose'])])
    @ti.kernel
    def _d(s,x0:ti.f32,y0:ti.f32,px:ti.f32,T:ti.f32,nose:v3,K:ti.f32,hit:ti.f32): # 单位 100 天文单位
        a=nose.cross(v3(0,0,1.)).normalized(); b=nose.cross(a)
        for y,x in s.im:
            X,Y=(x+.5-x0)*px,(y0-y-.5)*px; o=v3(0.,0.,0.); j=rnd2(x,y,3); N=80; Z=5.2; dz=2*Z/N; r2=X*X+Y*Y
            if r2<52.:
                for k in range(N):
                    u=((k+j)/N*2-1); z=Z*u*ti.abs(u); wz=dz*2*ti.abs(u)+.004; p=v3(X,Y,z); r=p.norm()+1e-3; c=p.dot(nose)/r; th=p-nose*p.dot(nose); br=1+.030*ti.sin(T*.62)+.02*ti.sin(T*.37+2.*c); fl=ti.pow(ti.max(.5+.5*c,0.),.55); hp=1.22*br/ti.max(.34+.66*fl,.2); ts=.90*br*(1+.34*(1-fl)); q=v3(p.dot(a),p.dot(b),p.dot(nose)); n=fbm3(q*1.5+v3(0,0,T*.05),5,4,.55); hp*=1+.045*n*(1.4-c); e=(r-hp)/hp
                    tail=ti.exp(-ti.max(-p.dot(nose)-1.6,0.)/1.3); f1=ti.exp(-(e/((.045 if e>0 else .17)*(1+.35*n)))**2)*(.22+1.25*sat(ridge3(q*2.6+v3(0,0,T*.10),17,5,.55)*(.55+.9*sat(.5+n)))); f2=ti.exp(-((r-ts*(1+.10*n))/.075)**2)*.13*(.4+1.2*sat(.5+n)); f3=(r<hp)*(r>ts)*(.08+.44*sat(n+.45*fbm3(q*5.,25,4,.55)+.1)); wall=ti.exp(-((e-.17-.05*n)/.13)**2)*ss(-.15,1.,c)*(.10+.10*n)
                    o+=(v3(.62,.75,.98)*f1*.72+v3(.78,.76,1.0)*f2+v3(.50,.58,.92)*f3*.50)*tail*wz*(.62+.38*hit)+v3(1.05,.62,.50)*wall*wz*(.10+1.15*hit)
            s.im[y,x]=o*.105*K
    def draw(s,m,T,w,hit=1.):
        c=m.centre(T)[:2]; px=w/s.W/(100*1.495978707e11); g=float(np.clip((np.log(w)-np.log(2.6e13))/(np.log(6e13)-np.log(2.6e13)),0,1)); g=g*g*(3-2*g)*float(np.clip(1-(np.log(w)-np.log(3e14))/2.2,0,1))
        if g<=0: return np.zeros((s.fH,s.fW,3),np.float32)
        s._d(s.W/2-c[0]/w*s.W,s.H/2+c[1]/w*s.W,px,T,s.nose,g,hit); a=s.im.to_numpy(); import cv2; a=cv2.GaussianBlur(a,(0,0),.9); return a if s.W==s.fW else cv2.resize(a,(s.fW,s.fH),interpolation=cv2.INTER_CUBIC)
