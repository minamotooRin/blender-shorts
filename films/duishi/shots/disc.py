"""颜色出现：视杆外段的膜盘端面，画面单位微米。画面宽跨过可见光波长（0.4 到 0.7 微米）时，第一抹颜色从灰里渗出来。
依据：膜盘直径约 1.6 微米，边缘被切迹分成瓣，叠放周期约 30 纳米；颜色来自叠层膜的薄膜干涉，加上视紫红质吸收绿光后留下的淡玫瑰色。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
LOOK={'colour':[[0,{'ev':-.15,'contrast':1.2,'sat':1.}],[1.6,{'ev':.2,'contrast':1.18,'sat':1.03}],[3,{'ev':.25,'contrast':1.16,'sat':1.08}],[5,{'ev':-.1,'contrast':1.14,'sat':1.1}]]}
@ti.func
def disc_sd(q,h,T):
    """膜盘轮廓：正值在盘内，等于到最近边缘或切迹的距离（微米）。q 为到盘心的向量，h 为编号"""
    r=q.norm()+1e-5; th=ti.atan2(q[1],q[0]); k=ti.cast(h*977.,ti.i32); R=.80+.045*noise3(v3(ti.cos(th)*1.3,ti.sin(th)*1.3,h*31.),k%50+3)+.018*noise3(v3(ti.cos(th)*4.,ti.sin(th)*4.,h*17.+T*.05),k%50+4)
    e=R-r; n=3+ti.cast(rnd2(k,3,21)*2.99,ti.i32)
    for m in range(n): # 切迹：从盘缘伸向盘心的窄缝，口子微微张开、往里渐细，末端是圆的；走向平缓，只带一点弧度
        a=6.2831853*(m+.95*(rnd2(k,m,5)-.5))/n+h*6.; L=(.20+.36*rnd2(k,m,6)**1.4)*R; r0=R-L; bend=(rnd2(k,m,7)-.5)*1.25; c=(r-r0)/L; d=th-a-bend*(R-r)-.045*ti.sin(r*6.5+6.28*rnd2(k,m,8))*(R-r); d=d-6.2831853*ti.round(d/6.2831853); lat=ti.abs(d*r+.011*noise2(v2(r*5.5,h*13.+m*3.),10)+.0035*noise2(v2(r*17.,h*13.+m*3.),11))
        w=.0052+.0075*sat(c)**1.5*(.7+.6*rnd2(k,m,12))+.034*ti.exp(-ti.max(R-r,0.)/.028); g=ti.sqrt((ti.max(r0-r,0.))**2+lat**2)-w; e=e-.5*ti.max(.05-ti.abs(e-g),0.)**2/.05 if g>e else g-.5*ti.max(.05-ti.abs(e-g),0.)**2/.05
    return e
@ti.data_oriented
class Disc(Shot):
    def setup(s): lumen.init(); s.R=Relief(s.W,s.H,2)
    @ti.kernel
    def geo(s,T:ti.f32):
        R=s.R
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); c=hexcell(p/2.,40,.30); q=v2(c[0],c[1])*2.; e=disc_sd(q,c[3],T); und=.016*noise3(v3(p*1.7,T*.35),51)+.006*noise3(v3(p*6.,T*.5),52)
            z=0.; raft=ss(.02,.28,noise3(turn(v3(p*17.,c[3]*9.),1),53)+.6*noise3(turn(v3(p*41.,c[3]*9.),2),54)+.08); pr=0.
            if e>0:
                u=p+.0016*v2(noise3(v3(p*70.,T*1.5),55),noise3(v3(p*70.+5.,T*1.5),56)); lod=sat(1.6-px/.0052*2.4); w=worley2(rot2(u,.35)/v2(.0060,.0047),57,.62); bump=ti.sqrt(ti.max(1-(w[0][0]/.60)**2,0.)); on=raft*ss(.018,.045,e) if w[0][2]<.92 else 0.; pr=on*mix(.55,ti.min(bump*1.3,1.)*(.8+.4*w[0][2]),lod); z=und+.0024*on*bump*lod+.0060*ti.exp(-((e-.013)/.010)**2)*(1-ss(.0,.0035,.0035-e))-.0045*ti.exp(-((e-.048)/.028)**2)
            else: # 越过边缘：下面一层层膜盘的边沿露出来
                g=-e+.0045*noise3(v3(p*9.,2.),58); lv=ti.floor(ti.max(g,0.)/.0062); fr=ti.max(g,0.)/.0062-lv; z=und-.012-.026*(lv+.0)-.012*fr*fr; z=ti.max(z,-.46+.026*fbm3(v3(p*5.,1.),66,3)); z=ti.max(z,-.05+.012*noise3(v3(p*11.,4.),59)-ti.abs(-e-.034-.006*noise3(v3(p*6.,8.),60))*22.) if e>-.09 else z
            R.Z[i,j]=ti.max(z,-.55); R.A[i,j]=v4(e,c[3],pr,raft)
    @ti.kernel
    def shade(s,T:ti.f32,w:ti.f32,col:ti.f32):
        R=s.R; L=v3(-.78,.50,.62).normalized(); Hv=(L+v3(0.,0.,1.)).normalized(); lam=v3(.612,.549,.465)
        for i,j in R.Z:
            p=R.xy(i,j); n=R.N[i,j]; A=R.A[i,j]; e=A[0]; dif=sat((n.dot(L)+.30)/1.30); inn=ss(-.001,.002,e)
            alb=mix(.13,.34,A[2])*mix(.55,1.,inn)*(.9+.2*A[1]); irr=dif*(.05+.95*R.sh[i,j])*2.5+(.18+.12*n[1])*R.ao[i,j]; deep=ti.exp(R.Z[i,j]/.16); v=alb*irr*mix(.45,1.,deep)
            # 薄膜干涉：盘面大致平，却有缓缓的起伏；颜色只在反光里，随光程和倾角一带接一带地变，像油膜、像甲虫的鞘翅，底子是暗的
            g2=v2(noise3(v3(p*1.15+2.,T*.10),71)+.45*noise3(v3(p*2.9,T*.15),73),noise3(v3(p*1.15+9.,T*.10),72)+.45*noise3(v3(p*2.9+4.,T*.15),74)); nm=(v3(n[0]*.55+g2[0]*.42,n[1]*.55+g2[1]*.42,1.)).normalized(); ch=ti.max(nm.dot(Hv),0.)
            d=.262+.105*noise3(v3(p*.70+3.,T*.08),61)+.050*noise3(v3(p*1.9,T*.13),62)+.020*fbm3(v3(p*8.,T*.2),63,3)+.050*p.norm()+.28*(ch-.86)+.05*(A[1]-.5)+.020*ti.exp(-((e-.03)/.03)**2); f=v3(0.)
            for k in ti.static(range(3)): x=.5+.5*ti.cos(6.2831853*2.*d/lam[k]); f[k]=x*x*(.35+.65*x)+.06
            m=ss(-.18,.22,col*1.36-.22+.30*fbm3(v3(p*2.4,1.7),64,4)-.18*p.norm()/w)      # 颜色像水痕一样渗开
            lu=f.dot(v3(.3,.55,.15)); f=mix(v3(lu*.8+.08),f*.9+.05,.86); lo_=ti.pow(ch,7.); hi_=ti.pow(ch,46.); sheen=(lo_*.42+hi_*1.55)*(.35+.65*R.sh[i,j])*inn*(1.-.45*A[2]); film=mix(v3(lu),f,m); deepc=mix(v3(1.),v3(.86,.93,1.02),m); base=v*mix(1.,mix(.52,.86,A[2]),m)*deepc*mix(v3(1.),.42+1.05*f,.72*m)+film*sheen*mix(.35,1.15,m); pearl=v3(1.); rose=v3(1.)
            sp=ti.pow(ti.max(n.dot(Hv),0.),26.)*R.sh[i,j]*.34+ti.pow(1-n[2],2.5)*.30*R.ao[i,j]; rim=ti.exp(-((e-.010)/.010)**2)*.12*(.3+.7*R.sh[i,j])*dif
            mt=.62+.45*sat(fbm3(v3(p*7.,3.),67,4,.6)+.35); tap=v3(.022,.070,.066)*(1-inn)*(1-deep*.75)*m*mt+v3(.010,.040,.045)*inn*m*(.6+.8*noise3(v3(p*1.3,5.),68))       # 反光膜的蓝绿光从盘缝里透上来
            c=base+(sp*(.35+.65*(1-m))+rim)*mix(v3(1.),.55+.9*f,.8*m)+tap; q=p/w; g=1.05-.55*q.dot(q); R.C[i,j]=c*g*mix(v3(.985,1.,1.02),v3(1.03,1.,.98),m)
    def frame(s,t,w):
        u=w*1e6; R=s.R; R.begin(u); s.geo(t+3); R.normals(1.); R.shadow(-.842,.540,.669*.5,min(.09,u*.12),.006,28); R.occlude(max(.004,2.2*u/1920),min(.14,u*.12),5,1.25)
        col=float(np.interp(t,[-.034,0.,.12,.5,1.2,3.,5.],[-.6,.07,.24,.36,.54,.88,1.1])); s.shade(t+3,u,col); return R.out(zf=.0,rng=.40,cmax=5.*s.K,free=.05).astype(np.float32)
make=Disc
