"""视杆之林：视网膜最深一层的端面，画面单位微米。约一万多根视杆铺成一片，中间的尺度 0.12 毫米正是普朗克长度与可观测宇宙直径的几何平均。
依据：视杆像光导纤维，端面各自是一枚湿润的小透镜；身后的反光膜把蓝绿光送回来，所以光是从里面透出来的。被光子击中的那一根（画面正中）电流先关小，亮度的变化是转译。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
LOOK={'rods':[[0,{'ev':.12,'contrast':1.24,'sat':1.0}],[2.5,{'ev':.3,'contrast':1.24,'sat':1.0}],[6,{'ev':.12,'contrast':1.24,'sat':1.0}]]}
@ti.data_oriented
class Rods(Shot):
    def setup(s): lumen.init(); s.R=Relief(s.W,s.H,2)
    @ti.kernel
    def geo(s,T:ti.f32):
        R=s.R
        for i,j in R.Z:
            p=R.xy(i,j)/2.; px=R.px()/2.; c=hexcell(p,40,.30); d=v2(c[0],c[1]); r=d.norm(); h=c[3]; lv=(h-.5)*2.2+1.5*noise3(v3((p+0*d)*.055,2.),101)+.5*noise3(v3(p*.21,5.),102); sway=.10*noise3(v3(p*.12,T*.35),103)
            rad=.470+.045*(rnd2(ti.cast(h*9e4,ti.i32),3,4)-.5); q=r/rad; e=c[2]; dome=ti.pow(ti.max(1-ti.pow(q,3.2)*.96,0.),.5)*.34 if q<1.04 else 0.; tlt=v2(noise2(v2(h*91.,3.),105),noise2(v2(h*57.,8.),106)); uu=p*2./R.fw[None]; z=lv+sway+dome+.22*tlt.dot(d)-5.*uu.dot(uu)      # 端面近乎平，边缘圆润；离画面中心越远越落到焦点后面
            if q>=1.: z=lv-2.6-1.2*ss(0.,.10,e)
            z+=(.030*noise3(v3(d*5.,h*50.),104)+.014*noise3(v3(d*13.,h*50.),107))*sat(1.5-px*22.)
            R.Z[i,j]=z; R.A[i,j]=v4(q,h,e,lv)
    @ti.kernel
    def shade(s,T:ti.f32,w:ti.f32,hit:ti.f32,rec:ti.f32):
        R=s.R; L=v3(-.62,.48,.86).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for i,j in R.Z:
            p=R.xy(i,j)/2.; A=R.A[i,j]; q=A[0]; h=A[1]; n=R.N[i,j]; c=hexcell(p,40,.30); ctr=p-v2(c[0],c[1]); me=1. if ctr.norm()<.05 else 0.; far=ctr.norm()
            tile=worley2(ctr/17.+.12*v2(noise2(ctr*.12,111),noise2(ctr*.12+9.,112)),113,.85); te=ss(.0,.10,tile[0][1]-tile[0][0]); th=tile[0][2]        # 反光膜由多边形细胞拼成，每块的薄膜厚度略有不同，颜色也略有不同
            big=fbm3(v3(ctr*.020,1.),114,4); th=mix(.5,th,te*.75+.1); col=mix(v3(.022,.34,.36),v3(.055,.42,.27),sat(th*1.2-.25+.9*big)); col=mix(col,v3(.030,.20,.32),sat(.62-1.1*th-1.0*big)*.7); col=mix(col,v3(.20,.32,.16),.40*ss(.72,.98,th+.3*big)); col=mix(v3(col.sum()/3.),col,.82)
            amp=(.22+1.5*rnd2(ti.cast(h*9e4,ti.i32),7,8)**2.2)*(.85+.75*big)*(.80+.20*te)*(.80+.5*noise3(v3(ctr*.09,T*.12),116))*(1+.10*ti.sin(T*1.7+h*60.)+.05*ti.sin(T*4.1+h*200.))
            amp=mix(amp,1.55,me*.8); dim=me*hit*.90+(1-me)*ti.exp(-far*far/2.2)*hit*.20; amp*=1-dim*(1-.35*rec)
            spk=.72+.56*noise3(v3(v2(c[0],c[1])*7.,h*77.+T*.25),117); mode=ti.exp(-(q/.80)**2)*.92*mix(1.,.55+.45*spk,sat(1.5-R.px()*3.))+.09*ti.exp(-((q-.84)/.16)**2)*(.6+.8*rnd2(ti.cast(h*9e4,ti.i32),9,8)); ins=ss(1.04,.97,q); stri=1+.10*sat(1.4-R.px()/2.*30.)*noise3(v3(v2(c[0],c[1])*14.,h*40.),115)     # 光导纤维端面的光斑：中心亮，近边缘一圈弱环
            core=col*amp*mode*stri*2.9+v3(.42,.62,.52)*amp*ti.exp(-(q/.42)**2)*.26
            dif=sat((n.dot(L)+.25)/1.25)*(.45+.55*R.sh[i,j]); flesh=v3(.30,.165,.155)*(.8+.4*rnd2(ti.cast(h*9e4,ti.i32),5,8)); body=flesh*dif*.40*(1-.45*me*hit)
            sp=(ti.pow(ti.max(n.dot(Hv),0.),46.)*.17+ti.pow(ti.max(n.dot(Hv),0.),8.)*.035)*R.sh[i,j]*(.2+1.1*rnd2(ti.cast(h*9e4,ti.i32),6,8))+ti.pow(1-n[2],3.)*.03
            gapc=v3(.040,.026,.028)+col*.075*(.5+.5*amp)+v3(.05,.020,.018)*R.ao[i,j]
            v=mix(gapc,core+body+sp*v3(1.,.95,.88),ins); u=p*2./w; R.C[i,j]=v*(1.05-.45*u.dot(u))
    def frame(s,t,w):
        u=w*1e6; R=s.R; R.begin(u); s.geo(t+3); R.normals(.62); R.shadow(-.79,.61,1.0,min(5.,u*.1),1.6,20); R.occlude(.3,min(4.,u*.08),4,1.2)
        hit=float(lens.sm(1.0,1.7,t)); rec=float(lens.sm(3.4,6.,t)); s.shade(t+3,u,hit,rec); br=.55*np.sin(t*1.25-.6)*float(lens.sm(400.,60.,u)); k=(30./u)**.30
        im=R.out(zf=.35+br,rng=2.2,cmax=16.*s.K*k,free=.35); return (im*.88+lens.blur(np.minimum(im,3.),1.4/u*s.W)*.16+lens.blur(np.minimum(im,3.),.02*s.W)*.12).astype(np.float32)   # 光在组织里漫开
make=Rods
