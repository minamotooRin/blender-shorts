"""近景的积雨云（雷暴、气辉两段用，画面宽 30 万到 900 万米）：先算云顶高度，再由高度得到月光、投影和闪电透出来的光。
依据：砧状云顶约 12 公里、顺高空西风铺开并散成纤维，上风一侧是翻滚的对流塔，最强的上升气流顶穿砧面约 2 公里；月亮在西边、高 27 度，所以过冲云顶把影子投在自己的砧面上。
单位公里，原点是画面中心（鲸所在处），x 向东、y 向北。"""
import numpy as np, taichi as ti
from shortkit import tix, lens; from shortkit.tix import *
# 对流中心东、北（公里），砧的尺度，高空风向（弧度），强度
CELLS=[(-88,-54,33,.34,1.),(-128,-88,40,.30,.9),(172,96,46,.42,1.),(214,140,58,.36,.9),(-322,-176,88,.30,1.),(-262,-236,60,.26,.8),(-436,-262,125,.27,.9),(505,300,112,.36,1.),(396,372,56,.40,.8),(640,440,150,.33,.9),(-860,-500,175,.24,1.),(-1010,-590,140,.22,.8),(1010,610,190,.34,1.),(1160,720,120,.36,.8),(860,-520,48,.42,.9),(-560,330,64,.30,.8),(-1310,210,135,.25,.9),(-1200,120,80,.25,.9),(80,-720,56,.38,.8),(1330,-60,90,.4,.8)]
CUES=((1.,0),(2.4,2),(4.3,4),(6.,7))        # 与配乐对拍的四次大闪电：时刻与所在单体
def flashes(T3,seed=77): # (单体, 全片秒, 强度, 落点东, 落点北)：大闪电一次先导加几次回击；其余的远近微闪避开对拍时刻
    r=np.random.default_rng(seed); o=[]; cue=[T3+c for c,_ in CUES]
    for (c,i) in CUES: x,y=r.uniform(-.05,.16),r.uniform(-.10,.10); o+=[(i,T3+c+d,a,x+r.uniform(-.03,.03),y+r.uniform(-.03,.03)) for d,a in ((0,1.),(.067,.55),(.134,.85),(.30,.42))]
    for i in range(len(CELLS)):
        t=T3-1+r.uniform(0,2.)
        while t<T3+26:
            if min(abs(t-c-.05) for c in cue)>.55: a=r.uniform(.10,.34); x,y=r.uniform(-.1,.7),r.uniform(-.25,.25); o+=[(i,t+j*r.uniform(.04,.08),a*r.uniform(.5,1.),x,y) for j in range(r.integers(1,4))]
            t+=r.exponential(1.6)+.25
    return np.array(o,np.float32)
@ti.data_oriented
class Thunder:
    def __init__(s,W,H,T3):
        s.W,s.H=W,H; s.n=len(CELLS); s.cell=tix.field(np.array(CELLS,np.float32),True); s.fl=flashes(T3); s.f=ti.Vector.field(4,ti.f32,s.n); s.Z=ti.field(ti.f32,(H,W)); s.A=ti.field(ti.f32,(H,W)); s.B=ti.field(ti.f32,(H,W)); s.zb=ti.field(ti.f32,(H,W)); s.o=ti.Vector.field(4,ti.f32,(H,W)); s.S=ti.field(ti.f32,(H,W)); s.zo=ti.field(ti.f32,(H,W))
    @ti.func
    def puff(s,p,L,px,sd,n): # 花菜状凸起：一层层球面叠起来，0..1
        o=0.; a=1.; f=1./L; t=0.; q0=p+.22*L*v2(noise2(p*f*.9,sd+40),noise2(p*f*.9+5.,sd+41))
        for k in range(n):
            w=sat(1.6-px*f*3.); F,_=worley2(rot2(q0*f,k*1.7)+k*3.1,sd+k,.92); o+=a*mix(.52,ti.sqrt(ti.max(1-(F[0]/.80)**2,0.)),w); t+=a; a*=.50; f*=2.23
        return o/t
    @ti.kernel
    def height(s,px:ti.f32,T:ti.f32):
        for j,i in s.Z:
            p=v2((i+.5-s.W/2)*px,(s.H/2-j-.5)*px); Z=0.; A=0.; B=.5
            for c in range(s.n):
                C=s.cell[c]; d=p-v2(C[0],C[1]); R=C[2]
                if d.dot(d)>R*R*8.: continue
                ca,sa=ti.cos(C[3]),ti.sin(C[3]); u=(d[0]*ca+d[1]*sa)/R; v=(-d[0]*sa+d[1]*ca)/R; sd=300+c*7
                big=noise2(v2(u,v)*1.7+c*3.3,sd); mid=fbm2l(v2(u,v)*4.+c,sd+1,px/R*4.,5,.55); wv=.55*big+.35*mid; h1,h2=rnd2(c,3,5),rnd2(c,7,5); fib=.6*fbm2l(v2(u*2.1+.5*wv,v*6.+1.6*wv+.8*u*wv),sd+2,px/R*6.,8,.66)+.4*fbm2l(v2(u,v)*5.5+wv,sd+5,px/R*5.5,8,.62)
                wd=(.30+.16*h1)+(.26+.30*h2)*sat((u+.35)/1.7); ln=.80+.55*h2; e=ti.sqrt(((u-.55)/(ln if u>.55 else .92))**2+(v/wd)**2)+.26*big+.15*mid; dn=ss(-.1,1.3,u)       # 砧：上风侧窄而陡，下风侧散开
                aa=1-ss(.88-.55*dn,1.02+.34*dn,e+.42*fib*(.22+dn)); aa=ti.pow(aa,1.+.8*dn)*(1-.30*dn*sat(.5+fib*1.6))
                rc=ti.max(ti.min(.30*R,24.),9.); q=v2(d.dot(v2(ca,sa))+.10*R,d.dot(v2(-sa,ca))); r=ti.sqrt(q[0]*q[0]*.8+q[1]*q[1])/rc; r+=.28*noise2(q/rc*1.1+c*5.,sd+3)+.12*noise2(q/rc*2.6,sd+4)
                b=s.puff(d+v2(T*.35,0.),ti.max(rc*.62,6.),px,sd+10,6)                                                                 # 对流塔
                zt=5.5+8.*ti.sqrt(ti.max(1-(r/1.35)**2,0.))+3.4*(b-.45); at=ss(1.34,1.16,r+.55*(.55-b))
                ov=v2(q[0]-.30*rc,q[1]+.06*rc)/(.42*rc); o2=ov.dot(ov); zo=2.4*ti.exp(-o2*1.3)*(.55+.95*b)*C[4]; dw=ti.sqrt((d/rc-v2(.1,0.)).dot(d/rc-v2(.1,0.)))
                za=12.2-1.6*ss(.55,1.05,e)+.22*mid+.10*fib+.16*ti.cos(dw*rc*.9-T*.5)*ti.exp(-dw/2.2)*sat(1.6-px*.5)+zo+.55*(b-.5)*ti.exp(-r*r*.45)
                # 上风和右侧一串正在长高的小塔
                g=v2(u+.42+.20*mid,v+.40+.16*big); gm=ti.exp(-(g[0]/.34)**2-(g[1]/.20)**2); b2=s.puff(d+3.,ti.max(rc*.40,4.),px,sd+20,5); a3=ss(.60,.68,b2*.62+gm*.55); z3=2.+8.5*gm*b2
                z=0.; a=0.; bb=b
                if aa>.001: z=za; a=aa
                if at>.001 and (zt>z or a<.6): z=mix(z,ti.max(zt,z),at); a=ti.max(a,at)
                if a3*(1-a)>.001 and a<.7: z=mix(z3,z,a); bb=mix(b2,b,a); a=ti.max(a,a3)
                if a>.004: Z=ti.max(Z,z) if a>.35 or A<.05 else Z; B=bb if z*a>=Z*A*.6 else B; A=1-(1-A)*(1-a)
            s.Z[j,i]=Z; s.zo[j,i]=Z*ss(.12,.85,A); s.A[j,i]=A; s.B[j,i]=B
    @ti.func
    def zat(s,x,y): i=ti.max(ti.min(ti.cast(x,ti.i32),s.W-2),0); j=ti.max(ti.min(ti.cast(y,ti.i32),s.H-2),0); a=sat(x-i); b=sat(y-j); return (s.zo[j,i]*(1-a)+s.zo[j,i+1]*a)*(1-b)+(s.zo[j+1,i]*(1-a)+s.zo[j+1,i+1]*a)*b
    @ti.kernel
    def light(s,px:ti.f32,T:ti.f32,mx:ti.f32,my:ti.f32,mt:ti.f32,K:ti.f32):
        cz=1/ti.sqrt(1+mt*mt); L=v3(mx*cz,my*cz,mt*cz)
        for j,i in s.Z:
            a=s.A[j,i]; z=s.Z[j,i]*ss(0.,.10,a); occ=0.; d=ti.max(.5,px*.8)
            for k in range(20): # 朝月亮走：云顶有没有更高的东西挡着
                x=i+.5+mx*d/px-.5; y=j+.5-my*d/px-.5; occ=ti.max(occ,sat((s.zat(x,y)-z-d*mt)/(.35+.05*d))); d*=1.22
                if d>36.: break
            s.S[j,i]=occ
            i0,i1=ti.max(i-1,0),ti.min(i+1,s.W-1); j0,j1=ti.max(j-1,0),ti.min(j+1,s.H-1); ga,gb=s.Z[j,i1]-s.Z[j,i],s.Z[j,i]-s.Z[j,i0]; gc,gd=s.Z[j0,i]-s.Z[j,i],s.Z[j,i]-s.Z[j1,i]; gx=.5*(ga+gb) if ti.abs(ga)<3. and ti.abs(gb)<3. else (ga if ti.abs(ga)<ti.abs(gb) else gb); gy=.5*(gc+gd) if ti.abs(gc)<3. and ti.abs(gd)<3. else (gc if ti.abs(gc)<ti.abs(gd) else gd); g=v2(gx,gy)/px; q=g.norm(); g*=1./(1+q*.55); n=v3(-g[0],-g[1],1.).normalized()
            lam=sat((n.dot(L)+.20)/1.20); ao=sat(.62+(z-s.zb[j,i])*.10); lit=mix(.62,ti.pow(lam,1.35)*2.05,ss(.25,.95,a))*(1-.84*occ*ss(.25,.9,a)); ao=mix(.8,ao,ss(.2,.9,a))
            p=v2((i+.5-s.W/2)*px,(s.H/2-j-.5)*px); fl=v3(0.,0.,0.); far=0.
            for m in range(s.n):
                f=s.f[m]
                if f[0]>1e-4:
                    C=s.cell[m]; w=p-v2(C[0]+f[1]*C[2],C[1]+f[2]*C[2]); r=w.norm(); h=5.; e=ti.exp(-r/12.)*(h*h/(h*h+r*r))**.5; wide=ti.exp(-r/(8.+.30*C[2]))*.42; sd=ti.cast(f[3],ti.i32)
                    ve=ti.pow(ridge2(w/13.+.3*v2(noise2(w/9.,sd+3),noise2(w/9.+4.,sd+4)),sd,5,.55),2.5)*ti.exp(-r/19.)*1.9; tx=ti.pow(s.B[j,i]*1.25,1.8)*(.35+.95*ao)+.10; fl+=v3(.70,.83,1.05)*f[0]*((e*1.45+wide)*tx+ve*(.35+tx)); far+=f[0]*ti.exp(-r/(26.+.5*C[2]))*.05
            lo=v3(.78,.90,1.06)*lit+v3(.46,.68,1.10)*(.20+.34*ao)*(.75+.25*n[2]); c=lo*.0785*K+fl*.95; s.o[j,i]=v4(c[0],c[1],c[2],a); s.zb[j,i]=far
    def draw(s,out,w,T,m,mt,K,near):
        """把积雨云叠到地球的画面上。m：月亮方位（东、北），K：与周围低云相同的月光倍率，near：0..1"""
        if near<=0: return out
        px=w/1e3/s.W; d=T-s.fl[:,1]; a=np.where(d>=-1e-3,np.exp(-np.maximum(d,0)/.050)+.22*np.exp(-np.maximum(d,0)/.20),0)*s.fl[:,2]; f=np.zeros((s.n,4),np.float32)
        for i in range(s.n):
            k=np.flatnonzero((s.fl[:,0]==i)&(a>2e-4))
            if len(k): j=k[np.argmax(a[k])]; f[i]=[min(a[k].sum(),1.25),s.fl[j,3],s.fl[j,4],int(j)*13%900+100]
        s.f.from_numpy(f); s.height(px,T-150.); z=s.Z.to_numpy(); s.zb.from_numpy(lens.blur(z,3.2/px) if 3.2/px>.4 else z); s.light(px,T-150.,float(m[0]),float(m[1]),float(mt),float(K)); o=s.o.to_numpy(); sh=s.S.to_numpy(); far=s.zb.to_numpy(); al=o[...,3:]*near; out=out*(1-.55*near*sh[...,None]*(1-al)); out=out+far[...,None]*near*lens.C(.62,.78,1.05)*(.25+np.minimum(out.mean(-1,keepdims=True)*9,1.)); return out*(1-al)+o[...,:3]*al
