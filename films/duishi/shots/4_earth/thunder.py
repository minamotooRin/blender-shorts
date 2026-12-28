"""近景的雷暴云系（雷暴、气辉两段用，画面宽 30 万到 900 万米）：先算云顶高度，再由高度得到月光、投影和闪电透出来的光。
依据：几十个对流单体聚成十来团，砧状云顶约 12 公里，顺高空西风铺开、每团连成一片云盖，边缘散成卷云丝缕；上风一侧是翻滚的对流塔，最强的上升气流顶穿云盖约 2 公里。
月亮在西边、高 27 度，过冲云顶把影子投在自己的砧面上。云内闪电离云顶几公里，光在云里多次散射，几十公里宽的一片从里面亮起来。
单位公里，原点是画面中心（鲸所在处），x 向东、y 向北。"""
import numpy as np, taichi as ti
from shortkit import tix, lens; from shortkit.tix import *
WIND=.33        # 高空风向（弧度）
CUES=((.8,0),(1.95,1),(3.4,2),(4.75,3))        # 与配乐对拍的四次大闪电：时刻与所在单体
def systems(): # (对流中心东, 北, 砧的尺度, 高空风向, 强度)。前四个是对拍的主单体，其余聚成大小不一的十来团，团与团之间散着小单体
    r=np.random.default_rng(23); o=[(-92,-62,52,WIND,1.),(196,112,64,WIND+.05,1.),(-318,-176,112,WIND-.03,1.),(498,292,140,WIND+.02,1.)]
    def mass(x,y,sx,sy,n,a,b,tilt=.35): # 一团对流：沿 tilt 方向略拉长，单体大小不一
        for k in range(n): u,v=np.clip(r.normal(0,1,2),-1.7,1.7)*(sx,sy); o.append((x+u*np.cos(tilt)-v*np.sin(tilt),y+u*np.sin(tilt)+v*np.cos(tilt),r.uniform(a,b),WIND+r.normal(0,.09),r.uniform(.55,1.)))
    mass(-150,-112,46,24,6,30,56); mass(262,158,58,34,6,38,72,.2); mass(-430,-225,115,78,10,72,135,.1); mass(655,365,150,95,11,88,175,.55); mass(-1010,-350,190,135,11,105,200,-.2); mass(1190,770,150,120,7,110,190); mass(740,-480,140,85,7,65,140,-.4); mass(-620,480,140,80,7,55,125,.7); mass(90,-800,180,70,6,65,130,.1); mass(1330,-130,100,125,5,80,140); mass(-120,860,160,70,5,70,135)
    for k in range(12): a=r.uniform(0,2*np.pi); d=r.uniform(330,1250); o.append((d*np.cos(a),d*.62*np.sin(a),r.uniform(14,34),WIND+r.normal(0,.1),r.uniform(.6,1.)))
    return o
CELLS=systems()
WIDE=40.        # 公里。月亮高 27 度，最高的云顶投影约 32 公里
def flashes(T3,seed=77): # (单体, 全片秒, 强度, 落点东, 落点北)：大闪电一次先导加几次回击，随后附近两三处先后应和；其余的远近闪光避开对拍时刻
    r=np.random.default_rng(seed); o=[]; cue=[T3+c for c,_ in CUES]; P=np.array(CELLS)[:,:2]
    for (c,i) in CUES:
        x,y=r.uniform(-.02,.16),r.uniform(-.08,.08); o+=[(i,T3+c+d,a,x+r.uniform(-.03,.03),y+r.uniform(-.03,.03)) for d,a in ((0,1.),(.067,.55),(.134,.90),(.30,.45),(.42,.22))]
        near=[j for j in np.argsort(np.hypot(*(P-P[i]).T))[1:] if CELLS[j][2]>40][:6]; k=r.choice(near,3,replace=False)
        for n,j in enumerate(k): t=T3+c+.36+.21*n+r.uniform(0,.06); a=r.uniform(.42,.66)*(1-.12*n); o+=[(j,t+m*.06,a*q,r.uniform(-.05,.25),r.uniform(-.12,.12)) for m,q in enumerate((1.,.6,.8)[:r.integers(1,4)])]
    for i in range(len(CELLS)):
        if CELLS[i][2]<40: continue        # 小单体还没发展到放电
        t=T3-1+r.uniform(0,3.)
        while t<T3+26:
            if min((t-c if t>c-.45 else 9.) for c in cue)>.95 or i%3==0 and min(abs(t-c) for c in cue)>.5: a=r.uniform(.14,.60); x,y=r.uniform(-.1,.5),r.uniform(-.2,.2); o+=[(i,t+j*r.uniform(.04,.08),a*r.uniform(.5,1.),x,y) for j in range(r.integers(1,4))]
            t+=r.exponential(2.6)+.3
    return np.array(o,np.float32)
@ti.func
def lerp2(f,x,y): i=ti.max(ti.min(ti.cast(x,ti.i32),f.shape[1]-2),0); j=ti.max(ti.min(ti.cast(y,ti.i32),f.shape[0]-2),0); a=sat(x-i); b=sat(y-j); return (f[j,i]*(1-a)+f[j,i+1]*a)*(1-b)+(f[j+1,i]*(1-a)+f[j+1,i+1]*a)*b
@ti.data_oriented
class Thunder:
    def __init__(s,W,H,T3):
        s.W,s.H=W,H; s.n=len(CELLS); s.cell=tix.field(np.array(CELLS,np.float32),True); s.fl=flashes(T3); s.f=ti.Vector.field(4,ti.f32,s.n); f=lambda:ti.field(ti.f32,(H,W)); s.Z,s.A,s.B,s.D,s.zb,s.S,s.zo=[f() for _ in range(7)]; s.o=ti.Vector.field(4,ti.f32,(H,W)); s.zw=ti.field(ti.f32,(W//2,W//2))
    @ti.func
    def puff(s,p,L,px,sd,n): # 花菜状凸起：一层层球面叠起来，0..1
        o=0.; a=1.; f=1./L; t=0.; q0=p+.22*L*v2(noise2(p*f*.9,sd+40),noise2(p*f*.9+5.,sd+41))
        for k in range(n):
            w=sat(1.6-px*f*3.); F,_=worley2(rot2(q0*f,k*1.7)+k*3.1,sd+k,.92); o+=a*mix(.52,ti.sqrt(ti.max(1-(F[0]/.80)**2,0.)),w); t+=a; a*=.50; f*=2.23
        return o/t
    @ti.kernel
    def height(s,Zo:ti.template(),px:ti.f32,T:ti.f32,rim:ti.f32): # Zo：写进哪张高度图。rim>0 时算的是画外一圈（四边各宽 WIDE 公里，粗一些），画外的云也能把影子投进来
        ca,sa=ti.cos(WIND),ti.sin(WIND); Wd=v2(ca,sa)
        for j,i in Zo:
            p=v2((i+.5-Zo.shape[1]/2)*px,(Zo.shape[0]/2-j-.5)*px)
            if rim>0. and (ti.abs(p[1])>rim*s.H/s.W+WIDE or (ti.abs(p[0])<rim*.98 and ti.abs(p[1])<rim*.98*s.H/s.W)): continue
            wx=v2(noise2(p/52.,11),noise2(p/52.+7.,12)); wy=v2(noise2(p/15.,13),noise2(p/15.+5.,14))*sat(1.6-px/15.*3.); pw=p+wx*13.+wy*3.4; S=0.; Q=0.; G=0.; rm=8.
            for c in range(s.n): # 各单体的砧叠成一片云盖；对流塔取最强的一个
                C=s.cell[c]; d=pw-v2(C[0],C[1]); R=C[2]
                if d.dot(d)>R*R*9.: continue
                u=(d[0]*ti.cos(C[3])+d[1]*ti.sin(C[3]))/R; v=(-d[0]*ti.sin(C[3])+d[1]*ti.cos(C[3]))/R; wd=.52+.38*sat((u+.3)/1.7); e=(u/(1.22 if u>0 else .46))**2+(v/wd)**2; S=1-(1-S)*(1-C[4]*ti.exp(-ti.pow(e,.86)*1.15))
                rc=ti.max(ti.min(.25*R,24.),7.); q=(d+.14*R*Wd)/rc; k=C[4]*ti.exp(-(q[0]*q[0]+q[1]*q[1])*.85)
                if k>Q: Q=k; rm=rc
                g=v2(u+.40+.12*wx[0],v+.34+.12*wx[1]); G=ti.max(G,C[4]*ti.exp(-(g[0]/.34)**2-(g[1]/.24)**2))
            Z=0.; A=0.; B=.5; D=0.
            if S>.004 or G>.02:
                al=v2(p.dot(Wd)-T*.6,-p[0]*sa+p[1]*ca); cl=fbm2l(p/38.+.35*wx,21,px/38.,8,.58); fb=.62*fbm2l(v2(al[0]/120.,al[1]/15.)+.55*wx+v2(0.,.5*cl),22,px/15.,7,.62)+.38*fbm2l(v2(al[0]/46.,al[1]/7.)+.8*wx,23,px/7.,6,.62); mm=fbm2l(p/11.+.6*wy,24,px/11.,6,.60)
                D=S*1.55-.42+.46*cl+.85*fb*(1-.72*ss(.45,1.,S)); aa=ti.pow(ss(-.05,.95,D),1.15); veil=ss(.04,.55,S)*ss(-.15,.85,fb+.35*cl)*.42; aa=1-(1-aa)*(1-veil)          # 厚的云盖，外面一圈卷云丝缕
                b=.5
                if Q>.03: b=s.puff(p+v2(T*.35,0.),ti.max(rm*.55,5.),px,40,6)
                t0=Q+.30*(b-.5)+.10*wy[0]; at=ss(.30,.46,t0); zt=6.5+7.6*ti.sqrt(sat(t0*1.05))+3.0*(b-.5)
                za=11.4+1.3*S+.42*cl+.34*fb+.30*mm*(1-.6*sat(S-.6))+2.3*ss(.50,1.,Q)*(.35+1.0*b)
                b2=.5; a3=0.; z3=0.
                if G>.10: b2=s.puff(p+3.,ti.max(rm*.42,3.6),px,50,6); a3=ss(.56,.66,b2*.60+G*.48); z3=1.6+8.*G*b2
                z=za; a=aa; bb=.5+.55*mm+.35*cl
                if at>.001: z=mix(z*ss(0.,.3,a),ti.max(zt,z*ss(0.,.3,a)),at); a=ti.max(a,at); bb=mix(bb,b,at)
                if a3*(1-a)>.001: z=mix(z3,z,ss(.15,.75,a)); bb=mix(b2,bb,ss(.15,.75,a)); a=1-(1-a)*(1-a3); D=ti.max(D,.85*a3)
                Z=z; A=sat(a); B=sat(bb)
            Zo[j,i]=Z*ss(.20,.90,A)
            if rim<=0.: s.Z[j,i]=Z; s.A[j,i]=A; s.B[j,i]=B; s.D[j,i]=D
    @ti.func
    def zat(s,x,y,px): # 像素坐标处的云顶高度；出了画面就查画外那一圈，不能拿边上一列一直往外抄，否则云还没露面，影子先成了一条直边的带子
        r=0.; k=px*s.zw.shape[1]/(px*s.W+2*WIDE)
        if x>=0. and y>=0. and x<=s.W-1. and y<=s.H-1.: r=lerp2(s.zo,x,y)
        else: r=lerp2(s.zw,(x+.5-s.W*.5)*k+s.zw.shape[1]*.5-.5,(y+.5-s.H*.5)*k+s.zw.shape[0]*.5-.5)
        return r
    @ti.kernel
    def light(s,px:ti.f32,T:ti.f32,mx:ti.f32,my:ti.f32,mt:ti.f32,K:ti.f32):
        cz=1/ti.sqrt(1+mt*mt); L=v3(mx*cz,my*cz,mt*cz)
        for j,i in s.Z:
            a=s.A[j,i]; z=s.Z[j,i]*ss(0.,.10,a); occ=0.; d=ti.max(.5,px*.8)
            for k in range(20): # 朝月亮走：云顶有没有更高的东西挡着
                x=i+.5+mx*d/px-.5; y=j+.5-my*d/px-.5; occ=ti.max(occ,sat((s.zat(x,y,px)-z-d*mt)/(.35+.05*d))); d*=1.22
                if d>36.: break
            s.S[j,i]=occ
            i0,i1=ti.max(i-1,0),ti.min(i+1,s.W-1); j0,j1=ti.max(j-1,0),ti.min(j+1,s.H-1); ga,gb=s.Z[j,i1]-s.Z[j,i],s.Z[j,i]-s.Z[j,i0]; gc,gd=s.Z[j0,i]-s.Z[j,i],s.Z[j,i]-s.Z[j1,i]; gx=.5*(ga+gb) if ti.abs(ga)<3. and ti.abs(gb)<3. else (ga if ti.abs(ga)<ti.abs(gb) else gb); gy=.5*(gc+gd) if ti.abs(gc)<3. and ti.abs(gd)<3. else (gc if ti.abs(gc)<ti.abs(gd) else gd); g=v2(gx,gy)/px; q=g.norm(); g*=1./(1+q*.55); n=v3(-g[0],-g[1],1.).normalized()
            lam=sat((n.dot(L)+.16)/1.16); ao=sat(.62+(z-s.zb[j,i])*.10); lit=mix(.55,ti.pow(lam,1.5)*2.25,ss(.25,.95,a))*(1-.86*occ*ss(.25,.9,a)); ao=mix(.8,ao,ss(.2,.9,a))
            p=v2((i+.5-s.W/2)*px,(s.H/2-j-.5)*px); fl=v3(0.,0.,0.); far=0.; rel=s.B[j,i]; th=ss(.05,.9,s.D[j,i])
            for m in range(s.n):
                f=s.f[m]
                if f[0]>1e-4:
                    C=s.cell[m]; w=p-v2(C[0]+f[1]*C[2],C[1]+f[2]*C[2]); r=w.norm()
                    if r<C[2]*3.+60.:
                        sd=ti.cast(f[3],ti.i32); ell=12.+.30*C[2]; h=6.+.060*C[2]; r2=r*(1+.30*noise2(w/(9.+.22*C[2])+3.,sd)); dif=ti.exp(-r2/ell)/ti.sqrt(1+(r2/h)**2*.35)      # 云里多次散射：近处亮成一团，越远越暗，边界不圆
                        lump=.22+1.35*ti.pow(ti.max(.12+.88*rel,0.),2.1)*(.45+.75*ao); shade=mix(1.35,1.,th)*(.75+.35*ss(-.4,.5,n[0]*w[0]*-.05-n[1]*w[1]*.05))
                        ch=ti.pow(ridge2(w/(8.+.05*C[2])+.35*v2(noise2(w/7.,sd+3),noise2(w/7.+4.,sd+4)),sd,5,.55),4.)*ti.exp(-r/(7.+.05*C[2]))*(1. if sd%3!=0 else .15)*(1.3-th)       # 云薄处偶尔看得见分叉的亮芯
                        fl+=f[0]*(v3(.66,.80,1.08)*dif*1.95*lump*shade+v3(1.,.98,1.05)*(ti.exp(-(r/(h*.55))**2)*1.1*lump+ch*2.6)); far+=f[0]*ti.exp(-r/(24.+.55*C[2]))*.060
            body=mix(.42,1.16,ss(.05,1.15,s.D[j,i]))*(.80+.42*rel); lo=(v3(.64,.84,1.09)*lit+v3(.38,.66,1.12)*(.17+.34*ao)*(.75+.25*n[2]))*body; c=lo*.0720*K+fl*.95; s.o[j,i]=v4(c[0],c[1],c[2],a); s.zb[j,i]=far
    def draw(s,out,w,T,m,mt,K,near):
        """把积雨云叠到地球的画面上。m：月亮方位（东、北），K：与周围低云相同的月光倍率，near：0..1"""
        if near<=0: return out
        px=w/1e3/s.W; d=T-s.fl[:,1]; a=np.where(d>=-1e-3,np.exp(-np.maximum(d,0)/.055)+.24*np.exp(-np.maximum(d,0)/.22),0)*s.fl[:,2]; f=np.zeros((s.n,4),np.float32)
        for i in range(s.n):
            k=np.flatnonzero((s.fl[:,0]==i)&(a>2e-4))
            if len(k): j=k[np.argmax(a[k])]; f[i]=[min(a[k].sum(),1.25),s.fl[j,3],s.fl[j,4],int(j)*13%900+100]
        # sh：落在海面上的影子。月亮有大小，云边又薄，十几公里高的云投到海上，影子边缘有一公里宽的半影
        s.f.from_numpy(f); s.height(s.zo,px,T-150.,0.); s.height(s.zw,(w/1e3+2*WIDE)/s.zw.shape[1],T-150.,w/2e3); z=s.Z.to_numpy(); s.zb.from_numpy(lens.blur(z,3.2/px) if 3.2/px>.4 else z); s.light(px,T-150.,float(m[0]),float(m[1]),float(mt),float(K)); o=s.o.to_numpy(); sh=lens.blur(s.S.to_numpy(),.45/px); far=s.zb.to_numpy(); al=o[...,3:]*near; out=out*(1-.55*near*sh[...,None]*(1-al)); out=out+far[...,None]*near*lens.C(.62,.78,1.05)*(.25+np.minimum(out.mean(-1,keepdims=True)*9,1.)); return out*(1-al)+o[...,:3]*al
