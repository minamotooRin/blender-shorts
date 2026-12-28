"""船底座星云的“宇宙悬崖”。左上方画外的年轻星团用紫外辐射侵蚀一堵巨大的气体墙：表面被电离，像水汽一样升腾；密处挡住光，留下山脊和尖柱。
尘埃半透明，透得出后面密密麻麻的恒星。特写按近红外拍摄：尘埃琥珀到红褐，电离气体青白到钢蓝。
镜头在银河系外侧，看到的是这堵墙的另一侧，形状按同样的质地重建，不照抄照片。银幕 1 秒约 1 万年。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.lens import C, bbody; from shortkit.stage import Shot
from shortkit.tix import *; from rnoise import *; from neb_volume import clarity; from neb_tex import Tex3; from neb_disc import Disc, starfield, POS, LY; from closeup import Closeup, defocus
LOOK={'carina':{'ev':.25,'contrast':1.14,'sat':1.10}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'}}
sm=lambda a,b,x:float(lens.sm(a,b,x))
PIL=[ # 尖柱：柱脚 x、z，柱高，柱头半径，柱脚半径，倾斜（朝向光源）
(-3.55,-2.6,2.35,.20,.62,-.30),(-2.75,-3.1,1.45,.13,.42,-.26),(1.05,-3.4,1.75,.15,.55,-.34),(7.4,-2.0,1.9,.17,.55,-.38),(-8.3,-2.2,1.7,.18,.55,-.2)]
@ti.data_oriented
class Cliffs:
    """电离锋面。网格里存的是“离锋面多远”（光年，正为尘埃一侧），逐像素行进时再加细节，所以边缘锐到像素；离锋面远的地方步子大，进了尘埃步子小。
    锋面朝镜头一侧倾斜，下半幅看到的是被光从上方扫过的坡面：大空腔、圆峰、小起伏三级。紧贴锋面是被激波压密的薄壳，里面稀薄、半透明。"""
    NL=2; D=12.
    def __init__(s,W,H,K):
        s.W,s.H=W,H; n=int(300*float(np.clip(K,.5,1.3))); s.sh=(n,int(n*.62),int(n*.40)); s.hs=tuple(v//2 for v in s.sh); s.d=ti.field(ti.f32,s.sh); s.l=ti.Vector.field(2,ti.f32,s.hs); s.t=Tex3(); s.im=ti.Vector.field(3,ti.f32,(H,W)); s.tr=ti.Vector.field(3,ti.f32,(H,W)); s.pl=ti.field(ti.f32,(len(PIL),6)); s.pl.from_numpy(np.array(PIL,np.float32))
    @ti.func
    def bump(s,n,e): return ti.sqrt(n*n+e*e)-e
    @ti.func
    def ridge(s,x,z): # 崖顶线：左肩、中间的豁口、右边的大圆丘；越靠近镜头越低
        return -.55+1.75*ti.exp(-((x-4.6)/2.7)**2)+.75*ti.exp(-((x+4.6)/2.4)**2)-.75*ti.exp(-((x+.4)/1.7)**2)-.0045*x*x+.7*noise2(v2(x*.33+1.3,z*.30),201)-.70*(z+3.4)-.028*(z+3.4)**2
    @ti.func
    def front(s,p,T): # 离锋面的距离，尘埃一侧为正
        w=v3(fbm3(p*.21,211,3),fbm3(p*.21+v3(5.,2.,1.),213,3),fbm3(p*.21+v3(1.,8.,3.),215,3)); q=p+w*v3(1.25,.80,1.25); a=v3(q[0]+.25*q[1],q[1]*.62,q[2])   # 沿光线方向略微拉长
        f=s.ridge(q[0],q[2])-.010*T-q[1]
        c=1-s.bump(noise3(turn(a*.42,1)+v3(.7,1.9,.3),221),.10)*1.7; f+=1.25*(c*c-.55)                    # 空腔：凹面相交成脊
        f+=1.15*s.bump(noise3(turn(a*.95,2)+v3(3.1,.4,2.2),223),.10)-.30                                    # 圆峰
        f+=.52*s.bump(noise3(turn(a*2.3,3)+v3(1.7,5.2,.6),225),.08)-.13
        for i in range(s.pl.shape[0]): # 尖柱：向上收细，顶着一个圆头
            x,z,h,r1,r0,k=s.pl[i,0],s.pl[i,1],s.pl[i,2],s.pl[i,3],s.pl[i,4],s.pl[i,5]; y0=s.ridge(x,z)-.45; u=(p[1]+w[1]*.25-y0)/h; o=v2(p[0]+w[0]*.55-x-k*u*h*.55,p[2]+w[2]*.5-z); e=ti.max(u-1.,0.)*h
            r=r0*(1-sat(u))**1.7+r1*(.62+.38*ss(.55,.95,u)); g=r-ti.sqrt(o.dot(o)+e*e); g=ti.select(u<-.2,-9.,g*1.0); m=.16; t=sat(.5+.5*(g-f)/m); f=mix(f,g,t)+m*t*(1-t)
        e3=p-v3(5.24,-.08,-1.68); f-=.45*ti.exp(-e3.dot(e3)/.14)      # 去掉崖面前一小团孤立的絮
        return f-4.*ss(4.4,6.,p[2])
    @ti.func
    def rho(s,f,p): b=.5+.5*fbm3(p*.33,231,2); return 1.9*ti.exp(-((f-.11)/.10)**2)+ss(.0,.35,f)*(.10+.62*b*b)
    @ti.func
    def samp(s,f,q):
        n=ti.Vector([f.shape[0],f.shape[1],f.shape[2]]); x=q*n-.5; i=ti.floor(x); w=x-i; I=ti.max(ti.min(i.cast(ti.i32),n-1),0); J=ti.max(ti.min(i.cast(ti.i32)+1,n-1),0)
        a=mix(f[I[0],I[1],I[2]],f[I[0],I[1],J[2]],w[2]); b=mix(f[I[0],J[1],I[2]],f[I[0],J[1],J[2]],w[2]); c=mix(f[J[0],I[1],I[2]],f[J[0],I[1],J[2]],w[2]); d=mix(f[J[0],J[1],I[2]],f[J[0],J[1],J[2]],w[2]); return mix(mix(a,b,w[1]),mix(c,d,w[1]),w[0])
    @ti.func
    def box(s,fw): return v3(fw*1.12,fw*1.12*.62,s.D)
    @ti.kernel
    def fill(s,fw:ti.f32,T:ti.f32,cx:ti.f32,cy:ti.f32):
        n=ti.Vector(s.sh); B=s.box(fw)
        for I in ti.grouped(s.d): s.d[I]=s.front(((I.cast(ti.f32)+.5)/n-.5)*B+v3(cx,cy,0.),T)
    @ti.kernel
    def light(s,fw:ti.f32,cx:ti.f32,cy:ti.f32,lx:ti.f32,ly:ti.f32,lz:ti.f32,kx:ti.f32,ky:ti.f32,kz:ti.f32,sg:ti.f32):
        """平行光：两组方向，光深沿光线累加；网格外按没有尘埃处理"""
        n=ti.Vector(s.hs); B=s.box(fw); c=v3(cx,cy,0.)
        for I in ti.grouped(s.l):
            p=((I.cast(ti.f32)+.5)/n-.5)*B; o=v2(0.,0.)
            for k in range(2):
                L=ti.select(k==0,v3(lx,ly,lz),v3(kx,ky,kz)); tau=0.; t=.03; dt=.07
                for j in range(26):
                    q=(p+L*(t+dt*.5))/B+.5
                    if q[1]>1. or q[0]<0. or q[0]>1. or q[2]<0. or q[2]>1.: break
                    f=s.samp(s.d,q); tau+=(1.9*ti.exp(-((f-.11)/.10)**2)*.8+ss(0.,.35,f)*.30)*dt; t+=dt; dt*=1.12
                o[k]=tau*sg
            s.l[I]=o
    @ti.kernel
    def march(s,fw:ti.f32,T:ti.f32,sg:ti.f32,cx:ti.f32,cy:ti.f32,N:ti.i32):
        B=s.box(fw); px=fw/s.W; hd=sat(1.7-px*30.)
        for y,x in s.im:
            j=ti.math.fract(52.9829189*ti.math.fract(.06711056*x+.00583715*y)); P=v2((x+.5)/s.W-.5,(s.H/2-y-.5)/s.W)*fw; Tr=v3(1.,1.,1.); C=v3(0.,0.,0.); g2=P+v2(cx,cy); z=s.D/2; mn=ti.max(px*1.4,.028); dz=.35*(.2+.8*j); f0=-9.
            st0=s.t.at(v3(g2[0]*.16+g2[1]*.05,g2[1]*.10-T*.012,.37))      # 大尺度的明暗。细节噪声沿视线方向拉长：看不出来，却能用更大的步子
            for k in range(N):
                z-=dz
                if z<-s.D/2: break
                p=v3(P[0],P[1],z); q=p/B+.5; f=s.samp(s.d,q); g=p+v3(cx,cy,0.)
                if f>-.75:
                    e2=v2(.42,0.)
                    e1=s.t.at(v3(g[0]*.97+g[1]*.26,g[1]*.75-g[0]*.2,g[2]*.62+1.7)*.62); f+=(.30*(e1[0]-.42)+.10*e1[1])*(.35+.65*ss(-.40,.05,f))
                    if f>-.25: e2=s.t.at(v3(g[0]*.80-g[1]*.52,g[1]*.70+g[0]*.6,g[2]*.30+g[0]*.10)*2.9); f+=(.17*(e2[0]-.42)+.035*e2[1])*hd
                    if f>-.10:
                        L=s.samp(s.l,q); b=.5+.5*st0[1]; df=f-f0; df=ti.select(ti.abs(df)<.004,.004,df); sh=(ti.tanh((f-.10)/.075)-ti.tanh((f0-.10)/.075))/df*.075; dt=(1.55*sh+ss(0.,.35,f)*(.04+.80*e1[0]*b+.75*ti.pow(e2[0],2.)*b))*sg*dz; a=v3(1-ti.exp(-dt*.50),1-ti.exp(-dt),1-ti.exp(-dt*1.75)); l1=ti.exp(-L[0]); l2=ti.exp(-L[1]); m1=ti.exp(-L[0]*.22); m2=ti.exp(-L[1]*.22)
                        lo=ss(-6.2,.4,g[1]); l1*=.16+.84*lo; m1*=.30+.70*lo
                        src=l1*mix(v3(.95,.50,.22),v3(1.05,.80,.56),l1*l1)*.62+l2*v3(.62,.30,.15)*.13+m1*v3(.31,.128,.040)*.36+m2*v3(.22,.090,.038)*.10+v3(.012,.0066,.0036)
                        C+=Tr*a*src; Tr*=1-a; C+=Tr*v3(.62,.80,.86)*((ti.tanh(f/.045)-ti.tanh(f0/.045))/df*.045*l1*dz*1.3)
                        if Tr[0]<.012: break
                if f<.05: # 从锋面蒸发出来的电离气体：贴着表面最亮，一缕缕向上剥离，再散成均匀的蓝雾
                    s1=s.t.at(v3(g[0]*.62+.22*g[1]+.25*st0[1],g[1]*.34+.35*st0[0]-T*.022,g[2]*.45+3.)); s2=ti.pow(sat(s1[0]*1.15),3.)*(.12+.88*ss(-4.6,-.6,g[1]))
                    C+=Tr*(v3(.115,.170,.205)*(ti.exp(f/.30)*.20+ti.exp(f/1.05)*(.02+1.05*s2))+v3(.034,.086,.130)*(ti.exp(f/3.0)*.11*(.5+1.*st0[0])))*dz
                f0=f; dz=ti.max(mn,ti.min(ti.max(-f*.28,ti.select(f>.42,.13,0.)),.42))
            s.im[y,x]=C; s.tr[y,x]=Tr
    def render(s,fw,T,L1,L2,sg,cx,cy):
        a,b=[np.array(v,float)/np.linalg.norm(v) for v in (L1,L2)]; s.fill(fw,T,cx,cy); s.light(fw,cx,cy,*a,*b,sg); s.march(fw,T,sg,cx,cy,260); return s.im.to_numpy(),s.tr.to_numpy()
class Carina(Shot):
    def setup(s):
        lumen.init(); s.d=Disc(s.ctx); s.v=Cliffs(s.W,s.H,s.K); s.cu=Closeup(size=16*LY,width=[(-.6,11.*LY),(6.6,23*LY)],place=[(-.6,0.,0.),(6.6,0.,0.)],show=(-.8,-.5),home=(6.6,8.1),flux=2.2,spark=(1.,.80,.62))
        r=np.random.default_rng(3); s.jet=[(-3.1,-1.1,38,.55),(4.4,-2.0,152,.42),(1.4,-3.3,75,.36),(7.2,-.9,20,.30),(-7.6,-3.0,120,.33)]
    def close(s,q,t):
        W,H,K=s.W,s.H,s.K; fw=q.width/LY; ox,oy=(W/2-q.cx)/W*fw,(q.cy-H/2)/W*fw+.35
        im,tr=s.v.render(fw,t,(-.34,.80,-.55),(.45,.75,.45),4.2,ox,oy); im=clarity(im,tr,W,.35)
        o=starfield(np.zeros_like(im),fw,np.dstack([tr,np.ones((H,W),np.float32)]),seed=37,gain=2.3,K=K,cx=ox,cy=oy,dens=7,front=.10,smax=.8,blue=.7); o=o+im+C(.003,.0042,.0066)
        for x,y,a,l in s.jet: # 新生恒星的喷流：细直的一线和两端的弓形激波，边缘泛红
            X=(x-ox)/fw*W+W/2; Y=H/2-(y-oy)/fw*W; a=np.radians(a); n=26; u=np.linspace(-1,1,n); g=(.35+.65*(.5+.5*np.sin(u*17+t*.7)))*(1-abs(u))**.5; dx,dy=np.cos(a)*l/fw*W,-np.sin(a)*l/fw*W; c=C(1.15,.62,.42)*(g*g*1.3*K*K)[:,None]; lens.stars(o,X+dx*u,Y+dy*u,c,.7*max(K,.6)); lens.stars(o,[X],[Y],[C(1.,.75,.5)*9*K*K],1.0*max(K,.6))
            for e in (-1,1): b=np.linspace(-1,1,13); bx,by=X+e*dx*(1.06-.10*b*b)-dy*b*.11,Y+e*dy*(1.06-.10*b*b)+dx*b*.11; lens.stars(o,bx,by,C(.95,.70,.62)*((1-b*b)*.9*K*K)[:,None],.8*max(K,.6))
        g=lens.grid(W,H,fw,ox,oy); e=np.sqrt((g[0]/13.)**2+((g[1]+.5)/7.6)**2); cv=1-lens.sm(.72,1.12,e)*sm(0,.12,q.u); k=lens.sm(.02,.4,q.u); return o,cv*(1-tr.mean(-1)*k)*(1-sm(.10,.55,q.u)),k,cv[...,None]
    def frame(s,t,w):
        T=s.shot['t0']+t; x,y=POS['carina']; q=s.cu.at(t,w,(x*LY,y*LY),s.W,s.H,s.ctx.fps); 
        m=s.d.draw(w,T) if q is None or q.u>0 else np.zeros((s.H,s.W,3),np.float32)
        if q is None or q.done: return cluster(m,w,s.K,(x,y))
        col,cov,k,mk=s.close(q,t); a=q.alpha*(1-sm(.78,1.,q.u)); main=defocus(cluster(m,w,s.K,(x,y),sm(.7,1.,q.u)),6*s.K*q.focus,1-.4*q.focus); cov=(cov*a)[...,None]; sec=col*cov*(1-k)+np.maximum(col-C(.003,.0042,.0066),0)*a*k*mk; return main*(1-cov)+sec
def cluster(o,w,K,p,g=1.):
    H,W=o.shape[:2]; fw=w/LY; X=(p[0]/fw+.5)*W; Y=H/2-p[1]/fw*W
    if g<=0 or abs(X-W/2)>W or abs(Y-H/2)>H: return o
    r=110/fw*W; f=g*(2.4e20/w)**.8; lens.stars(o,[X],[Y],[C(1.,.62,.45)*150*K*K*f],max(2.6*r,1.)); lens.stars(o,[X],[Y],[C(.72,.90,1.15)*60*K*K*f],max(.9*r,.8)); lens.stars(o,[X],[Y],[C(.85,.95,1.1)*14*K*K*f],.8*max(K,.6)); return o
make=Carina
