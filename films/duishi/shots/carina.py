"""船底座星云的“宇宙悬崖”。左上方画外的年轻星团用紫外辐射侵蚀一堵巨大的气体墙：表面被电离，像水汽一样升腾；密处挡住光，留下山脊和尖柱。
尘埃半透明，透得出后面密密麻麻的恒星。特写按近红外拍摄：尘埃琥珀到红褐，电离气体青白到钢蓝。
镜头在银河系外侧，看到的是这堵墙的另一侧，形状按同样的质地重建，不照抄照片。银幕 1 秒约 1 万年。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.lens import C, bbody; from shortkit.stage import Shot
from shortkit.tix import *; from rnoise import *; from neb_volume import NebVol, clarity; from neb_disc import Disc, starfield, POS, LY; from closeup import Closeup, defocus
LOOK={'carina':{'ev':.25,'contrast':1.14,'sat':1.10}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'}}
sm=lambda a,b,x:float(lens.sm(a,b,x))
@ti.data_oriented
class Cliffs(NebVol):
    STEPS=100; FINE=.55
    @ti.func
    def wall(s,p,T): # 崖顶高度：大起伏 + 尖柱。x、z 为水平方向（光年）
        x=p[0]; z=p[2]; h=-1.2+1.9*fbm2(v2(x*.085+.3,z*.11+4.),201,3)-.022*x*x*.35+1.35*ti.sin(x*.21+.9)
        a=ridge2(v2(x*.20+.35*fbm2(v2(x*.3,z*.3),205,2),z*.24+1.7),203,3,.5); return h+2.6*a*a*a-.8-.012*T
    @ti.func
    def rho(s,p,T,px):
        w=v3(fbm3(p*.16,211,4),fbm3(p*.16+v3(5.,2.,1.),213,4),fbm3(p*.16+v3(1.,8.,3.),215,4)); q=p+w*v3(1.5,1.1,1.5); H=s.wall(q,T); y=H-q[1]
        s1=v3(q[0]*.42,q[1]*.13,q[2]*.42); st=ridge3(s1+w*.35,217,4,.55)      # 指向光源的竖直沟槽
        b=ridge3(p*v3(.13,.17,.13)+w*.8+v3(2.,0.,0.),221,5,.55); d=ss(-.10,.24,y+1.05*(st-.42)+.35*(b-.5))*(.42+.55*b+.35*st)
        d*=1-.80*ss(.50,.90,b)*ss(1.2,3.6,y); d+=.16*ss(.2,3.5,y)
        f=q-v3(-6.2,2.1+.1*fbm2(v2(T*.02,0.),9,2),1.2); fl=ti.exp(-((f[0]/.55)**2+(f[1]/.38)**2+(f[2]/.6)**2))*1.4+ti.exp(-(((q[0]-5.1)/.42)**2+((q[1]-1.55)/.5)**2+((q[2]-.5)/.5)**2))*1.2     # 被剥离出来的小云团
        return (d+fl)*ti.exp(-(p[2]/5.6)**4)
    @ti.func
    def glow(s,p,T,px,fw): # 崖面蒸发出来的电离气体：贴着表面最亮，往上散开成一缕缕
        y=p[1]-s.wall(p,T); r=v3(0.,0.,0.)
        if y>-.6:
            a=fbm3l(v3(p[0]*.55+.25*p[1],p[1]*.16-T*.02,p[2]*.5),231,px*.55,6,.58); b=.5+.5*fbm3l(p*.23+v3(0.,-T*.012,3.),235,px*.23,6,.55); v=ss(-.6,.25,y); r=v3(.085,.150,.205)*(ti.exp(-y/1.15)*sat(.45+1.5*a)*2.3*v+ti.exp(-y/4.8)*b*b*1.15*v+.10*b*v)+v3(.30,.27,.22)*ti.exp(-ti.max(y,0.)/.22)*v*.55
        return r
class Carina(Shot):
    def setup(s):
        lumen.init(); s.d=Disc(s.ctx); s.v=Cliffs(s.W,s.H,s.K,depth=.62); s.cu=Closeup(size=16*LY,width=[(-.6,11.*LY),(6.6,23*LY)],place=[(-.6,0.,0.),(6.6,0.,0.)],show=(-.8,-.5),home=(6.6,8.1),flux=2.2,spark=(1.,.80,.62))
        r=np.random.default_rng(3); s.jet=[(-3.1,-1.1,38,.55),(4.4,-2.0,152,.42),(1.4,-3.3,75,.36),(7.2,-.9,20,.30),(-7.6,-3.0,120,.33)]
    def close(s,q,t):
        W,H,K=s.W,s.H,s.K; fw=q.width/LY; ox,oy=(W/2-q.cx)/W*fw,(q.cy-H/2)/W*fw+.35
        L=[(-7.,21.,8.,1.55,(.86,.96,1.10),30.),(15.,17.,10.,.62,(1.,.95,.95),26.)]
        im,tr=s.v.render(fw,t,L,sg=84*fw/14,amb=.55,ion=.55,er=.62,det=1.25,cx=ox,cy=oy,ms=.10); im=clarity(im,tr,W,.6)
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
