"""神经电信号：焦点从视杆前移到神经节细胞层，画面单位微米。树突交叠成网，轴突成束汇向视神经。
骨架见 sims/neurons.py。组织本身几乎透明，只靠侧光和厚度显形；沿神经前进的电信号本来没有光，这里转译成一粒很淡的暖白，速度也放慢了。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
LOOK={'neurons':[[0,{'ev':.9,'contrast':1.2,'sat':1.02}],[2.5,{'ev':.65,'contrast':1.2,'sat':1.0}],[7,{'ev':.5,'contrast':1.2,'sat':1.0}]]}
SIMS={'neurons':{'script':'sims/neurons.py','args':['{cache}/neurons.npz'],'makes':'neurons.npz'}}
@ti.data_oriented
class Neurons(Shot):
    def setup(s):
        lumen.init(); s.R=Relief(s.W,s.H,2); d=np.load(s.ctx.cache/'neurons.npz'); s.seg,s.so=d['seg'],d['soma']; g=np.random.default_rng(3); s.t0=np.full(256,99.,np.float32); n=int(s.seg[:,10].max())+1; r=g.uniform(0,1,n); s.t1=np.full(256,99.,np.float32); s.t1[:n]=np.where(r<.55,.2+4.6*r,99.); s.t1[0]=.35; q=s.seg; m=q[:,4]*.901-q[:,5]*.433
        for i in range(n): # 与配乐对拍：5.5 秒时，各条轴突里的脉冲同时汇到画面右下、通向视神经的那一束里
            k=np.flatnonzero(q[:,10]==i)
            if len(k)==0: continue
            k=k[np.argmin(np.abs(m[k]-560.)+.25*np.abs(q[k,4]*.433+q[k,5]*.901))]; s.t0[i]=5.5-(q[k,8]+330.)/620.+g.normal(0,.05)
        s.tf=ti.field(ti.f32,256); s.tf.from_numpy(s.t0); s.tg=ti.field(ti.f32,256); s.tg.from_numpy(s.t1); s.E=ti.field(ti.f32,(s.R.H,s.R.W))
    @ti.func
    def pulse(s,u,t): # u: 路程，t: 该细胞启动后的时间；一串三个脉冲
        r=0.
        for k in range(3): c=-330.+620.*(t-.42*k); x=u-c; r+=ti.exp(-(x/(20. if x>0 else 58.))**2)*(1. if t-.42*k>0 else 0.)
        return r
    @ti.kernel
    def bend(s,T:ti.f32,P:ti.types.ndarray(dtype=ti.f32,ndim=2),n:ti.i32,m:ti.i32): # 活组织里极轻微的漂动
        for i in range(n):
            for k in range(m): q=v3(P[i,4*k],P[i,4*k+1],0.)/140.; P[i,4*k]+=1.6*noise3(q+v3(0.,0.,T*.16),121); P[i,4*k+1]+=1.6*noise3(q+v3(5.,3.,T*.16),122)
    @ti.kernel
    def shade(s,t:ti.f32,w:ti.f32):
        R=s.R; L=v3(-.68,.55,.70).normalized(); Hv=(L+v3(0.,0.,1.)).normalized(); T=t+3
        for i,j in R.Z:
            p=R.xy(i,j); A=R.A[i,j]; z=R.Z[i,j]; on=1. if z>-59.9 else 0.
            # 背景：已经失焦的视杆与反光膜
            b=fbm3(v3(p/2./17.*.34,1.),114,4); g=fbm3(v3(p/38.,T*.05),123,4,.6); c=hexcell(p/2.,40,.30); gr=(rnd2(ti.cast(c[3]*9e4,ti.i32),7,8)-.5)*sat(1.6-R.px()*1.2); bg=mix(v3(.020,.135,.140),v3(.045,.175,.110),sat(.5+.6*b))*(.70+.36*g+.10*gr); bg=bg*(.72+.28*R.ao[i,j])*mix(1.,.72,1-R.sh[i,j])
            e=0.; col=bg
            if on>0:
                n=R.N[i,j]; q=v3(p,z)/5.; n=(n+.12*v3(noise3(q,124),noise3(q+7.,125),0.)).normalized(); soma=ss(6.,10.,A[2]); r=A[2]; thick=1-ti.exp(-(r*n[2]*.62+.30)); dif=sat((n.dot(L)+.40)/1.40)*(.18+.82*R.sh[i,j]); al=mix(v3(.62,.46,.38),v3(.70,.50,.42),A[3]); gran=1+soma*(.32*noise3(q*2.2,126)+.22*noise3(q*4.6,127)); ir=mix(dif,R.th[i,j],.35)
                body=al*(ir*1.15*gran+.13*R.ao[i,j])+bg*1.7*n[2]*(1-.6*soma); fd=sat(r/(1.5*R.px())); edge=ti.pow(1-n[2],2.2)*fd*fd; gr2=.5+.5*noise3(v3(A[0]*.16,A[1]*3.,p.dot(v2(.3,.2))),129); al2=sat(thick*(.62+.20*gr2)+edge*.34)*(.22+.78*fd); col=mix(bg,body,al2)+edge*v3(.50,.44,.38)*.34*(.25+.75*dif)
                col+=ti.pow(ti.max(n.dot(Hv),0.),44.)*R.sh[i,j]*.38*fd*v3(1.,.95,.88)*(.4+.6*soma)
                id=ti.cast(ti.round(A[1]),ti.i32); ib=ti.max(ti.min(id,255),0); pu=0.; sm_=0.
                for w_ in ti.static(range(2)):
                    a=t-(s.tf[ib] if w_==0 else s.tg[ib]); pu+=(1. if w_==0 else .55)*(s.pulse(A[0],a) if ti.abs(A[1]-id)<.2 else 0.); sm_+=ti.exp(-((a-.50)/.16)**2)+ti.exp(-((a-.92)/.16)**2)+ti.exp(-((a-1.34)/.16)**2)
                pu=pu*(1-soma)+soma*sm_*.22; e=pu*(.5+.5*n[2])*(.22+.78*fd); col+=e*v3(1.25,.98,.70)*.62
            s.E[i,j]=e; u=p/w; R.C[i,j]=col*(1.06-.5*u.dot(u))
    @ti.kernel
    def deeper(s): # 空处给背景一个深度，供景深使用
        for I in ti.grouped(s.R.Z):
            if s.R.Z[I]<-1e8: s.R.Z[I]=-60.
    @ti.kernel
    def irr(s):
        R=s.R; L=v3(-.68,.55,.70).normalized()
        for I in ti.grouped(R.Z): R.th[I]=sat((R.N[I].dot(L)+.4)/1.4)*(.18+.82*R.sh[I]) if R.Z[I]>-1e8 else 0.
    def frame(s,t,w):
        u=w*1e6; R=s.R; R.begin(u); T=t+3; k=.55; zr=24.; G=s.seg; m=(np.minimum(G[:,0],G[:,4])<u/2+30)&(np.maximum(G[:,0],G[:,4])>-u/2-30)&(np.minimum(G[:,1],G[:,5])<u*.2813+30)&(np.maximum(G[:,1],G[:,5])>-u*.2813-30); G=G[m]
        P=G[:,:8].copy(); s.bend(T,P,len(P),2); br=(G[:,10]%7)/7; Q=np.stack([G[:,8],G[:,10],G[:,3],br,G[:,9],G[:,10],G[:,7],br],-1).astype(np.float32); R.soft_caps(P,Q,k,zr,1.5,.7,1)
        O=s.so[(np.abs(s.so[:,0])<u/2+30)&(np.abs(s.so[:,1])<u*.2813+30)]; P=O[:,:4].copy(); s.bend(T,P,len(P),1); Q=np.stack([O[:,4],O[:,5],O[:,3],(O[:,5]%7)/7],-1).astype(np.float32); R.soft_spheres(P,Q,k,zr); R.resolve(k,zr); s.deeper(); R.normals(.8); R.shadow(-.777,.629,.80,min(46.,u*.1),1.5,24); R.occlude(max(1.6,2.2*u/1920),min(26.,u*.07),4,1.1); s.irr(); R.blur(R.th,2.6/u*R.W)
        s.mark(); s.shade(t,u); foc=float(lens.sm(-.4,1.1,t)); im=R.out(zf=-34.+36.*foc,rng=34.,cmax=13.*s.K*(300./u)**.35,free=5.); E=s.E.to_numpy().reshape(s.H,2,s.W,2).mean((1,3)); im=im+(lens.blur(E,.0035*s.W)*.30+lens.blur(E,.013*s.W)*.34)[...,None]*np.array([1.2,.92,.64],np.float32); return im.astype(np.float32)
    @ti.kernel
    def mark(s): # deeper() 之后恢复“空处”的记号给着色用
        for I in ti.grouped(s.R.Z):
            if s.R.Z[I]<-59.9: s.R.A[I]=v4(0.,-1.,0.,0.)
make=Neurons
