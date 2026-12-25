"""信号级联：从膜盘正上方看视紫红质。画面单位纳米。
依据：视紫红质成对排成双排（原子力显微镜，双排间距约 8.4 纳米，同排间距约 3.8 纳米），平均约每平方微米两万多个；激活时第 6 根螺旋外移约 1 纳米；
一个激活的视紫红质先后启动约 16 个转导蛋白，它们裂成两半沿膜散开。抖动、涟漪的幅度与亮度是外观转译。此处比可见光波长小，所以没有颜色。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
LOOK={'cascade':[[0,{'ev':-.35,'contrast':1.2,'sat':1.}],[2,{'ev':-.15,'contrast':1.22,'sat':1.}],[5,{'ev':.2,'contrast':1.22,'sat':1.}],[8,{'ev':.25,'contrast':1.22,'sat':1.}],[10,{'ev':.62,'contrast':1.18,'sat':1.}]]}
def spiral(p0,n,rise=.15,r=.23,ph=0.): a=np.arange(n)*1.745+ph; return np.stack([p0[0]+r*np.cos(a),p0[1]+r*np.sin(a),p0[2]-np.arange(n)*rise],-1)
def curve(P,n): P=np.array(P,float); t=np.linspace(0,1,len(P)); u=np.linspace(0,1,n); from scipy.interpolate import CubicSpline; return CubicSpline(t,P)(u)
HX=np.array([(1.95,.25),(1.25,-.95),(.15,-.55),(.35,-1.75),(-1.15,-1.35),(-1.45,.25),(-.15,.95)])   # 七根跨膜螺旋在胞质面的位置
def opsin(open_): # 残基级的珠子；open_: 激活程度
    h=HX.copy(); h[5]=h[5]*(1+.62*open_)+np.array([-.25,.15])*open_; B=[]
    for i,c in enumerate(h): B.append(spiral((c[0],c[1],.62 if i not in(4,5) else .95),10,ph=i*1.3))
    B+=[curve([(*h[0],.7),(1.75,-.40,.95),(*h[1],.7)],6),curve([(*h[2],.7),(.1,-1.2,1.1),(.5,-1.35,1.1),(*h[3],.7)],9),curve([(*h[4],1.0),(-1.75-.6*open_,-1.0,1.45),(-1.95-.7*open_,-.3,1.40),(*h[5],1.0)],10),curve([(*h[6],.7),(.35,1.55,.62),(1.1,1.75,.50),(1.9,1.65,.45)],12),curve([(1.9,1.65,.45),(1.75,2.05,.7),(1.2,1.95,.85),(.75,1.6,.95),(.45,1.1,1.0)],12)]
    q=np.random.default_rng(11); a=np.arange(16)*2.399963; r=.42*np.sqrt(np.arange(16)+.5); f=np.stack([r*np.cos(a)*1.15,r*np.sin(a)*.95-.25,.52+q.normal(0,.20,16)-.12*r],-1); return np.concatenate(B+[f])   # 最后 16 颗填在螺旋之间，让七根螺旋连成一个实体
def globule(r,seed,n,sq=(1,1,1)): # 球状蛋白：表面残基，黄金螺旋加起伏
    g=np.random.default_rng(seed); i=np.arange(n)+.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**.5)*i; d=np.stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)],-1); w=1+.20*np.sin(d@g.normal(0,3.,3)+g.uniform(0,6))+.14*np.sin(d@g.normal(0,5.,3)); return d*(r*w)[:,None]*np.array(sq)*g.uniform(.86,1.04,(n,1))+g.normal(0,.12,(n,3))
@ti.data_oriented
class Cascade(Shot):
    def setup(s):
        lumen.init(); s.R=Relief(s.W,s.H,2); g=np.random.default_rng(5); s.g=g
        # 膜盘上的分布：几个取向不同的片区，片区里是双排
        seeds=np.array([(0,0,.32),(118,42,1.35),(-126,30,-.5),(70,-98,2.4),(-62,-105,.9),(-30,112,1.9),(205,-60,.1),(-215,-70,1.6),(190,110,.7),(-190,125,2.7)]); M=[]
        for q,(x0,y0,an) in enumerate(seeds):
            i,j=np.meshgrid(np.arange(-26,27),np.arange(-48,49),indexing='ij'); i,j=i.ravel(),j.ravel()
            for m in (0,1):
                u=i*8.4+(4.2 if m else 0); v=j*3.8+(1.9 if m else 0)+i*.35; u=u-(0 if q else 0); x=x0+u*np.cos(an)-v*np.sin(an); y=y0+u*np.sin(an)+v*np.cos(an)
                d=np.hypot(x[:,None]-seeds[None,:,0],y[:,None]-seeds[None,:,1]); ok=(d.argmin(1)==q)&(np.sort(d,1)[:,1]-np.sort(d,1)[:,0]>9)
                nz=np.sin(x*.045+q)+np.sin(y*.052+1.7*q)+.7*np.sin((x+y)*.083+q)+.6*np.sin((x-y)*.11); rf=ok&(nz>.15)&(g.random(len(x))>.16); sc=ok&(g.random(len(x))<.17); keep=rf|sc|(ok&(np.hypot(x,y)<13)); M.append(np.stack([x[keep],y[keep],np.full(keep.sum(),an+(np.pi if m else 0)),np.full(keep.sum(),q)],-1))
        M=np.concatenate(M); M=M[(np.abs(M[:,0])<235)&(np.abs(M[:,1])<140)]; o=np.argmin(np.hypot(M[:,0],M[:,1])); M=np.concatenate([M[o:o+1],np.delete(M,o,0)]); M[:,:2]-=M[0,:2]; M[1:,:2]+=g.normal(0,.48,(len(M)-1,2)); M[1:,2]+=g.normal(0,.38,len(M)-1); s.M=M; s.ph=g.uniform(0,6.28,(len(M),6))
        # 16 个转导蛋白：由近到远先后启动
        k=np.arange(16); s.Gt=5.375*k/15.; wd=np.array([s.ctx.film.width(s.shot['t0']+x)*1e9 for x in s.Gt]); a=k*2.399963+.8; r=np.maximum(4.6+.5*k,.36*wd)*(1+.10*g.uniform(-1,1,16)); s.Gp=np.stack([r*np.cos(a),r*np.sin(a)*.50],-1); s.Ga=g.uniform(0,6.28,16)
        s.al=globule(2.2,3,95,(1.1,.95,.80)); s.be=np.concatenate([globule(2.0,7,85,(1.08,1.08,.62)),curve([(1.6,-1.6,0),(-.4,-2.5,.3),(-2.0,-1.6,0),(-3.0,-.4,-.2)],16)])
        s.atoms=g.normal(0,1,(90*4,7,3)); s.jp=g.uniform(0,6.28,(4096,3)); s.jf=g.uniform(.7,1.5,(4096,3))
    def jit(s,n,T,a,f=9.): i=np.arange(n)%4096; k=(np.arange(n)//4096)*1.7; return a*(np.sin(T*f*s.jf[i]+s.jp[i]+k[:,None])+np.sin(T*f*1.83*s.jf[i][:,::-1]+2*s.jp[i][:,::-1]+k[:,None]))*.7
    def beads(s,t,w):
        T=t+3; lim=w*.5+6; act=float(lens.sm(-.02,.9,t)); M=s.M; vis=(np.abs(M[:,0])<lim)&(np.abs(M[:,1])<lim*.5625+3); vis[0]=True; idx=np.flatnonzero(vis); P=[]; Q=[]
        cl=opsin(0.); n=len(cl); m=M[idx]; ph=s.ph[idx]; an=m[:,2]+.09*np.sin(T*1.7+ph[:,0])+.05*np.sin(T*3.9+ph[:,1]); wx=.22*np.sin(T*1.3+ph[:,2])+.14*np.sin(T*2.9+ph[:,3]); wy=.22*np.sin(T*1.1+ph[:,4])+.14*np.sin(T*3.3+ph[:,5]); wz=.16*np.sin(T*2.1+ph[:,0])
        B=np.broadcast_to(cl,(len(idx),n,3)).copy(); B[0]=opsin(act); B[0,:,:2]*=1+.05*act; B[0,:,2]+=.25*act; ca,sa=np.cos(an)[:,None],np.sin(an)[:,None]; X=m[:,0:1]+wx[:,None]+B[...,0]*ca-B[...,1]*sa; Y=m[:,1:2]+wy[:,None]+B[...,0]*sa+B[...,1]*ca; Z=B[...,2]+wz[:,None]
        C=np.stack([X,Y,Z],-1).reshape(-1,3)+s.jit(len(idx)*n,T,.045); fine=float(1-lens.sm(np.log(16.),np.log(42.),np.log(w))); near=np.zeros(len(idx),bool); near[np.argsort(np.hypot(m[:,0],m[:,1]))[:14]]=True; nr=np.repeat(near,n); rad=np.tile(np.r_[np.full(n-16,.47),np.full(16,.80)],len(idx)); at=np.zeros((len(C),4)); at[:,0]=1.; at[:,1]=np.where(np.arange(len(C))<n,act,0.); at[:,3]=np.repeat(ph[:,0]/6.28,n)
        rad=np.where(nr,rad*(1-.12*fine),rad)
        if fine>.02: # 近处换成原子：每个残基 7 个重原子
            c=C[nr]; k=min(len(c),14*n); c=c[:k]; off=s.atoms[np.arange(k)%len(s.atoms)]; off=off/np.linalg.norm(off,axis=-1,keepdims=True)*(.21+.14*np.arange(7)[None,:,None]/6); c=(c[:,None]+off).reshape(-1,3)+s.jit(k*7,T,.022,16.); P.append(np.concatenate([c,np.full((len(c),1),.255*fine**.5)],-1)); q=np.repeat(at[nr][:k],7,0); q[:,2]=np.tile(np.arange(7)/6,k); Q.append(q)
        P.append(np.concatenate([C,rad[:,None]],-1)); Q.append(at)
        for i in range(16): # 转导蛋白：到场、贴住、裂开、散去
            a=t-s.Gt[i]; come=float(lens.sm(-1.6,-.25,a))
            if a<-1.6 or s.Gt[i]<1.: continue       # 头三个启动时画面还只有几纳米宽，装不下整个转导蛋白，只看得见它们激起的起伏
            sp=max(a,0.); go=6.5*np.sqrt(sp)+3.2*sp; h=s.Ga[i]+.8*np.sin(T*.7+i); d=np.array([np.cos(s.Ga[i]+.7*np.sin(i)),np.sin(s.Ga[i]+.7*np.sin(i))]); lift=1.1*np.sin(np.pi*come)*(1-come); far=s.Gp[i]/(np.hypot(*s.Gp[i])+1e-6)*(1-come)*(.9*w+7.)   # 贴着膜面从画外滑进来，不是凭空长大
            for body,sg,r0 in ((s.al,1.,.80),(s.be,-1.,.74)):
                c_,s_=np.cos(h),np.sin(h); x=body[:,0]*c_-body[:,1]*s_; y=body[:,0]*s_+body[:,1]*c_; off=d*sg*(2.35+go*(1.15 if sg>0 else .8)); wob=np.array([np.sin(T*1.9+i*2+sg),np.cos(T*1.6+i*3+sg)])*.35
                p=np.stack([s.Gp[i,0]+far[0]+off[0]+wob[0]+x,s.Gp[i,1]+far[1]+off[1]+wob[1]+y,body[:,2]+1.75+lift],-1)+s.jit(len(body),T+i,.05); P.append(np.concatenate([p,np.full((len(p),1),r0)],-1)); q=np.zeros((len(p),4)); q[:,0]=2.; q[:,1]=np.exp(-max(a,0)/.9)*(a>0)*(1-np.exp(-max(a,0)/.06)); q[:,3]=i/16; Q.append(q)
        return np.concatenate(P).astype(np.float32),np.concatenate(Q).astype(np.float32)
    @ti.kernel
    def lipids(s,T:ti.f32,k:ti.f32,zr:ti.f32,G:ti.types.ndarray(dtype=ti.f32,ndim=2)):
        R=s.R
        for i,j in R.S:
            p=R.xy(i,j); px=R.px(); u=p+.20*v2(noise3(v3(p*.45,T*1.3),11),noise3(v3(p*.45+7.7,T*1.3),12))+.07*v2(noise3(v3(p*1.6,T*3.),13),noise3(v3(p*1.6+3.3,T*3.),14)); c=hexcell(u/.86,21,.75); lod=sat(1.5-px/.86*2.2); d=v2(c[0],c[1]).norm()
            hd=ti.sqrt(ti.max(1-(d/.62)**2,0.))*.36+.10*(c[3]-.5); f=worley3(v3(u/.30,T*.8),31); lo=sat(1.5-px/.30*2.2); hd+=lo*.10*(1-f[0]*1.6)
            h=(hd*lod+.20*(1-lod))-.42+.30*noise3(v3(p*.11,T*.5),15)+.16*noise3(v3(p*.33,T*.8),16)
            for g in range(16): # 裂开时激起的涟漪
                a=G[g,2]
                if a>0: r=(p-v2(G[g,0],G[g,1])).norm(); e=ti.exp(-a/1.1)*(1-ti.exp(-a/.08)); q=(r-26.*a)/(3.2+7.*a); h+=e*1.1*ti.exp(-q*q)*ti.cos(q*4.2)/(1+r*.02)
            e=ti.exp(ti.max(ti.min((h-zr)/k+70.,86.),-80.)); R.S[i,j]+=e; R.A[i,j]+=e*v4(0.,0.,c[3]*lod+.5*(1-lod),0.)
    @ti.kernel
    def rough(s): # 近处表面由一颗颗重原子的电子云鼓起来，不是光滑的球
        R=s.R
        for i,j in R.Z:
            px=R.px(); w1=sat(1.6-px/.21*2.6); w2=sat(1.6-px/.075*2.6)
            if w1>0. and R.Z[i,j]>-1e8:
                q=v3(R.xy(i,j),R.Z[i,j]); q+=.05*v3(noise3(q/.35,91),noise3(q/.35+5.,92),0.); f=worley3(q/.21,93,.8); g=worley3(q/.105+3.,94,.9); R.Z[i,j]+=w1*.115*(ti.sqrt(ti.max(1-(f[0]/.80)**2,0.))-.55)+w1*.030*(ti.sqrt(ti.max(1-(g[0]/.80)**2,0.))-.55)+w2*.007*noise3(q/.040,95)
    @ti.kernel
    def light(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,G:ti.types.ndarray(dtype=ti.f32,ndim=2),w:ti.f32): # 第一遍：入射光，存进 t1
        R=s.R; L=v3(lx,ly,lz).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); q3=v3(p/.17,R.Z[i,j]/.17); lo=sat(1.6-R.px()/.17*2.5); n=R.N[i,j]+lo*.17*v3(noise3(q3,71)+.6*noise3(q3*2.1,73),noise3(q3+9.1,72)+.6*noise3(q3*2.1+3.,74),0.); m3=v3(p/2.6,0.); l2=sat(1.6-R.px()/.052*2.6); l3=sat(1.6-R.px()/.019*2.6); q4=v3(p/.052,R.Z[i,j]/.052); q5=v3(p/.019,R.Z[i,j]/.019); n+=l2*.20*v3(noise3(q4,77),noise3(q4+4.,78),0.)+l3*.13*v3(noise3(q5,79),noise3(q5+6.,80),0.); far_=ss(60.,200.,w)*(1-sat(R.A[i,j][0])); n+=far_*.20*v3(noise3(v3(p/2.3,0.),81)+.6*noise3(v3(p/6.5,3.),82),noise3(v3(p/2.3,5.),83)+.6*noise3(v3(p/6.5,8.),84),0.); n=(n+.06*v3(noise3(m3,75),noise3(m3+5.,76),0.)).normalized(); R.N[i,j]=n; dif=sat((n.dot(L)+.30)/1.30); g=0.
            for q in range(16):
                a=G[q,2]
                if a>0: r=(p-v2(G[q,0],G[q,1])).norm(); u=(r-26.*a)/(3.2+7.*a); g+=ti.exp(-a/1.1)*(1-ti.exp(-a/.08))*(ti.exp(-u*u)*.55+.8*ti.exp(-(r/6.)**2-a/.25))
            R.t1[i,j]=dif*(.03+.97*R.sh[i,j])*2.5+(.16+.12*n[1])*R.ao[i,j]+g*.55*R.ao[i,j]
    @ti.kernel
    def shade(s,lx:ti.f32,ly:ti.f32,lz:ti.f32,w:ti.f32,zb:ti.f32):
        R=s.R; L=v3(lx,ly,lz).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for i,j in R.Z:
            n=R.N[i,j]; A=R.A[i,j]; prot=sat(A[0]); g=sat(A[0]-1.); al=mix(.17,.33,prot)*mix(1.,1.22,g)*(.74+.44*A[3])*(1+.35*sat(A[1])); irr=mix(R.t1[i,j],R.th[i,j],mix(.50,.42,prot)); dp=sat((R.Z[i,j]-zb)/3.4); fog=mix(.30,.12,ss(12.,5.,w))+mix(.70,.88,ss(12.,5.,w))*dp
            sp=ti.pow(ti.max(n.dot(Hv),0.),38.)*.42*R.sh[i,j]+ti.pow(1-n[2],3.)*.26*R.ao[i,j]; e=al*irr*fog*(.55+.45*R.ao[i,j])+sp*mix(.25,1.,prot); e+=.05*sat(A[1])*prot; u=R.xy(i,j); l3=sat(1.6-R.px()/.03*2.6); e*=1+l3*.20*(noise3(v3(u/.030,R.Z[i,j]/.030),85)+.7*noise3(v3(u/.085,R.Z[i,j]/.085),86)); e*=1+(1-prot)*ss(50.,160.,w)*(.34*fbm3(v3(u/38.,1.),87,4,.6)+.26*noise3(v3(u/1.6,2.),88))
            p=R.xy(i,j)/w; v=e*(1.06-.55*p.dot(p)); R.C[i,j]=v3(v*.985,v,v*1.02)
    def frame(s,t,w):
        nm=w*1e9; R=s.R; k=.105+.12*float(lens.sm(np.log(4.),np.log(60.),np.log(nm)))+.17*float(1-lens.sm(np.log(4.5),np.log(14.),np.log(nm))); zr=4.2; R.begin(nm); P,Q=s.beads(t,nm); R.soft_spheres(P,Q,k,zr)
        G=np.zeros((16,3),np.float32); G[:,:2]=s.Gp; G[:,2]=t-s.Gt; s.lipids(t+3,k,zr,G); R.resolve(k,zr); s.rough(); R.normals(1.); L=(-.78,.50,.62); q=np.hypot(L[0],L[1]); u=nm/1920
        R.shadow(L[0]/q,L[1]/q,L[2]/q*.72,min(7.,nm*.35),.30,26); R.occlude(max(.12,2.5*u),min(4.5,nm*.3),5,1.35); s.light(*L,G,nm); R.th.copy_from(R.t1); R.blur(R.th,.55/nm*R.W if nm<200 else .55/nm*R.W); s.shade(*L,nm,-.8)
        x=R.out(zf=1.0,rng=2.6,cmax=7.*s.K*float(lens.sm(np.log(60.),np.log(5.),np.log(nm)))+.0,free=.7); return x.astype(np.float32)
make=Cascade
