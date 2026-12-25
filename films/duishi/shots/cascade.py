"""信号级联：从膜盘正上方看视紫红质。画面单位纳米。
依据：视紫红质成对排成双排（原子力显微镜，双排间距约 8.4 纳米，同排间距约 3.8 纳米），平均约每平方微米两万多个；激活时第 6 根螺旋外移约 1 纳米；
一个激活的视紫红质先后启动约 16 个转导蛋白，它们裂成两半沿膜散开。抖动、涟漪的幅度与亮度是外观转译。此处比可见光波长小，所以没有颜色。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
LOOK={'cascade':[[0,{'ev':-.35,'contrast':1.2,'sat':1.}],[2,{'ev':-.38,'contrast':1.22,'sat':1.}],[3.6,{'ev':-.18,'contrast':1.22,'sat':1.}],[5,{'ev':.15,'contrast':1.22,'sat':1.}],[8,{'ev':.25,'contrast':1.22,'sat':1.}],[10,{'ev':.62,'contrast':1.18,'sat':1.}]]}
def spiral(p0,n,rise=.15,r=.23,ph=0.): a=np.arange(n)*1.745+ph; return np.stack([p0[0]+r*np.cos(a),p0[1]+r*np.sin(a),p0[2]-np.arange(n)*rise],-1)
def curve(P,n): P=np.array(P,float); t=np.linspace(0,1,len(P)); u=np.linspace(0,1,n); from scipy.interpolate import CubicSpline; return CubicSpline(t,P)(u)
HX=np.array([(1.95,.25),(1.25,-.95),(.15,-.55),(.35,-1.75),(-1.15,-1.35),(-1.45,.25),(-.15,.95)])   # 七根跨膜螺旋在胞质面的位置
def dart(n,box,seed,d0): # 投点：彼此至少相隔 d0，疏密自然，不成格子
    g=np.random.default_rng(seed); o=[]
    for p in g.uniform(-1,1,(n*30,2))*box:
        if (p[0]/box[0])**2+(p[1]/box[1])**2<1 and all((p[0]-q[0])**2+(p[1]-q[1])**2>d0*d0 for q in o): o.append(p)
        if len(o)==n: break
    return np.array(o)
def opsin(open_,v=0): # 残基级的表面：(x,y,z,r)。open_: 激活程度；v: 第几种构象（螺旋的倾斜、环的走向、尾巴的位置都不同）
    g=np.random.default_rng(40+v); h=HX*(1+g.normal(0,.05,2))+g.normal(0,.16,HX.shape)*(v>0); h[5]=h[5]*(1+.62*open_)+np.array([-.25,.15])*open_; zt=np.array([.70,.62,.55,.66,1.02,1.08,.60])+g.normal(0,.20,7)*(v>0); B=[]
    for i,c in enumerate(h): p=spiral((c[0],c[1],zt[i]),6,rise=.20,ph=i*1.3+v); B.append(np.c_[p,g.uniform(.44,.66,6)])
    def loop(i,j,up,out,n,r): m=(h[i]+h[j])/2; d=m/(np.hypot(*m)+1e-6)*out+g.normal(0,.22,2); q=curve([(*h[i],zt[i]+.05),(*(m+d),up+g.normal(0,.12)),(*h[j],zt[j]+.05)],n); B.append(np.c_[q,g.uniform(.38,.62,n)*r])
    loop(0,1,1.0,.35,5,1.); loop(2,3,1.12,.30,7,1.); loop(4,5,1.42+.05*open_,.55+.5*open_,8,1.05); q=np.cumsum(g.normal(0,.34,(9,2))+np.array([[.10,.16]]),0)*np.array([.8,.55]); B.append(np.c_[h[6]+np.array([.35,.35])+q*(.6+.5*(v%3)),.80-.05*np.arange(9)+g.normal(0,.12,9),g.uniform(.34,.56,9)])   # 最后一段是柔软的尾巴
    p=dart(52,(2.60,2.15),70+v,.42); p*=(1+.13*np.sin(2*np.arctan2(p[:,1],p[:,0])+v*1.7)+.09*np.sin(3*np.arctan2(p[:,1],p[:,0])+v*2.9))[:,None]; d=np.hypot(p[:,None,0]-h[None,:,0],p[:,None,1]-h[None,:,1]).min(1); z=.66-.36*np.clip(d-.35,0,1.2)-.17*(p**2).sum(1)/4+g.normal(0,.15,len(p)); B.append(np.c_[p[:,0],p[:,1]-.25,z,g.uniform(.42,.86,len(p))])   # 填在螺旋之间的侧链，让它是一个实体而不是七根管子
    a=np.arange(13)*2*np.pi/13+v; B.append(np.c_[2.05*np.cos(a),1.75*np.sin(a)-.25,g.uniform(-.75,-.35,13),g.uniform(.75,1.0,13)])   # 埋进膜里的一圈，侧壁由此接到脂质
    return np.concatenate(B)
def body(L,seed,n,ridges=5): # 球状蛋白：几个相连的结构域 L=[(x,y,z,rx,ry,rz)]，表面残基大小不一，外加几道贴着表面的螺旋
    g=np.random.default_rng(seed); L=np.array(L,float); V=L[:,3]*L[:,4]; O=[]
    f=lambda p:min(np.sqrt((((p-l[:3])/l[3:])**2).sum()) for l in L)
    for k,l in enumerate(L):
        m=int(n*V[k]/V.sum()); d=g.normal(0,1,(m,3)); d/=np.linalg.norm(d,axis=1,keepdims=True); r=g.uniform(.46,.98,m)*max(.80,min(1.,l[3:].min()/1.6)); w=1+.13*np.sin(d@g.normal(0,3.2,3)+g.uniform(0,6))+.09*np.sin(d@g.normal(0,6.,3)); p=l[:3]+d*(l[3:]*w[:,None]-r[:,None]*.75); O.append(np.c_[p,r]); O.append(np.r_[l[:3],l[3:].min()*.90][None])
        for _ in range(ridges): # 螺旋：贴着表面的一小段隆起
            e=g.normal(0,1,3); e/=np.linalg.norm(e); u=np.cross(e,g.normal(0,1,3)); u/=np.linalg.norm(u); t=np.linspace(-.62,.62,8)[:,None]; q=e*np.cos(t)+u*np.sin(t); O.append(np.c_[l[:3]+q*(l[3:]*.90),np.full(8,.50)*g.uniform(.85,1.15,8)])
    O=np.concatenate(O); keep=np.array([f(p[:3])>.42 or p[3]>1.05 for p in O]); O=O[keep]; O[:,:3]-=L[:,:3].mean(0); return O
def rot3(a,b,c): # 绕 x、y、z 依次转
    ca,sa,cb,sb,cc,sc=np.cos(a),np.sin(a),np.cos(b),np.sin(b),np.cos(c),np.sin(c); return np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]])@np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
def turnz(P,R): q=P.copy(); q[:,:3]=P[:,:3]@R.T; return q
def warp(x,y,q): # 片区边界的蜿蜒：几层不同波长的正弦叠在一起
    return 13*np.sin(x*.021+1.3*np.sin(y*.017)+q)+8*np.sin(y*.049+x*.013+2*q)+4.5*np.sin((x+.6*y)*.105+3*q)+2.5*np.sin((x-y*.8)*.21+q)
@ti.data_oriented
class Cascade(Shot):
    def setup(s):
        lumen.init(); s.R=Relief(s.W,s.H,2); g=np.random.default_rng(5); s.g=g
        # 膜盘上的分布：几个取向不同的片区，片区里是双排
        seeds=np.array([(0,0,.32),(118,42,1.35),(-126,30,-.5),(70,-98,2.4),(-62,-105,.9),(-30,112,1.9),(205,-60,.1),(-215,-70,1.6),(190,110,.7),(-190,125,2.7)]); M=[]
        for q,(x0,y0,an) in enumerate(seeds):
            i,j=np.meshgrid(np.arange(-30,31),np.arange(-56,57),indexing='ij'); i,j=i.ravel(),j.ravel()
            for m in (0,1):
                bend=.0022*(1 if q%2 else -1); u=i*8.4+(1.85 if m else -1.85)+.55*np.sin(j*.23+i*1.7+q)+.30*np.sin(j*.61+i*2.9); v=j*3.85+(1.9 if m else 0)+i*.35+.6*np.sin(i*2.1+q)+.35*np.sin(j*.47+i); u=u+bend*v*v; x=x0+u*np.cos(an)-v*np.sin(an); y=y0+u*np.sin(an)+v*np.cos(an)   # 双排略微弯曲
                X,Y=x+warp(x,y,.4),y+warp(y,x,2.1); d=np.hypot(X[:,None]-seeds[None,:,0],Y[:,None]-seeds[None,:,1]); e=np.sort(d,1); gap=e[:,1]-e[:,0]; ok=d.argmin(1)==q
                nz=np.sin(x*.045+q)+np.sin(y*.052+1.7*q)+.7*np.sin((x+y)*.083+q)+.6*np.sin((x-y)*.11)+.5*np.sin(x*.19+1.3*np.sin(y*.15)); pr=np.clip((gap-2)/16,0,1)*np.clip((nz+.35)/1.1,0,1); keep=ok&((g.random(len(x))<.93*pr)|(g.random(len(x))<.10)|(np.hypot(x,y)<11)); M.append(np.stack([x[keep],y[keep],np.full(keep.sum(),an+(np.pi if m else 0)),np.full(keep.sum(),q)],-1))   # 片区边缘越来越稀，不留直边
        M=np.concatenate(M); M=M[(np.abs(M[:,0])<235)&(np.abs(M[:,1])<140)]; o=np.argmin(np.hypot(M[:,0],M[:,1])); M=np.concatenate([M[o:o+1],np.delete(M,o,0)]); M[:,:2]-=M[0,:2]; M[1:,:2]+=g.normal(0,.34,(len(M)-1,2)); M=M[np.r_[True,np.hypot(M[1:,0],M[1:,1])>3.6]]
        N=len(M); s.M=M; s.ph=g.uniform(0,6.28,(N,6)); s.var=np.r_[0,g.integers(1,9,N-1)]; tl=g.normal(0,.24,(N,2)); yw=g.normal(0,.95,N); tl[0]=0; yw[0]=0; s.Rm=np.stack([rot3(tl[k,0],tl[k,1],yw[k]) for k in range(N)]); s.sz=np.r_[1.,np.clip(g.normal(.96,.075,N-1),.80,1.14)]; s.dz=np.r_[0.,np.clip(g.normal(0,.36,N-1),-.8,.9)]
        s.wd=g.normal(0,1,(N,3,3)); s.wd*=np.array([.75,1.35,2.3])[None,:,None]/np.linalg.norm(s.wd,axis=-1,keepdims=True); s.wp=g.uniform(0,6.28,(N,3)); s.wa=g.normal(0,1,(N,3,3)); s.wa*=np.array([.34,.24,.17])[None,:,None]/np.linalg.norm(s.wa,axis=-1,keepdims=True); s.wa[0]=0; s.an=1+g.normal(0,.075,(N,3)); s.an[0]=1; s.rk=g.uniform(.72,1.26,1<<17); s.tone=np.r_[.62,np.clip(g.normal(.5,.27,N-1),0.,1.)]   # 每个分子自己的形变、粗细和深浅：找不出两个一样的
        s.V=np.stack([opsin(0.,v)[:1000] for v in range(9)])
        # 近处的蛋白用真实的原子排布。正中那个就是上一段的视紫红质：同一批原子、同一个朝向，两段在画面上完全重合
        import retinal as rt; o=rt.Retinal.__new__(rt.Retinal); A=[rt.protein(np.random.default_rng(5+v),o.base() if v==0 else None)[0] for v in range(6)]; A=[a[(a[:,2]>-7)&(a[:,2]<15.2)] for a in A]; s.At=[np.c_[a[:,:2]/10,a[:,2]/10-.42,a[:,3]*.185] for a in A]
        # 16 个转导蛋白：由近到远先后启动
        k=np.arange(16); s.Gt=3.3+4.3*k/15.; wd=np.array([s.ctx.film.width(s.shot['t0']+x)*1e9 for x in s.Gt]); a=k*2.399963+.8; r=np.maximum(4.6+.5*k,.36*wd)*(1+.10*g.uniform(-1,1,16)); s.Gp=np.stack([r*np.cos(a),r*np.sin(a)*.50],-1); s.Ga=g.uniform(0,6.28,16)
        s.al=[body([(0,0,0,1.75,1.55,1.45),(1.7,1.2,.15,1.25,1.05,1.05)],3+v,150,5) for v in range(3)]                    # α：类 Ras 域加螺旋域
        tor=[(1.05*np.cos(a),1.05*np.sin(a),0,.95,.95,.85) for a in np.arange(7)*2*np.pi/7]; s.be=[body(tor+[(1.9,-1.1,-.1,.85,.6,.55)],13+v,150,1) for v in range(3)]   # βγ：七叶的环，旁边搭着 γ
        s.pd=[body([(-2.6,.3,0,2.3,2.0,2.0),(2.6,-.3,0,2.3,2.0,2.0),(-1.4,2.6,.7,1.9,1.7,1.7),(1.5,2.4,.7,1.9,1.7,1.7),(0,4.4,1.1,1.8,1.5,1.5)],23+v,330,5) for v in range(2)]   # 磷酸二酯酶：两条臂，15 纳米长
        s.Ra=[[rot3(*g.normal(0,.55,2),g.uniform(0,6.28)) for _ in range(2)] for _ in range(16)]
        n=34; s.Pp=np.stack([g.uniform(-215,215,n),g.uniform(-125,125,n)],-1); s.Pp=s.Pp[np.hypot(s.Pp[:,0],s.Pp[:,1]*1.6)>19]; s.Rp=[rot3(*g.normal(0,.35,2),g.uniform(0,6.28)) for _ in s.Pp]
        s.atoms=g.normal(0,1,(90*4,7,3)); s.jp=g.uniform(0,6.28,(4096,3)); s.jf=g.uniform(.7,1.5,(4096,3))
    def jit(s,n,T,a,f=9.): i=np.arange(n)%4096; k=(np.arange(n)//4096)*1.7; return a*(np.sin(T*f*s.jf[i]+s.jp[i]+k[:,None])+np.sin(T*f*1.83*s.jf[i][:,::-1]+2*s.jp[i][:,::-1]+k[:,None]))*.7
    def beads(s,t,w):
        T=t+3; lim=w*.5+6; act=float(lens.sm(-.02,.9,t)); M=s.M; vis=(np.abs(M[:,0])<lim)&(np.abs(M[:,1])<lim*.5625+3); vis[0]=True; idx=np.flatnonzero(vis); P=[]; Q=[]
        n=s.V.shape[1]; m=M[idx]; ph=s.ph[idx]; an=m[:,2]+.09*np.sin(T*1.7+ph[:,0])+.05*np.sin(T*3.9+ph[:,1]); wx=.22*np.sin(T*1.3+ph[:,2])+.14*np.sin(T*2.9+ph[:,3]); wy=.22*np.sin(T*1.1+ph[:,4])+.14*np.sin(T*3.3+ph[:,5]); wz=.16*np.sin(T*2.1+ph[:,0]); own=float(lens.sm(np.log(8.),np.log(20.),np.log(w))); an,wx,wy,wz=[np.where(idx==0,q*(own if k else 0.),q) for k,q in enumerate((an,wx,wy,wz))]
        Bf=s.V[s.var[idx]].copy(); Bf[0]=opsin(act); Bf[0,:,:2]*=1+.05*act; Bf[0,:,2]+=.25*act; Bf*=s.sz[idx][:,None,None]
        x0=Bf[...,:3]*s.an[idx][:,None]; pw=np.einsum('kmc,knc->knm',s.wd[idx],x0)+s.wp[idx][:,None]; Bf[...,:3]=x0+np.einsum('knm,kmc->knc',np.sin(pw),s.wa[idx]); rk=s.rk[(idx[:,None]*7919+np.arange(n)[None])%len(s.rk)]; rk[idx==0]=1.; Bf[...,3]*=rk; Bf[...,2]+=(rk-1.)*.45*(Bf[...,2]>0)
        B=np.einsum('kij,knj->kni',s.Rm[idx],Bf[...,:3]); ca,sa=np.cos(an)[:,None],np.sin(an)[:,None]; X=m[:,0:1]+wx[:,None]+B[...,0]*ca-B[...,1]*sa; Y=m[:,1:2]+wy[:,None]+B[...,0]*sa+B[...,1]*ca; Z=B[...,2]+(wz+s.dz[idx])[:,None]
        C=np.stack([X,Y,Z],-1).reshape(-1,3)+s.jit(len(idx)*n,T,.045); fine=float(1-lens.sm(np.log(24.),np.log(56.),np.log(w))); near=np.hypot(m[:,0],m[:,1])<19.; nr=np.repeat(near,n); rad=Bf[...,3].reshape(-1); at=np.zeros((len(C),4)); at[:,0]=1.; at[:,1]=np.where(np.arange(len(C))<n,act*(.35+.65*np.exp(-max(t-.6,0)/1.4)),0.); at[:,3]=np.repeat(s.tone[idx],n)
        rad=np.where(nr,rad*(1-fine)**.7,rad)
        if fine>.01: # 近处换成原子
            for k in np.flatnonzero(near):
                a=s.At[0 if idx[k]==0 else 1+int(s.var[idx[k]])%5]; c=a[:,:3]*(1. if idx[k]==0 else s.sz[idx[k]]); c=c if idx[k]==0 else c@s.Rm[idx[k]].T; ck,sk=np.cos(an[k]),np.sin(an[k])
                c=np.stack([m[k,0]+wx[k]+c[:,0]*ck-c[:,1]*sk,m[k,1]+wy[k]+c[:,0]*sk+c[:,1]*ck,c[:,2]+wz[k]+s.dz[idx[k]]*.6],-1); on=((np.abs(c[:,0])<w*.5+.5)&(np.abs(c[:,1])<w*.29+.5)); c=(c+s.jit(len(c),T+k,.012,14.))[on]
                P.append(np.c_[c,a[on,3]*fine**.5]); q=np.zeros((len(c),4)); q[:,0]=1.; q[:,1]=at[k*n,1]; q[:,3]=s.tone[idx[k]]; Q.append(q)
        P.append(np.concatenate([C,rad[:,None]],-1)); Q.append(at)
        for i in range(16): # 转导蛋白：到场、贴住、裂开、散去
            a=t-s.Gt[i]; come=float(lens.sm(-1.6,-.25,a))
            if a<-1.6: continue
            sp=max(a,0.); go=6.5*(np.sqrt(sp+.09)-.3)+3.2*sp; h=s.Ga[i]+.8*np.sin(T*.7+i); d=np.array([np.cos(s.Ga[i]+.7*np.sin(i)),np.sin(s.Ga[i]+.7*np.sin(i))]); hot=float(np.exp(-max(a,0)/.55)*(a>0)*(1-np.exp(-max(a,0)/.13))); lift=1.1*np.sin(np.pi*come)*(1-come)+1.25*hot; far=s.Gp[i]/(np.hypot(*s.Gp[i])+1e-6)*(1-come)*(.9*w+7.)   # 贴着膜面从画外滑进来，不是凭空长大
            for kk,(bd,sg) in enumerate(((s.al[i%3],1.),(s.be[(i+i//3)%3],-1.))):
                bd=turnz(bd,s.Ra[i][kk]); c_,s_=np.cos(h),np.sin(h); x=bd[:,0]*c_-bd[:,1]*s_; y=bd[:,0]*s_+bd[:,1]*c_; off=d*sg*(2.15+go*(1.15 if sg>0 else .8)); wob=np.array([np.sin(T*1.9+i*2+sg),np.cos(T*1.6+i*3+sg)])*.35
                p=np.stack([s.Gp[i,0]+far[0]+off[0]+wob[0]+x,s.Gp[i,1]+far[1]+off[1]+wob[1]+y,bd[:,2]+1.75+lift],-1)+s.jit(len(bd),T+i,.05); p=np.c_[p,bd[:,3]]
                if fine>.01: k9=9; o9=s.atoms[(np.arange(len(p))*7+i*31+kk)%len(s.atoms)]; o9=np.concatenate([o9,o9[:,:k9-7]*-.9],1); o9=o9/np.linalg.norm(o9,axis=-1,keepdims=True); c9=(p[:,None,:3]+o9*p[:,3][:,None,None]*(.62+.42*((np.arange(k9)*.618)%1))[None,:,None]).reshape(-1,3); p=np.concatenate([np.c_[p[:,:3],p[:,3]*(1-.30*fine)],np.c_[c9,np.full(len(c9),.20*fine**.5)]])
                P.append(p); q=np.zeros((len(p),4)); q[:,0]=2.; q[:,1]=(.45+.80*float(lens.sm(np.log(12.),np.log(34.),np.log(w))))*np.exp(-max(a,0)/.8)*(a>0)*(1-np.exp(-max(a,0)/.12)); q[:,3]=.35+.5*((i*.618)%1); Q.append(q)
        for i,c in enumerate(s.Pp): # 磷酸二酯酶：稀疏地伏在膜上
            if abs(c[0])>lim+6 or abs(c[1])>lim*.5625+9: continue
            bd=turnz(s.pd[i%2],s.Rp[i]); b=.10*np.sin(T*.8+i); c_,s_=np.cos(b),np.sin(b); p=np.stack([c[0]+.5*np.sin(T*.9+i)+bd[:,0]*c_-bd[:,1]*s_,c[1]+.5*np.cos(T*.7+2*i)+bd[:,0]*s_+bd[:,1]*c_,bd[:,2]+1.9],-1)+s.jit(len(bd),T+i*1.3,.05); P.append(np.c_[p,bd[:,3]]); q=np.zeros((len(p),4)); q[:,0]=1.55; q[:,3]=(i*.37)%1; Q.append(q)
        return np.concatenate(P).astype(np.float32),np.concatenate(Q).astype(np.float32)
    @ti.kernel
    def lipids(s,T:ti.f32,k:ti.f32,zr:ti.f32,G:ti.types.ndarray(dtype=ti.f32,ndim=2)):
        R=s.R
        for i,j in R.S:
            p=R.xy(i,j); px=R.px(); u=p+.62*v2(noise3(v3(p*.23,T*.8),17),noise3(v3(p*.23+4.1,T*.8),18))+.15*v2(noise3(v3(p*.52,T*1.3),11),noise3(v3(p*.52+7.7,T*1.3),12))+.05*v2(noise3(v3(p*1.6,T*3.),13),noise3(v3(p*1.6+3.3,T*3.),14)); c=hexcell(u/.86,21,.98); lod=sat(1.5-px/.86*2.2); d=v2(c[0],c[1]).norm()
            tk=.55+.45*ss(-.35,.35,noise3(v3(p*.16,T*.3),19)); hd=ti.sqrt(ti.max(1-(d/(.44+.20*c[3]))**2,0.))*.42*tk+.22*(c[3]-.5)*tk; f=worley3(v3(u/.30,T*.8),31); lo=sat(1.5-px/.30*2.2); hd+=lo*.10*(1-f[0]*1.6)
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
                q=v3(R.xy(i,j),R.Z[i,j]); m=.5+.5*noise3(q/.9,96); nr=1-ss(5.,13.,R.fw[None]); q+=mix(.13,.045,nr)*v3(noise3(q/.50,91),noise3(q/.50+5.,92),noise3(q/.50+9.,90)); f=worley3(q/.25,93,1.); g=worley3(q/.115+3.,94,1.); R.Z[i,j]+=w1*(.080+.045*m+.028*nr)*(ti.sqrt(ti.max(1-(f[0]/mix(.85,.66,nr))**2,0.))-.55)+w1*.024*(1-.6*nr)*(ti.sqrt(ti.max(1-(g[0]/.80)**2,0.))-.55)+w1*.055*fbm3(q/.62,97,3,.5)+w2*.007*noise3(q/.040,95)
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
            n=R.N[i,j]; A=R.A[i,j]; prot=sat(A[0]); g=sat(A[0]-1.); al=mix(.17,.33,prot)*mix(1.,1.22,g)*(.50+.86*A[3])*(1+.95*sat(A[1]*.8)); irr=mix(R.t1[i,j],R.th[i,j],mix(.50,.42,prot)); dp=sat((R.Z[i,j]-zb)/3.4); fog=mix(.30,.12,ss(12.,5.,w))+mix(.70,.88,ss(12.,5.,w))*dp
            sp=ti.pow(ti.max(n.dot(Hv),0.),38.)*.42*R.sh[i,j]+ti.pow(1-n[2],3.)*.26*R.ao[i,j]; e=al*irr*fog*(.55+.45*R.ao[i,j])+sp*mix(.25,1.,prot); e+=.05*sat(A[1])*prot; u=R.xy(i,j); l3=sat(1.6-R.px()/.03*2.6); e*=1+l3*.20*(noise3(v3(u/.030,R.Z[i,j]/.030),85)+.7*noise3(v3(u/.085,R.Z[i,j]/.085),86)); e*=1+(1-prot)*ss(50.,160.,w)*(.34*fbm3(v3(u/38.,1.),87,4,.6)+.26*noise3(v3(u/1.6,2.),88))
            p=R.xy(i,j)/w; v=e*(1.06-.55*p.dot(p)); R.C[i,j]=v3(v*.985,v,v*1.02)
    def frame(s,t,w):
        nm=w*1e9; R=s.R; k=.170+.08*float(lens.sm(np.log(4.),np.log(60.),np.log(nm)))-.07*float(1-lens.sm(np.log(6.),np.log(30.),np.log(nm))); zr=4.2; R.begin(nm); P,Q=s.beads(t,nm); R.soft_spheres(P,Q,k,zr)
        G=np.zeros((16,3),np.float32); G[:,:2]=s.Gp; G[:,2]=t-s.Gt; s.lipids(t+3,k,zr,G); R.resolve(k,zr); s.rough(); R.normals(1.); L=(-.78,.50,.62); q=np.hypot(L[0],L[1]); u=nm/1920
        R.shadow(L[0]/q,L[1]/q,L[2]/q*.72,min(7.,nm*.35),1.15,26); R.blur(R.sh,min(.30/nm*R.W,14.)); R.occlude(max(.12,2.5*u),min(5.5,nm*.3),6,1.75); s.light(*L,G,nm); R.th.copy_from(R.t1); R.blur(R.th,.55/nm*R.W if nm<200 else .55/nm*R.W); s.shade(*L,nm,-.8)
        x=R.out(zf=1.0,rng=2.6,cmax=7.*s.K*float(lens.sm(np.log(60.),np.log(5.),np.log(nm)))+.0,free=.7); return x.astype(np.float32)
make=Cascade
