"""细胞器：感光细胞的内段，画面单位微米。细胞位置与上一段的膜盘、下一段的视杆是同一张拼图。
依据：内段里挤满沿细胞长轴排列的线粒体（直径 0.2 到 0.35 微米，正对镜头的是它们的一端），囊泡沿微管把新的膜盘材料运向外段。颜色为转译：组织透红光，缝隙里是反光膜返回的蓝绿光。"""
import numpy as np, taichi as ti
from shortkit import lumen, lens; from shortkit.stage import Shot; from shortkit.relief import *
LOOK={'organelles':[[0,{'ev':1.35,'contrast':1.14,'sat':1.0}],[2,{'ev':1.1,'contrast':1.14,'sat':1.0}],[6,{'ev':.95,'contrast':1.14,'sat':1.0}]]}
@ti.data_oriented
class Organelles(Shot):
    def setup(s):
        lumen.init(); s.R=Relief(s.W,s.H,2); g=np.random.default_rng(17); H=hexcenters(12,40,.30); H=H[(np.abs(H[:,2])<9.4)&(np.abs(H[:,3])<5.6)]; s.cell=H; A=[]; V=[]
        for c in H:
            x0,y0=c[2]*2,c[3]*2; pts=[]
            for _ in range(1500): # 细胞横截面里把线粒体一根根挤进去
                r=.86*np.sqrt(g.random()); a=g.uniform(0,6.283); q=np.array([r*np.cos(a),r*np.sin(a)]); ra=g.uniform(.062,.128)
                if r+ra*.6>.90: continue
                if all(np.hypot(*(q-p[:2]))>(ra+p[2])*.66 for p in pts): pts.append((*q,ra))
                if len(pts)>=46: break
            for q in pts: tl=.16+g.gamma(1.9,.24); az=g.uniform(0,6.283); A.append([x0+q[0],y0+q[1],q[2],min(tl,1.25),az,g.uniform(.45,1.15),g.uniform(-.75,.06),g.uniform(0,6.283),g.random(),g.uniform(-1.4,1.4),np.hypot(*q[:2]),x0,y0])
            for m in range(g.integers(2,5)): # 微管：从细胞一侧弯向另一侧
                a=g.uniform(0,6.283); b=a+np.pi+g.uniform(-.8,.8); V.append([x0+.80*np.cos(a),y0+.80*np.sin(a),x0+.82*np.cos(b),y0+.82*np.sin(b),g.uniform(-.35,.35),g.uniform(.16,.27),g.random(),g.choice([-1,1]),g.uniform(0,1)])
        s.M=np.array(A); s.V=np.array(V)
    def build(s,t,w):
        T=t+4; M=s.M; k=(np.abs(M[:,0])<w/2+1.5)&(np.abs(M[:,1])<w*.28+1.5); M=M[k]; n=len(M); ns=16; u=np.linspace(0,1,ns)[None]
        ph=M[:,7:8]; L=M[:,5:6]*(1+.10*np.sin(T*.9+ph)); tl=M[:,3:4]+.06*np.sin(T*.6+ph*2); az=M[:,4:5]+M[:,9:10]*u*.8+.05*np.sin(T*.7+ph); d=L*u; dx=np.sin(tl*(.75+.5*u)); x=M[:,0:1]+np.cumsum(np.cos(az)*dx,1)*L/ns-np.cos(az[:,:1])*dx[:,:1]*L/ns; y=M[:,1:2]+np.cumsum(np.sin(az)*dx,1)*L/ns-np.sin(az[:,:1])*dx[:,:1]*L/ns; z=M[:,6:7]-np.cumsum(np.cos(tl*(.75+.5*u)),1)*L/ns+.03*np.sin(T*.8+ph*3)
        rx,ry=x-M[:,11:12],y-M[:,12:13]; rr=np.hypot(rx,ry); f=np.minimum(1,.84/np.maximum(rr,1e-6)); x=M[:,11:12]+rx*f; y=M[:,12:13]+ry*f      # 不越出自己的细胞
        r=M[:,2:3]*(1-.05*np.sin(T*.9+ph))*(1+.10*np.sin(d*5.2-T*1.5+ph)+.06*np.sin(d*11.+ph*2)); X=np.stack([x,y,z,r],-1); P=[np.concatenate([X[:,:-1],X[:,1:]],-1).reshape(-1,8)]; q=np.stack([d,np.broadcast_to(M[:,8:9],d.shape),np.ones_like(d),0*d],-1); Q=[np.concatenate([q[:,:-1],q[:,1:]],-1).reshape(-1,8)]
        V=s.V; V=V[(np.abs(V[:,0])<w/2+1.5)&(np.abs(V[:,1])<w*.28+1.5)]; v=np.linspace(0,1,15)[None]
        def path(v,V): a,b=V[:,None,0:2],V[:,None,2:4]; e=b-a; nn=np.stack([-e[...,1],e[...,0]],-1); return a+e*v[...,None]+nn*(V[:,4,None]*np.sin(np.pi*v)+.03*np.sin(9*v+V[:,6:7]*9+T*.5))[...,None],V[:,5:6]*np.sin(np.pi*v)**.5-.10+.02*np.sin(12*v+V[:,6:7]*20)
        c,zz=path(np.broadcast_to(v,(len(V),15)),V); X=np.concatenate([c,zz[...,None],np.full(zz.shape+(1,),.0085)],-1); P.append(np.concatenate([X[:,:-1],X[:,1:]],-1).reshape(-1,8)); q=np.zeros(zz.shape+(4,)); q[...,1]=.5; q[...,2]=2.; Q.append(np.concatenate([q[:,:-1],q[:,1:]],-1).reshape(-1,8))
        m=26; i=np.arange(m)[None]; s_=((i+1.1*np.sin(V[:,6:7]*40+i*2.4))/m+V[:,8:9]+V[:,7:8]*(T*.085+.012*np.sin(T*2.2+i*1.9+V[:,6:7]*9)))%1.; c,zz=path(s_,V); rv=.0105*np.exp(.95*np.sin(i*3.7+V[:,6:7]*30)+.35*np.sin(i*9.1+V[:,6:7]*77))*(np.sin(i*2.399*3+V[:,6:7]*57)>.10); fd=lens.sm(0,.07,s_)*lens.sm(1,.93,s_); B=np.concatenate([c,(zz+rv+.012)[...,None],np.broadcast_to(rv*fd,zz.shape)[...,None]],-1).reshape(-1,4); q=np.zeros((len(B),4)); q[:,1]=np.tile(np.arange(m)/m,len(V)); q[:,2]=3.
        return np.concatenate(P).astype(np.float32),np.concatenate(Q).astype(np.float32),B.astype(np.float32),q.astype(np.float32)
    @ti.kernel
    def base(s,T:ti.f32,k:ti.f32,zr:ti.f32): # 细胞膜与胞质
        R=s.R
        for i,j in R.S:
            p=R.xy(i,j); px=R.px(); c=hexcell(p/2.,40,.30); e=c[2]*2.; e=-.10*ti.log(ti.exp(-e/.10)+ti.exp(-(1.15-2.*v2(c[0],c[1]).norm())/.10)); e+=.05*noise3(v3(p*2.2,T*.15),81)+.02*noise3(v3(p*6.,T*.2),82); w=ti.abs(e-.085); gr=worley2(p/.032+v2(0.,T*.05),86,1.); h=-.50+.10*noise3(v3(p*3.1,T*.3),83)+.050*fbm3l(v3(p*11.,T*.3),84,px*11.,4,.62)+.016*(1-gr[0][0]*1.4)*sat(1.5-px/.032*2.4)
            if e<.085: h=-1.5+.9*ss(0.,.085,e)*0.
            mem=ti.exp(-(w/.020)**2); h=ti.max(h,-.55+.62*mem-1.6*(1-mem)*(1. if e<.085 else 0.)); a=v4(0.,c[3],0.,sat(1-ss(.03,.085,e)))
            q=ti.exp(ti.max(ti.min((h-zr)/k+70.,86.),-80.)); R.S[i,j]+=q; R.A[i,j]+=q*a
    @ti.kernel
    def light(s,T:ti.f32):
        R=s.R; L=v3(-.70,.52,.72).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; mit=sat(1-ti.abs(A[2]-1.)); n=R.N[i,j]; lo=sat(1.6-px/.035*2.6); q=v3(p/.05,R.Z[i,j]/.05); n+=(lo*.16*mit+.05)*v3(noise3(q,91),noise3(q+7.7,92),0.); n=n.normalized(); R.N[i,j]=n; R.t1[i,j]=sat((n.dot(L)+.35)/1.35)*(.06+.94*R.sh[i,j])*2.2+(.20+.10*n[1])*R.ao[i,j]
    @ti.kernel
    def shade(s,T:ti.f32,w:ti.f32):
        R=s.R; L=v3(-.70,.52,.72).normalized(); Hv=(L+v3(0.,0.,1.)).normalized()
        for i,j in R.Z:
            p=R.xy(i,j); px=R.px(); A=R.A[i,j]; n=R.N[i,j]; z=R.Z[i,j]; mit=sat(1-ti.abs(A[2]-1.)); ves=sat(A[2]-2.); mt=sat(1-ti.abs(A[2]-2.)); gap=A[3]*(1-mit)*(1-ves)
            ir=v3(mix(R.t1[i,j],R.tw[i,j],.70),mix(R.t1[i,j],R.th[i,j],.55),mix(R.t1[i,j],R.th[i,j],.42))
            wq=v3(p*9.,z*9.); lam_=ridge3(v3(p*(17.+6.*A[1]),z*22.)+1.4*v3(noise3(wq,93),noise3(wq+5.,93),0.),100,2,.5); cr=sat(1.5-px/.030*2.6)*mit*ss(.30,.72,lam_)*(.35+.65*ss(-.2,.3,noise3(v3(p*5.,A[1]*9.),94)))      # 透过外膜隐约看见的嵴
            tone=mix(v3(.285,.165,.140),v3(.208,.196,.152),ss(.25,.85,A[1]))*(.84+.26*noise3(v3(p*3.,z*3.),95)+.22*fbm3l(v3(p*16.,z*16.),99,px*16.,3,.6)); al=mix(v3(.185,.100,.082)*(.8+.5*noise3(v3(p*2.3,4.),97)),tone*(1-.50*cr),mit); al=mix(al,mix(v3(.23,.20,.165),v3(.17,.20,.175),A[1])*(.75+.4*A[1]),ves); al=mix(al,v3(.20,.11,.09),mt*.8)
            deep=ti.exp(ti.min(z,0.)/.75); c=al*ir*(.35+.65*deep)*mix(1.,1.05,A[1]); hz=(1-ti.exp(ti.min(z-.12,0.)*1.05))*(1-gap); c=mix(c,v3(.098,.072,.060)*(.8+.5*noise3(v3(p*.8,T*.1),98)),hz*.86)
            tap=v3(.020,.085,.082)*(.7+.6*noise3(v3(p*.22,T*.05),96)); c=mix(c,tap*.9,gap*.9); c+=tap*(1-n[2])*.55*(1-gap)*R.ao[i,j]      # 蓝绿光从下面漫上来，勾出下缘
            sp=ti.pow(ti.max(n.dot(Hv),0.),46.)*R.sh[i,j]*(.075*mit+.05*ves+.05); c+=sp*v3(1.,.94,.86)+ti.pow(1-n[2],3.)*.16*R.ao[i,j]*v3(.9,.75,.68)
            q=p/w; R.C[i,j]=c*(1.06-.55*q.dot(q))
    def frame(s,t,w):
        u=w*1e6; R=s.R; k=.012; zr=.4; R.begin(u); P,Q,B,q=s.build(t,u); R.soft_caps(P,Q,k,zr,.9,1.,0); R.soft_spheres(B,q,k,zr); s.base(t+4,k,zr); R.resolve(k,zr); R.normals(1.)
        R.shadow(-.803,.596,.826*.75,min(.9,u*.2),.05,26); R.occlude(max(.03,2.2*u/1920),min(.55,u*.15),5,1.5); s.light(t+4); R.th.copy_from(R.t1); R.blur(R.th,.035/u*R.W); R.tw.copy_from(R.t1); R.blur(R.tw,.11/u*R.W); s.shade(t+4,u)
        return R.out(zf=-.10,rng=1.1,cmax=13.*s.K*(3./u)**.45,free=.16).astype(np.float32)
make=Organelles
