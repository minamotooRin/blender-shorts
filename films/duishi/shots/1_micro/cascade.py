"""视黄醛与信号级联：从膜盘正上方看视紫红质，画面宽从半纳米到几百纳米，同一个空间、同一个渲染器（gel.py）。画面单位纳米。
每个蛋白画三层：最里面是主链盘成的螺旋，外面是侧链，再外面是一层水合的软壳；画面放宽时先看不清侧链，再看不清主链，最后每个蛋白只剩十几团密度，像一粒透光的珍珠。
依据：视紫红质成对排成双排（原子力显微镜，双排间距约 8.4 纳米，同排间距约 3.8 纳米），平均约每平方微米两万多个；激活时第 6 根螺旋外移约 1 纳米；
一个激活的视紫红质先后启动约 16 个转导蛋白，它们裂成两半沿膜散开。抖动、涟漪的幅度与亮度是外观转译。此处比可见光波长小，所以没有颜色，只有侧光偏冷、逆光偏暖的一点点差别。"""
import numpy as np
from shortkit import lumen, lens; from shortkit.stage import Shot
from scipy.cluster.vq import kmeans2; import gel, retinal as rt, retinal_mol as mol
LOOK={'cascade':[[0,{'ev':-.10,'contrast':1.2,'sat':1.}],[4.5,{'ev':.05,'contrast':1.22,'sat':1.}],[9,{'ev':.25,'contrast':1.22,'sat':1.}],[11.2,{'ev':.62,'contrast':1.18,'sat':1.}]]}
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
def fold(O): # 折叠在里面的主链：从一个残基走到最近的、还没走过的残基，一笔画穿整个蛋白，再磨圆。编号 1000 起，每断开一次换一个编号
    c=O[:,:3]*np.where(O[:,4:]<0,.80,.92); c=c[O[:,3]<1.05]; left=np.ones(len(c),bool); i=int(np.argmin(c[:,0])); W=[i]; left[i]=False
    while left.any(): d=np.linalg.norm(c-c[i],axis=1)+9*~left; d=d+.25*np.abs((c-c[i])@((c[W[-1]]-c[W[-2]])/(np.linalg.norm(c[W[-1]]-c[W[-2]])+1e-6))<0) if len(W)>1 else d; i=int(np.argmin(d)); W.append(i); left[i]=False
    c=c[W]; cut=np.flatnonzero(np.linalg.norm(np.diff(c,axis=0),axis=1)>1.15)+1; R=[]
    for k,a in enumerate(np.split(c,cut)):
        if len(a)<4: continue
        a=np.r_[a[:1],.25*a[:-2]+.5*a[1:-1]+.25*a[2:],a[-1:]]; q=curve(a,len(a)*3); R.append(np.c_[q,np.full(len(q),.105),np.full(len(q),1000.+k)])
    return np.concatenate(R)
def body(L,seed,n,ridges=5): # 球状蛋白：几个相连的结构域 L=[(x,y,z,rx,ry,rz)]，表面残基大小不一，外加几道贴着表面的螺旋。第 5 列：属于哪一段螺旋，-1 为不属于
    g=np.random.default_rng(seed); L=np.array(L,float); V=L[:,3]*L[:,4]; O=[]
    f=lambda p:min(np.sqrt((((p-l[:3])/l[3:])**2).sum()) for l in L)
    for k,l in enumerate(L):
        m=int(n*V[k]/V.sum()); d=g.normal(0,1,(m,3)); d/=np.linalg.norm(d,axis=1,keepdims=True); r=g.uniform(.46,.98,m)*max(.80,min(1.,l[3:].min()/1.6)); w=1+.13*np.sin(d@g.normal(0,3.2,3)+g.uniform(0,6))+.09*np.sin(d@g.normal(0,6.,3)); p=l[:3]+d*(l[3:]*w[:,None]-r[:,None]*.75); O.append(np.c_[p,r,-np.ones(m)]); O.append(np.r_[l[:3],l[3:].min()*.90,-1][None])
        for _ in range(ridges): # 螺旋：贴着表面的一小段隆起
            e=g.normal(0,1,3); e/=np.linalg.norm(e); u=np.cross(e,g.normal(0,1,3)); u/=np.linalg.norm(u); t=np.linspace(-.62,.62,8)[:,None]; q=e*np.cos(t)+u*np.sin(t); O.append(np.c_[l[:3]+q*(l[3:]*.90),np.full(8,.50)*g.uniform(.85,1.15,8),np.full(8,100*k+_)])
    O=np.concatenate(O); keep=np.array([f(p[:3])>.42 or p[3]>1.05 for p in O]); O=O[keep]; O[:,:3]-=L[:,:3].mean(0); return np.r_[O,fold(O)]
def rot3(a,b,c): # 绕 x、y、z 依次转
    ca,sa,cb,sb,cc,sc=np.cos(a),np.sin(a),np.cos(b),np.sin(b),np.cos(c),np.sin(c); return np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]])@np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
def turnz(P,R): q=P.copy(); q[:,:3]=P[:,:3]@R.T; return q
def warp(x,y,q): # 片区边界的蜿蜒：几层不同波长的正弦叠在一起
    return 13*np.sin(x*.021+1.3*np.sin(y*.017)+q)+8*np.sin(y*.049+x*.013+2*q)+4.5*np.sin((x+.6*y)*.105+3*q)+2.5*np.sin((x-y*.8)*.21+q)
def _loops(): # 视紫红质露在膜外的部分：螺旋、环、尾巴前后相连，过残基拟成圆滑的曲线。返回（取哪些残基, 样条矩阵）的一串
    o=[]
    for i,j,k,n in ((0,1,42,5),(2,3,47,7),(4,5,54,8),(6,-1,62,9)):
        p=[6*i+x for x in (3,2,1,0)]+list(range(k,k+n))+([6*j+x for x in (0,1,2,3)] if j>=0 else []); m=len(p); u=np.linspace(0,m-1,4*m-3); M=np.zeros((len(u),m))
        for a,x in enumerate(u): # 三次 B 样条，两端贴住
            c=int(np.floor(x)); f=x-c; w=((1-f)**3/6,(3*f**3-6*f*f+4)/6,(-3*f**3+3*f*f+3*f+1)/6,f**3/6)
            for q in range(4): M[a,int(np.clip(c-1+q,0,m-1))]+=w[q]
        o.append((np.array(p),M.astype(np.float32)))
    return o
LOOPS=_loops()
PAD=1.24; lg=np.log; e_=lambda a,b,x:float(lens.sm(lg(a),lg(b),lg(x))); up=lambda a,b,x:a*np.exp(np.log(b/a)*x)
def persp(P,w,zf,k=1.7): # 近大远小：镜头离焦面 k 个画面宽。先把坐标和粗细按深浅放缩，之后的视线就都是竖直的。画面越宽，几纳米的高低差越算不得什么，自然成了平行投影
    for a in (0,4): m=1/(1-np.clip((P[:,a+2]-zf)/(k*w),-4.,.70)); P[:,a]*=m; P[:,a+1]*=m; P[:,a+3]*=m
    return P
SPLIT=np.float32([[.955,1.,1.055],[1.05,1.,.93]])      # 侧光偏冷、逆光偏暖，很淡；整体仍是银灰
def tone(L,w=1.): k=1-.999*e_(120.,380.,w); c=np.float32([.985,1.,1.02]); return L[...,:1]*(c+(SPLIT[0]-c)*k)+L[...,1:]*(c+(SPLIT[1]-c)*k)
def ligand(X,nn,tau,o,ex=0.): # 视黄醛的三层：上下两条 π 云和一团团 σ 云是透光的胶，里面是键，键上串着原子核。X、nn 以埃计，o 为整体位移（纳米）。电子云的收尾也用它
    X=X+mol.wobble(tau,len(X)); C,K=mol.shape(X,nn); C=C/10; C[:,3]-=.0045; C[:,7]-=.0045; X=X/10; B=np.array([(mol.NAMES.index(a),mol.NAMES.index(b)) for a,b in mol.BONDS]); n,b=len(X),len(B); f=lambda *v:np.stack([np.broadcast_to(np.asarray(x,float),v[0]) for x in v[1:]],-1)
    P=np.concatenate([C,np.c_[X,np.full(n,.0088),X,np.full(n,.0088)],np.c_[X[B[:,0]],np.full(b,.0085),X[B[:,1]],np.full(b,.0085)]]); Q=np.concatenate([f(len(C),0,.62,.045*(K==0),1.,ex),f(n,4,.62,1.,1.,ex),f(b,4,.62,.20,1.,ex)]); P[:,:3]+=o; P[:,4:7]+=o; return P,Q
def look(w): # 随画面宽度平滑变化的成像参数。同一种材质，近看是一团松软的胶，远看是一粒透光的珠子
    a,b,c=e_(1.5,7.,w),e_(8.,40.,w),e_(60.,260.,w); px=w/1920
    M=[(.0095,.42,2.5,.011,14.,.0036,.95,1.10),
       (mix(.012,.03,b),0.,mix(5.,1.9,b),mix(.020,.03,b),4.,mix(.012,.03,b),1.25,1.),
       (mix(.018,.055,e_(2.4,7.,w)),0.,mix(1.6,.55,e_(2.4,7.,w)),mix(.025,.09,e_(2.4,7.,w)),4.,mix(.014,.03,b),.55,1.),
       (mix(.10,.15,b),0.,mix(.08,up(.45,1.7,c),b),mix(.20,.30,b),mix(2.5,2.0,b),mix(.07,.10,b)+.35*px,mix(.55,.62,b),mix(.80,.70,b))]      # 每行：相融的半径、（空）、浓度、从边缘到变浓的深度、表层比里面浓多少、步长、反照率、透光。表层略浓，侧着看过去光路长，轮廓就亮
    return dict(mat=M,cell=mix(.05,.55,b)*(1+1.2*c),margin=.02+.06*a+.12*b,side=mix(.56,.95,b)*up(1.,.40,c),back=mix(3.7,3.4,b)*up(1.,.40,c),amb=.010,spec=mix(.70,.36,b),rim=up(2.2,1.3,c),ds=.006+.03*b,coc=.024,cmax=.026,sigcore=110.,alcore=1.7,fr=up(24.,2.6,e_(1.,40.,w)),ruf=mix(.10,.18,b),fog=.012,ms=.16,ra=.045,pool=.24,dust=.13*(1-e_(230.,390.,w)),splat=e_(60.,240.,w))
mix=lambda a,b,t:a+(b-a)*t
wane=lambda a,b,w:float(np.exp(-5.7*np.clip(np.log(w/a)/np.log(b/a),0.,1.)**2))      # 东西收细退场时，权重也一路降到零：同一种材质会柔和地融成一片，半径缩到零仍留着一团光；只收半径、到头再删，那团光就在一格里没了。画面宽从 a 到 b，外形匀匀地往里退
class Cascade(Shot):
    def setup(s):
        lumen.init(); s.R=gel.Gel(s.W,s.H); s.f=s.ctx.film; g=np.random.default_rng(5); s.g=g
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
        s.lig=rt.Ligand(); s.U=[]; s.cut={}; r9=np.random.default_rng(9)
        for v in range(9): # 每种构象的主链与侧链。侧链只留裹在水合层里的；0 号是正中那个，口袋里躺着视黄醛
            path=s.lig.path if v==0 else None; A,H=rt.protein(np.random.default_rng(5+v),path); q=A[:,:3]/10-[0,0,.42]; B=s.V[v]; main=(A[:,5]<7)&(A[:,3]!=.95); k=(np.linalg.norm(q[:,None]-B[None,:,:3],axis=-1)-B[None,:,3]).min(1)<(9. if v==0 else -.02)
            k&=(q[:,2]>(-3. if v==0 else -1.1)); new=np.cumsum(k)-1; j=np.array([new[int(m)] if m>=0 and k[int(m)] else -1 for m in A[:,4]])[k]; q,main,hx=q[k],main[k],A[k,5]; r=np.where(main,.078,.070+.022*r9.random(len(q)))
            if v==0: s.hx=hx; s.H0=H/10; s.d0=np.linalg.norm(q[:,None]*10+[0,0,4.2]-s.lig.X0[None],axis=-1); s.ap=r9.uniform(0,6.28,(len(q),3)); s.open=rt.clear(B[:,:3]*10+[0,0,4.2],path,B[:,3]*10-1.6)      # 正中的水合层也给口袋让开，画面放宽到口袋看不见以后才合拢
            s.U.append((q,r,j,main))
        lab=[]; s.VL=[]      # 远看用的粗略外形：每个蛋白并成十四团
        for v in range(9): B=s.V[v]; _,l=kmeans2(B[:,:3].astype(float),14,seed=3,minit='++',iter=30); s.VL.append(np.stack([np.r_[B[l==k,:3].mean(0),(B[l==k,3].mean()*.92+.55*B[l==k,:3].std(0).mean())] if (l==k).any() else np.r_[0,0,0,.3] for k in range(14)]))
        s.VL=np.stack(s.VL); g1=np.linspace(-3.6,3.6,96); gx,gy=np.meshgrid(g1,g1); area=lambda B,k:sum(((np.min([(gx-b[0])**2+(gy-b[1])**2-(k*b[3])**2 for b in B if b[3]>0],0))<0).ravel())
        for v in range(9): # 粗略外形放大到俯看的面积与原来一样，换过去时轮廓不缩
            a=area(s.V[v],1.); lo,hi=.7,1.8
            for _ in range(8): m=(lo+hi)/2; lo,hi=(m,hi) if area(s.VL[v],m)<a else (lo,m)
            s.VL[v][:,3]*=hi
        # 水：两个氢斜搭在氧上。稀稀落落地浮在口袋和分子周围，不挡在分子正前方
        g9=np.random.default_rng(21); c=np.c_[g9.uniform(-4.6,4.6,900),g9.uniform(-2.8,2.8,900),g9.uniform(-1.9,2.3,900)]; A=s.U[0][0]; k=(np.linalg.norm(c[:,None]-A[None],axis=-1).min(1)>.21)&rt.clear(c*10+[0,0,4.2],s.lig.path,np.where(c[:,2]>-.55,1.2,-2.0)); c=c[k]; s.wat=(c,g9.normal(0,1,(len(c),2,3)),g9.uniform(0,6.28,(len(c),6)))
        # 16 个转导蛋白：由近到远先后启动
        k=np.arange(16); s.Gt=.15+4.87*k/15.; wd=np.array([s.f.width(57+x)*1e9 for x in s.Gt]); a=k*2.399963+.8; r=np.maximum(4.6+.5*k,.36*wd)*(1+.10*g.uniform(-1,1,16)); s.Gp=np.stack([r*np.cos(a),r*np.sin(a)*.50],-1); s.Ga=g.uniform(0,6.28,16)
        s.al=[body([(0,0,0,1.75,1.55,1.45),(1.7,1.2,.15,1.25,1.05,1.05)],3+v,150,5) for v in range(3)]                    # α：类 Ras 域加螺旋域
        tor=[(1.05*np.cos(a),1.05*np.sin(a),0,.95,.95,.85) for a in np.arange(7)*2*np.pi/7]; s.be=[body(tor+[(1.9,-1.1,-.1,.85,.6,.55)],13+v,150,1) for v in range(3)]   # βγ：七叶的环，旁边搭着 γ
        s.pd=[body([(-2.6,.3,0,2.3,2.0,2.0),(2.6,-.3,0,2.3,2.0,2.0),(-1.4,2.6,.7,1.9,1.7,1.7),(1.5,2.4,.7,1.9,1.7,1.7),(0,4.4,1.1,1.8,1.5,1.5)],23+v,330,5) for v in range(2)]   # 磷酸二酯酶：两条臂，15 纳米长
        s.Ra=[[rot3(*g.normal(0,.55,2),g.uniform(0,6.28)) for _ in range(2)] for _ in range(16)]
        n=34; s.Pp=np.stack([g.uniform(-215,215,n),g.uniform(-125,125,n)],-1); s.Pp=s.Pp[np.hypot(s.Pp[:,0],s.Pp[:,1]*1.6)>19]; s.Rp=[rot3(*g.normal(0,.35,2),g.uniform(0,6.28)) for _ in s.Pp]
        s.dec=g.normal(0,1,(90*4,7,3)); s.jp=g.uniform(0,6.28,(4096,3)); s.jf=g.uniform(.7,1.5,(4096,3))
    def jit(s,n,T,a,f=9.): # n：个数，或各自固定的编号（画面里多出别的分子时，原有的不会换步子）
        n=np.arange(n) if np.isscalar(n) else n; i=n%4096; k=(n//4096)*1.7; return a*(np.sin(T*f*s.jf[i]+s.jp[i]+k[:,None])+np.sin(T*f*1.83*s.jf[i][:,::-1]+2*s.jp[i][:,::-1]+k[:,None]))*.7
    def place(s,T,w): # 画面里有哪些视紫红质，各自的位置和微微的晃动
        lim=w*PAD*.5+4; M=s.M; vis=(np.abs(M[:,0])<lim)&(np.abs(M[:,1])<lim*s.H/s.W+3); vis[0]=True; idx=np.flatnonzero(vis); m=M[idx]; ph=s.ph[idx]; an=m[:,2]+.09*np.sin(T*1.7+ph[:,0])+.05*np.sin(T*3.9+ph[:,1]); wx=.22*np.sin(T*1.3+ph[:,2])+.14*np.sin(T*2.9+ph[:,3]); wy=.22*np.sin(T*1.1+ph[:,4])+.14*np.sin(T*3.3+ph[:,5]); wz=.16*np.sin(T*2.1+ph[:,0]); own=float(lens.sm(np.log(8.),np.log(20.),np.log(w))); sway=.12+.88*e_(12.,150.,w)      # 晃动的幅度跟着看得见的尺度走，近处只是微微颤
        return (idx,m,*[np.where(idx==0,q*(own*sway if k else 0.),m[:,2]+(q-m[:,2])*sway if k==0 else q*sway) for k,q in enumerate((an,wx,wy,wz))])
    def bodies(s,t,w): # 转导蛋白：早就停在膜上，随画面放宽从四边露出来，慢慢靠近，启动前后渐渐亮起、微微抬高，再裂成两半散开（起落都在一秒上下：若在十分之一秒里亮起来，软壳里的螺旋会像是凭空冒出来）；磷酸二酯酶稀疏地伏在膜上。返回 [(珠子 xyzr 与所属螺旋, 属性)]
        T=t+3; O=[]; lim=w*PAD*.5+6; gone=-.08*float(np.log(np.exp(-w/160/.08)+np.exp(-1/.08))); sway=.10+.90*e_(60.,200.,w)      # 散开的距离跟着画面宽长大，在画面上走得很慢；两百纳米以后就是真实的距离
        for i in range(16):
            a=t-s.Gt[i]; sp=max(a,0.); sp*=float(lens.sm(0.,1.6,sp)); go=(6.5*(np.sqrt(sp+.09)-.3)+3.2*sp)*gone; h=s.Ga[i]+.8*(np.sin(i)+(np.sin(T*.7+i)-np.sin(i))*sway); d=np.array([np.cos(s.Ga[i]+.7*np.sin(i)),np.sin(s.Ga[i]+.7*np.sin(i))]); hot=float(np.exp(-max(a,0)/.7)*lens.sm(-.8,.7,a)); lift=.45*hot; far=s.Gp[i]/(np.hypot(*s.Gp[i])+1e-6)*3.5*(1-float(lens.sm(-2.2,0.,a)))
            for kk,(bd,sg) in enumerate(((s.al[i%3],1.),(s.be[(i+i//3)%3],-1.))):
                bd=turnz(bd,s.Ra[i][kk]); c_,s_=np.cos(h),np.sin(h); x=bd[:,0]*c_-bd[:,1]*s_; y=bd[:,0]*s_+bd[:,1]*c_; off=d*sg*(2.15+go*(1.15 if sg>0 else .8)); wob=np.array([np.sin(T*1.9+i*2+sg),np.cos(T*1.6+i*3+sg)])*.35*sway
                p=np.stack([s.Gp[i,0]+far[0]+off[0]+wob[0]+x,s.Gp[i,1]+far[1]+off[1]+wob[1]+y,bd[:,2]+1.75+lift],-1)+s.jit(len(bd),T+i,.05*sway); q=np.zeros((len(p),4)); q[:,0]=2.; q[:,1]=(.45+.80*float(lens.sm(np.log(12.),np.log(34.),np.log(w))))*.6*hot; q[:,3]=.35+.5*((i*.618)%1); O.append((np.c_[p,bd[:,3:]],q))
        for i,c in enumerate(s.Pp):
            if abs(c[0])>lim+6 or abs(c[1])>lim*s.H/s.W+9: continue
            bd=turnz(s.pd[i%2],s.Rp[i]); b=.10*np.sin(T*.8+i); c_,s_=np.cos(b),np.sin(b); p=np.stack([c[0]+.5*sway*np.sin(T*.9+i)+bd[:,0]*c_-bd[:,1]*s_,c[1]+.5*sway*np.cos(T*.7+2*i)+bd[:,0]*s_+bd[:,1]*c_,bd[:,2]+1.9],-1)+s.jit(len(bd),T+i*1.3,.05*sway); q=np.zeros((len(p),4)); q[:,0]=1.55; q[:,3]=(i*.37)%1; O.append((np.c_[p,bd[:,3:]],q))
        return O
    def crowd(s,T,w,act): # 视紫红质的水合层。远处换成十四团的粗略外形，两种外形按权重此消彼长，轮廓是连着变的
        idx,m,an,wx,wy,wz=s.place(T,w); O=[]; lod=e_(90.,190.,w)
        for q,(V,wt) in enumerate(((s.V,1-lod),(s.VL,lod))):
            if wt<=.003: continue
            Bf=V[s.var[idx]].astype(np.float32); n=Bf.shape[1]
            if q==0: Bf[0]=opsin(act)
            Bf[0,:,:2]*=1+.05*act; Bf[0,:,2]+=.25*act*(q==0); Bf*=s.sz[idx][:,None,None].astype(np.float32); x0=Bf[...,:3]*s.an[idx][:,None]; pw=np.einsum('kmc,knc->knm',s.wd[idx],x0)+s.wp[idx][:,None]; Bf[...,:3]=x0+np.einsum('knm,kmc->knc',np.sin(pw),s.wa[idx])
            if q==0: rk=s.rk[(idx[:,None]*7919+np.arange(n)[None])%len(s.rk)]; rk[idx==0]=1.; Bf[...,3]*=rk; Bf[...,2]+=(rk-1.)*.45*(Bf[...,2]>0)
            B=np.einsum('kij,knj->kni',s.Rm[idx],Bf[...,:3]); ca,sa=np.cos(an)[:,None],np.sin(an)[:,None]; C=np.stack([m[:,0:1]+wx[:,None]+B[...,0]*ca-B[...,1]*sa,m[:,1:2]+wy[:,None]+B[...,0]*sa+B[...,1]*ca,B[...,2]+(wz+s.dz[idx])[:,None]],-1).reshape(-1,3)
            if q==0: C=C+s.jit((idx[:,None]*n+np.arange(n)).ravel(),T,.030)
            W=np.full(len(C),wt); 
            if q==0: W[:n]*=np.where(s.open,1.,e_(26.,80.,w))
            O.append((C,Bf[...,3].ravel(),np.repeat(s.tone[idx],n),W,np.where(np.arange(len(C))<n,act*.35,0.)))
            if q==0:
                D=C.reshape(len(idx),n,3); Wn=W.reshape(len(idx),n); cord=[]
                for p,B_ in LOOPS: E=np.einsum('ab,nbk->nak',B_,D[:,p]); wk=Wn[:,p]@B_.T; wk=np.minimum(wk[:,1:],wk[:,:-1]); cord.append((E[:,:-1].reshape(-1,3),E[:,1:].reshape(-1,3),np.where(wk>.6,wk,0.).ravel(),np.repeat(s.tone[idx],E.shape[1]-1),(idx[:,None]*173+len(cord)*41+np.arange(E.shape[1]-1)).ravel()))
                cord=[np.concatenate(x) for x in zip(*cord)]
        return O,cord if lod<.997 else None,(idx,m,an,wx,wy,wz)
    def actors(s,t,w):
        """这一刻画面里的全部东西：圆头圆柱 (n,8) 和属性 (n,5)：材质、深浅、芯、权重、激发"""
        T=t+3; tr=t+10; tau=s.f.real(57+t); P,Q=[],[]
        def put(a,ra,b,rb,kind,tone,core=0.,wt=1.,ex=0.):
            n=len(a); f=lambda x:np.broadcast_to(np.asarray(x,float),n)
            if n: P.append(np.c_[a,f(ra),b,f(rb)]); Q.append(np.stack([f(x) for x in (kind,tone,core,wt,ex)],-1))
        act=float(lens.sm(-3.3,.1,t)); crowd,cord,(idx,m,an,wx,wy,wz)=s.crowd(T,w,act); near=1-e_(45.,110.,w); side=1-e_(5.,14.,w); thin=wane(76.,109.,w); fl=s.lig.flash(tr)
        for c,r,tn,wt,ex in crowd: put(c,r,c,r,3,tn,0.,wt,ex)
        X=s.lig.pose(s.lig.iso(tr)); home=np.array([wx[0],wy[0],wz[0]])
        if w<85: k=1-e_(38.,85.,w); a,b=ligand(*X,tau,home-[0,0,.42],.10*e_(3.,12.,w)+.32*fl+.55*float(lens.sm(4.2,6.,tr))*e_(5.,16.,w)); a[:,[3,7]]*=k; b[:,2]*=k; b[:,3]*=wane(58.,85.,w); P.append(a); Q.append(b)      # 缩到看不清以后渐渐化进蛋白的光里
        if cord and near>.01: kr=lambda i:(.052+.040*((i*.618)%1))*near; put(cord[0],kr(cord[4]),cord[1],kr(cord[4]+1),1,cord[3],0.,cord[2]*thin*(w>6. or e_(3.,6.,w)))      # 螺旋露在膜外的一头，由环一个接一个连起来。粗细按分子自己的编号走，画面里多出别的分子时不会换
        def chain(c,r,j,main,tone,ex,k,vis=None): # 主链一节粗一节细，像真实的电子密度那样断断续续，不是一根匀粗的管子；侧链从它身上长出去
            r=np.where(main,r*(.50+.62*((np.arange(len(r))*.618)%1)),r)
            ok=(j>=0)&(np.linalg.norm(c-c[j],axis=1)<.40); ok=ok if vis is None else ok&vis
            for q,rr,kind,wt in ((ok&main&main[j],r,1,thin),(ok&~(main&main[j]),r*side,2,thin*wane(6.,13.4,w))):
                if wt<.004: continue
                i=np.flatnonzero(q); put(c[j[i]],rr[j[i]]*k,c[i],rr[i]*k,kind,tone,0.,wt,ex)
        if near>.01:
            c,r,j,mn=s.U[0]; d=rt.shake(c*10+[0,0,4.2],s.d0,X[0],s.lig.X0,tr,tau,s.ap)/10; h=s.H0[5]-s.H0.mean(0); d[:,:2]+=(s.hx==5)[:,None]*h/np.hypot(*h)*.50*act*lens.sm(-.9,1.2,c[:,2])[:,None]; chain(c+d+home,r,j,mn,s.tone[0],.35*act,near)      # 第 6 根螺旋慢慢向外摆开
            for k in range(len(idx)):
                i=idx[k]
                if i==0: continue
                c,r,j,mn=s.U[int(s.var[i])]; o=np.array([m[k,0]+wx[k],m[k,1]+wy[k],wz[k]+s.dz[i]*.6]); c=(c*s.sz[i])@s.Rm[i].T; vis=None
                if np.hypot(*m[k,:2])<7.: # 邻居伸进正中口袋里的部分不要
                    if i not in s.cut: x=m[k,2]; e=np.c_[m[k,0]+c[:,0]*np.cos(x)-c[:,1]*np.sin(x),m[k,1]+c[:,0]*np.sin(x)+c[:,1]*np.cos(x),c[:,2]+s.dz[i]*.6]; s.cut[i]=rt.clear(e*10+[0,0,4.2],s.lig.path,r*10+1.)
                    vis=s.cut[i]
                ck,sk=np.cos(an[k]),np.sin(an[k]); c=np.stack([c[:,0]*ck-c[:,1]*sk,c[:,0]*sk+c[:,1]*ck,c[:,2]],-1)+.009*np.sin(tau*(3.+s.ph[i,0]*.3)+np.arange(len(c))[:,None]*1.7+[0.,2.,4.]); chain(c+o,r,j,mn,s.tone[i],0.,near,vis)
        for b,q in s.bodies(t,w): # 转导蛋白和磷酸二酯酶：一团水合的软壳，里面几段螺旋
            k=b[:,4]<1000; put(b[k,:3],b[k,3],b[k,:3],b[k,3],3,q[k,3],0.,1.,q[k,1]); i=np.flatnonzero((b[1:,4]==b[:-1,4])&(b[1:,4]>=1000))
            if near>.01: u=.42+.55*((np.arange(len(b))*.618)%1); put(b[i,:3],b[i,3]*u[i]*near,b[i+1,:3],b[i+1,3]*u[i+1]*near,1,q[i,3],0.,thin,q[i,1])
        if w<9: # 水分子：慢慢漂、慢慢翻身
            c,h,ph=s.wat; k=1-e_(4.,9.,w); T_=tau; c=c+.05*np.sin(T_*.9+ph[:,:3])+.035*np.sin(T_*1.7+ph[:,3:]); u=h[:,0]+.5*np.sin(T_*.8+ph[:,:3]); v=h[:,1]+.5*np.sin(T_*1.1+ph[:,3:]); u=u/np.linalg.norm(u,axis=1,keepdims=True); v=v-(v*u).sum(1)[:,None]*u; v=v/np.linalg.norm(v,axis=1,keepdims=True)
            put(c,.082*k,c,.082*k,2,.35,0.,wane(5.,9.,w))
            for sg in (1,-1): e=c+.092*(.61*u+sg*.79*v); put(c,.050*k,e,.046*k,2,.35,0.,wane(5.,9.,w))
        return np.concatenate(P),np.concatenate(Q)
    def frame(s,t,w):
        T=s.shot['t0']+t-57; nm=w*1e9; G=np.zeros((16,3),np.float32); G[:,:2]=s.Gp; G[:,2]=T-s.Gt; P,Q=s.actors(T,nm); zf=-.42+1.50*e_(2.4,8.,nm); P=persp(P,nm,zf); k=look(nm); k['zf']=zf      # 焦点从分子慢慢移到蛋白顶上
        lo,hi=zf-min(1.3*nm+.05,3.0),zf+min(1.1*nm+.05,5.2); film=None
        if nm>2.: q=e_(2.,7.,nm); film=dict(sig=.42*q**1.5+1e-4,z=-.62,amp=.62,unit=1.,hole=1-e_(26.,80.,nm),deep=2.4,al=.26,tr=.42)
        L=s.R.draw(P,Q,nm,(lo,hi),k,film,s.f.real(57+T),G); X,Y=lens.grid(s.W,s.H,1.); fl=s.lig.flash(T+10); L=L*(1+(1.06-.55*(X*X+Y*Y)-1)*e_(14.,190.,nm))[...,None]
        return tone(L*(1+.22*fl)+.0035,nm).astype(np.float32)
make=Cascade
