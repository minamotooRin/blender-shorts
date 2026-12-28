"""宇宙篇的星系：把引力模拟的粒子摆成一只“碗”。从长城到全貌，镜头看的都是这同一批点，所以没有接缝。
碗底是我们：后发座星系团、长城和牧夫座空洞在这里，是一片几乎平的薄层；越往外薄层越向镜头弯起来，弯到半个球为止，碗口就是可观测宇宙的边。镜头一直往后退，碗壁便从画面四周收进来，最后合成一个圆。
碗里的长度只在中间两三亿秒差距内是真的；再往外距离按对数收短，结构画大到 1.5、2.4、3.4 倍，否则全是比像素还细的绒毛。碗壁后面还有两层更远、更暗、更红的网。
每个倍频程放差不多一样多的点；粒子之间按初始格点插值，近看也有连续的薄片和细丝。
用法 python cosmos_points.py 受约束模拟.npz 普通模拟.npz 输出.npz
输出：p 列为 x、y、z（兆秒差距，太阳为原点，右、上、朝镜头）；d 为 log10 密度；a 为每个点代表多大一块面积；k 为所在层；near 为碗底中央的平面表，供后发座一段用"""
import sys,time; import numpy as np; from numba import njit,prange; from scipy.spatial.transform import Rotation as Rot
RS=800.; C0=(1.2,1.3893); EDGE=np.pi/2*RS
@njit(fastmath=True)
def h3(i,s):
    x=np.uint64(i)*np.uint64(0x9E3779B97F4A7C15)+np.uint64(s)*np.uint64(0xBF58476D1CE4E5B9); x^=x>>np.uint64(30); x*=np.uint64(0xBF58476D1CE4E5B9); x^=x>>np.uint64(27); x*=np.uint64(0x94D049BB133111EB); x^=x>>np.uint64(31); return float(x>>np.uint64(40))/16777216.
@njit(fastmath=True)
def ss(a,b,x): t=min(max((x-a)/(b-a),0.),1.); return t*t*(3-2*t)
@njit
def wall(x,y,z): # 离长城帘幕多近（0–1），与 nbody.py 里的约束是同一张面。薄层之外多取一截帘幕，长城才够亮；往两端越取越薄、厚薄不匀，所以它散进周围的网里，没有断头
    d=(y-.42*z-9*np.sin(z/24.+x/57.)-(.07*x+33*np.sin(x/70.+.25)+7*np.sin(x/27.+1.2)))*.84; e=ss(-205.,-30.,x)*(1-ss(110.,225.,x)); h=92.*e*(.72+.28*np.sin(x/21.+.7)*np.sin(x/8.3+z/40.)); return np.exp(-.5*(d/11.)**2)*(1-ss(.68,1.,abs(z)/(h+1e-3)))*min(1.,h/22.)
def copies(M,c0,L,R,Z):
    k=int(np.ceil((R*1.5+L)/L))+1; g=np.arange(-k,k+1); a=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3); q=((a+.5)*L-c0)@M.T; h=np.abs(M).sum(1)*L/2; ok=(np.abs(q[:,0])<R+h[0])&(np.abs(q[:,1])<R+h[1])&(np.abs(q[:,2])<Z+h[2]); return (a[ok]*L).astype(np.float32)
@njit(parallel=True)   # 不开 fastmath：开了会让长城附近的点整片丢失
def pick(pos,dens,N,L,M,c0,cp,g,H,off,ring,nc,cap,own):
    """ring：内圈起止、外圈起止（碗面上的弧长），两层在重叠处按概率交接；g 放大倍数；H 半厚；off 离碗面多深；nc 每个粒子插成几个"""
    nt=len(cap)-1; O=np.empty((cap[-1],4),np.float32); cnt=np.zeros(nt,np.int64); n3=N**3; ro=(ring[3]+5)/g
    for t in prange(nt):
        n=0
        for q in range(len(cp)):
            for i in range(n3*t//nt,n3*(t+1)//nt):
                x=pos[i,0]+cp[q,0]-c0[0]; y=pos[i,1]+cp[q,1]-c0[1]; z=pos[i,2]+cp[q,2]-c0[2]; w=M[2,0]*x+M[2,1]*y+M[2,2]*z
                if abs(w)>(100. if own else H+4): continue
                u=M[0,0]*x+M[0,1]*y+M[0,2]*z; v=M[1,0]*x+M[1,1]*y+M[1,2]*z; r=np.sqrt(u*u+v*v)
                if r>ro: continue
                a=i//(N*N); b=i//N%N; c=i%N; nk=nc
                if own: r_=r; nk=nc*8 if r_<62 else nc*3 if r_<125 else nc
                for k in range(nk):
                    f0=h3(i*131+k,1); f1=h3(i*131+k,2); f2=h3(i*131+k,3); sx=sy=sz=sl=0.
                    for e in range(8):
                        da,db,dc=e>>2,(e>>1)&1,e&1; j=((a+da)%N)*N*N+((b+db)%N)*N+(c+dc)%N; G=(f0 if da else 1-f0)*(f1 if db else 1-f1)*(f2 if dc else 1-f2); d0=pos[j,0]-pos[i,0]; d1=pos[j,1]-pos[i,1]; d2=pos[j,2]-pos[i,2]; sx+=G*(d0-L*np.round(d0/L)); sy+=G*(d1-L*np.round(d1/L)); sz+=G*(d2-L*np.round(d2/L)); sl+=G*np.log10(max(dens[j],1e-2))
                    X=x+sx; Y=y+sy; Z=z+sz; s=.05+.55*ss(.5,1.8,sl); s*=.35+1.3*h3(i*131+k,6)**2; an=6.2832*h3(i*131+k,7); rr=np.sqrt(-2*np.log(h3(i*131+k,8)+1e-7)); an2=6.2832*h3(i*131+k,9); X+=s*rr*np.cos(an); Y+=s*rr*np.sin(an); Z+=s*rr*np.cos(an2)   # 密处早已搅匀，散开插值留下的折痕
                    p=(M[0,0]*X+M[0,1]*Y+M[0,2]*Z)*g; q_=(M[1,0]*X+M[1,1]*Y+M[1,2]*Z)*g; h=(M[2,0]*X+M[2,1]*Y+M[2,2]*Z); keep=min(max((H+3-abs(h))/6,0.),1.)
                    if own: keep=max(keep,wall(X+c0[0]-L/2,Y+c0[1]-L/2,Z+c0[2]-L/2))
                    h*=g; r=np.sqrt(p*p+q_*q_)+1e-6; u_=ss(ring[0],ring[1],r) if ring[1]>0 else 1.; keep*=1-ss(ring[2],ring[3],r); h_=h3(i*131+k,4)
                    if h3(i*131+k,5)>u_ or h_>keep: continue
                    if cap[t]+n>=cap[t+1]: break
                    A=RS-off; th=r/RS; rh=(A-h)*np.sin(th); o=cap[t]+n; O[o,0]=p/r*rh; O[o,1]=q_/r*rh; O[o,2]=RS-(A-h)*np.cos(th); O[o,3]=sl; n+=1
        cnt[t]=n
    return O,cnt
def level(z,M,c0,g,H,off,ring,nc,est,own=False):
    t0=time.time(); pos,dens,L=z; N=round(len(pos)**(1/3)); cp=copies(M,c0,L,ring[3]/g+3,100. if own else H+4); nt=16; cap=np.linspace(0,int(est),nt+1).astype(np.int64); o,c=pick(pos,dens,N,L,M.astype(np.float64),c0.astype(np.float64),cp,float(g),float(H),float(off),np.array(ring,np.float64),nc,cap,own); o=np.concatenate([o[cap[t]:cap[t]+c[t]] for t in range(nt)]); print(f'弧长 {ring} 放大 {g} 深 {off}：{len(o)/1e6:.1f} 百万点，最满 {(c/np.diff(cap)).max():.2f}，副本 {len(cp)}，{time.time()-t0:.0f} 秒',flush=True); return o
if __name__=='__main__':
    ld=lambda f:(lambda z:(z['pos'],z['dens'],float(z['L'])))(np.load(f)); w=ld(sys.argv[1]); pos,dens,L=w; q=np.linalg.norm(pos-L/2,axis=1)<14; i=np.where(q)[0]; k=i[np.argsort(-dens[i])[:400]]; c=np.median(pos[k],0); print('后发座落在盒子中心旁',np.round(c-L/2,1)); I=np.eye(3); P,D,A,K=[],[],[],[]
    def add(o,area,k,mult=None): P.append(o[:,:3]); D.append(o[:,3].astype(np.float16)); A.append((np.full(len(o),area) if mult is None else area/mult).astype(np.float32)); K.append(np.full(len(o),k,np.int8))
    nb=lambda z:len(z[0])/z[2]**3
    nc=5; H=22.; o=level(w,I,c,1.,H,0.,(0.,0.,190.,245.),nc,72e6,own=True); r=np.hypot(o[:,0],o[:,1])
    q=(r<9)&(o[:,3]>1.2); h,e,_=np.histogram2d(o[q,0],o[q,1],bins=72,range=[[-9,9]]*2); x=(e[:-1]+e[1:])/2; h[np.hypot(x[:,None],x)<2.4]=0; i,j=np.unravel_index(h.argmax(),h.shape); d=np.hypot(o[:,0]-x[i],o[:,1]-x[j]); t=np.clip((d-.7)/2.3,0,1); o=o[np.random.default_rng(3).random(len(o))<.13+.87*t*t*(3-2*t)]; print('模拟里紧挨着后发座还有一个差不多大的团，真实的天空里没有，削成小群：',x[i],x[j])
    x,y=o[:,0].copy(),o[:,1].copy(); t=np.clip((-50-x)/50,0,1); o[:,1]-=t*t*(3-2*t)*15*np.sin((-50-x)/31)*(1-np.clip((np.abs(y+35)-60)/90,0,1)); o[:,1]+=np.clip(np.hypot(x,y)/40-.3,0,1)*3.6*np.sin(x/17+y/43+.6); r=np.hypot(o[:,0],o[:,1])   # 长城西段太直，整片轻轻弯一弯
    q=np.random.default_rng(4).random(len(o))>.62*np.clip((o[:,3]-1.5)/.7,0,1)*np.clip((r-4)/5,0,1)*np.clip((92-r)/40,0,1); o,r=o[q],r[q]   # 附近别的团核心稀一些，最亮的节点始终是后发座
    m=np.where(r<62,8,np.where(r<125,3,1)); add(o,1/(nb(w)*2*H*nc),0,m); near=np.concatenate([o[r<150][:,:2],o[r<150][:,3:]],1)
    n=300000; g=np.random.default_rng(41); R=.42*np.sqrt((1-g.random(n)*.9996)**(-1/1.05)-1); v=g.normal(size=(n,3)); v/=np.linalg.norm(v,axis=1)[:,None]; q=v*R[:,None]*[1.2,.85,1.]; t=np.stack([q[:,0]*np.cos(.35)-q[:,1]*np.sin(.35),q[:,0]*np.sin(.35)+q[:,1]*np.cos(.35),q[:,2],np.clip(2.9-1.1*np.log10(1+R/.36)+g.normal(0,.1,n),.4,3.)],1).astype(np.float32); add(t,1/(nb(w)*2*H*nc*8),0)   # 后发座：全网最亮的节点再收紧一些
    del w,pos,dens; z=ld(sys.argv[2]); B=nb(z); rot=lambda *a:Rot.from_euler('xyz',a).as_matrix(); L=z[2]; cc=lambda *a:np.array(a)*L
    for k,(M,c,g,H,off,ring,nc,est) in enumerate([(rot(.61,1.03,.37),cc(.13,.41,.27),1.5,18.,0.,(190.,245.,380.,470.),6,20e6),(rot(1.71,.43,2.1),cc(.63,.21,.77),2.4,15.,0.,(380.,470.,680.,840.),6,24e6),(rot(.31,2.03,1.2),cc(.33,.71,.47),3.4,13.,0.,(680.,840.,EDGE-9,EDGE),7,26e6),
        (rot(2.1,.7,.9),cc(.83,.11,.37),2.0,14.,-190.,(0.,0.,600.,780.),1,8e6),(rot(.9,1.9,.2),cc(.23,.51,.87),3.2,13.,-420.,(0.,0.,950.,1100.),1,10e6),(rot(1.2,.2,1.7),cc(.43,.91,.07),3.0,14.,-200.,(600.,780.,950.,1100.),1,10e6)]):
        o=level(z,M,c,g,H,off,ring,nc,est); add(o,g*g/(B*2*H*nc),0 if k<3 else 2 if k==4 else 1)
    P=np.concatenate(P); P[:,0]+=C0[0]; P[:,1]+=C0[1]; j=np.random.default_rng(1).permutation(len(P)); np.savez(sys.argv[3],p=P[j].astype(np.float32),d=np.concatenate(D)[j],a=np.concatenate(A)[j],k=np.concatenate(K)[j],near=near.astype(np.float32)); print(len(P)/1e6,'百万点')
