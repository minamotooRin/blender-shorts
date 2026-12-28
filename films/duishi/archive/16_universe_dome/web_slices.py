"""从 5 亿光年量级到 400 亿光年量级的宇宙网薄片：把 nbody.py 演化出的粒子转到镜头坐标，取出焦平面所在的一层。
画面正中放模拟里质量最大的星系团，代表后发座星系团；朝向选成一道“墙”横贯画面，代表 CfA2 长城。
牧夫座空洞放在它的真实方位（离轴 30 度，直径约 4 亿光年），用径向膨胀把那里的星系推向四周；推力有起伏，所以边界参差，洞里仍有零星星系和几缕细丝。
粒子之间按初始格点插值出更多星系，所以近看也有连续的薄片和细丝。盒子是周期的，斜着切就不会看出重复。
用法 python web_slices.py 粒子.npz 输出目录
输出（单位 Mpc，右为 +x，上为 +y）：near/mid/wide.npy 列为 x、y、log10 密度；flow.npy 为物质流的路径；far*.npy 为更大范围的密度图。"""
import sys,os,time; import numpy as np; from numba import njit,prange
CEN=np.array([422.526,301.432,464.193]); ROT=None
VOID=np.array([76.3,80.8,0.]); RV=57.; HALF=17.     # 空洞中心与半径；薄片半厚
def rot():
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_quat(np.array(QUAT)).as_matrix()
QUAT=[-0.0843111, -0.29496352, 0.42469512, -0.85177592]
@njit(fastmath=True)
def h3(i,s): # 0-1 散列
    x=np.uint64(i)*np.uint64(0x9E3779B97F4A7C15)+np.uint64(s)*np.uint64(0xBF58476D1CE4E5B9); x^=x>>np.uint64(30); x*=np.uint64(0xBF58476D1CE4E5B9); x^=x>>np.uint64(27); x*=np.uint64(0x94D049BB133111EB); x^=x>>np.uint64(31); return float(x>>np.uint64(40))/16777216.
@njit(fastmath=True)
def hollow(x,y,z,V,R):
    """把空洞里的物质推向四周。推力随位置起伏：有的地方推得干净，有的地方几乎不动，于是边界参差，洞里还留着几缕很细的纤维"""
    dx=x-V[0]; dy=y-V[1]; dz=z-V[2]; r=np.sqrt(dx*dx+dy*dy+dz*dz)+1e-6; a=dx/r; b=dy/r; c=dz/r
    w=1+.17*np.sin(2.3*a+1.1*b+.6)+.15*np.sin(3.9*b-2.1*c+2.)+.10*np.sin(6.1*c+4.3*a+4.)+.07*np.sin(9.7*a-7.9*b+1.)
    n=.50*np.sin(dx*.119+1.1*np.sin(dy*.083+.7)+1.3)*np.sin(dy*.107+1.2*np.sin(dz*.097)+.4)+.38*np.sin(dy*.171+1.3*np.sin(dx*.137)+2.6)*np.sin(dz*.153+.9)+.30*np.sin(dx*.263+dy*.191+1.1*np.sin(dy*.229))*np.sin(dy*.247-dx*.143+dz*.21)
    st=min(max(.50+1.15*n,0.),1.); st*=st; A=(R*w)**3*st*(1-np.exp(-(r/9.)**2)); q=(r*r*r+A)**(1/3.)/r
    return V[0]+dx*q,V[1]+dy*q,V[2]+dz*q
def copies(M,c0,L,X,Y,Z): # 哪些周期副本会碰到这块薄片
    k=int(np.ceil((np.hypot(X,Y)+L)/L))+1; g=np.arange(-k,k+1); a=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3); q=((a+.5)*L-c0)@M.T; h=np.abs(M).sum(1)*L/2; ok=(np.abs(q[:,0])<X+h[0])&(np.abs(q[:,1])<Y+h[1])&(np.abs(q[:,2])<Z+h[2]); return a[ok].astype(np.float32)*L
@njit(parallel=True,fastmath=True)
def pick(pos,dens,N,L,M,c0,cp,X,Y,H,nc,V,R,cap,seed):
    nt=len(cap)-1; out=np.empty((cap[-1],3),np.float32); cnt=np.zeros(nt,np.int64)
    for t in prange(nt):
        p0=cap[t]; n=0
        for q in range(len(cp)):
            for i in range(N**3*t//nt,N**3*(t+1)//nt):
                x=pos[i,0]+cp[q,0]-c0[0]; y=pos[i,1]+cp[q,1]-c0[1]; z=pos[i,2]+cp[q,2]-c0[2]; w=M[2,0]*x+M[2,1]*y+M[2,2]*z
                if abs(w)>H+70: continue
                u=M[0,0]*x+M[0,1]*y+M[0,2]*z
                if abs(u)>X+70: continue
                v=M[1,0]*x+M[1,1]*y+M[1,2]*z
                if abs(v)>Y+70: continue
                a=i//(N*N); b=i//N%N; c=i%N
                for k in range(nc):
                    x_,y_,z_,ld=x,y,z,np.log10(max(dens[i],1e-2))
                    if nc>1: # 在初始格点的一个小格里插值，得到同一张物质薄片上的另一个点
                        f=(h3(i*37+k,1),h3(i*37+k,2),h3(i*37+k,3)); sx=sy=sz=sl=0.
                        for e in range(8):
                            da,db,dc=e>>2,(e>>1)&1,e&1; j=((a+da)%N)*N*N+((b+db)%N)*N+(c+dc)%N; g=(f[0] if da else 1-f[0])*(f[1] if db else 1-f[1])*(f[2] if dc else 1-f[2]); d0=pos[j,0]-pos[i,0]; d1=pos[j,1]-pos[i,1]; d2=pos[j,2]-pos[i,2]; d0-=L*np.round(d0/L); d1-=L*np.round(d1/L); d2-=L*np.round(d2/L); sx+=g*d0; sy+=g*d1; sz+=g*d2; sl+=g*np.log10(max(dens[j],1e-2))
                        x_=x+sx; y_=y+sy; z_=z+sz; ld=sl
                    p=M[0,0]*x_+M[0,1]*y_+M[0,2]*z_; r=M[1,0]*x_+M[1,1]*y_+M[1,2]*z_; s=M[2,0]*x_+M[2,1]*y_+M[2,2]*z_
                    if h3(i*37+k,5)>(.10 if nc>9 else .22 if nc>1 else .50): p,r,s=hollow(p,r,s,V,R)   # 留一部分不推：画面越宽，单看空洞越容易像一个洞，所以留得越多
                    if abs(p)>X or abs(r)>Y: continue
                    q_=min(max((H+3-abs(s))/6,0.),1.)
                    if h3(i*37+k,4)>q_: continue
                    if p0+n<cap[t+1]: out[p0+n,0]=p; out[p0+n,1]=r; out[p0+n,2]=ld; n+=1
        cnt[t]=n
    return out,cnt
def region(pos,dens,L,M,X,Y,nc,seed=0):
    N=round(len(pos)**(1/3)); t0=time.time(); cp=copies(M,CEN,L,X+70,Y+70,HALF+70); est=int(4*X*Y*(2*HALF+3)/L**3*len(pos)*nc*(12 if nc>9 else 3.2))+200000; nt=16; cap=np.linspace(0,est,nt+1).astype(np.int64); o,c=pick(pos,dens,N,L,M,CEN,cp,X,Y,HALF,nc,VOID,RV,cap,seed); a=np.concatenate([o[cap[t]:cap[t]+c[t]] for t in range(nt)]); print(f'{2*X:.0f}x{2*Y:.0f} Mpc 副本 {len(cp)} 星系 {len(a)} 最满 {(c/np.diff(cap)).max():.2f} 用时 {time.time()-t0:.0f}s',flush=True); return a
@njit(parallel=True,fastmath=True)
def bigmap(pos,cls,L,M,c0,cp,W,H,px,h,nt,nc,V,R):
    g=np.zeros((nt,nc,H,W),np.float32); n=len(pos)
    for t in prange(nt):
        for q in range(len(cp)):
            for i in range(n*t//nt,n*(t+1)//nt):
                x=pos[i,0]+cp[q,0]-c0[0]; y=pos[i,1]+cp[q,1]-c0[1]; z=pos[i,2]+cp[q,2]-c0[2]; w=M[2,0]*x+M[2,1]*y+M[2,2]*z
                if abs(w)>h+70: continue
                u=M[0,0]*x+M[0,1]*y+M[0,2]*z; v=M[1,0]*x+M[1,1]*y+M[1,2]*z
                if u*u+v*v<62500. and h3(i*37,5)>.50: u,v,w=hollow(u,v,w,V,R)
                if abs(w)>h: continue
                a=u/px+W/2-.5; b=H/2-v/px-.5; k=int(np.floor(a)); j=int(np.floor(b))
                if k<0 or j<0 or k>=W-1 or j>=H-1: continue
                f=a-k; e=b-j; c=cls[i]; g[t,c,j,k]+=(1-f)*(1-e); g[t,c,j,k+1]+=f*(1-e); g[t,c,j+1,k]+=(1-f)*e; g[t,c,j+1,k+1]+=f*e
    o=np.zeros((nc,H,W),np.float32)
    for j in prange(H):
        for t in range(nt):
            for c in range(nc): o[c,j]+=g[t,c,j]
    return o
HS=np.array([.62,.42,.26,.15,.09])*500/256*1.45   # 各密度级的平滑长度（Mpc），与全貌的天球薄壳相同
def smooth(g,px,mean):
    import cv2; m=np.zeros(g.shape[1:],np.float32)
    for k in range(5): m+=cv2.GaussianBlur(g[k],(0,0),max(HS[k]/px*(1.7 if k==0 else 1.),.55))
    return m/mean
@njit(parallel=True,fastmath=True)
def trace(p,gx,gy,gz,c,step,n):
    N=gx.shape[0]; o=np.empty((len(p),n,3),np.float32)
    for i in prange(len(p)):
        q0,q1,q2=p[i,0],p[i,1],p[i,2]
        for s in range(n):
            o[i,s,0]=q0; o[i,s,1]=q1; o[i,s,2]=q2
            for _ in range(2):
                a=int(np.floor(q0/c))%N; b=int(np.floor(q1/c))%N; d=int(np.floor(q2/c))%N; u,v,w=gx[a,b,d],gy[a,b,d],gz[a,b,d]; m=np.sqrt(u*u+v*v+w*w)+1e-6; k=step*min(m/.05,1.)/m; q0+=u*k; q1+=v*k; q2+=w*k
    return o
if __name__=='__main__':
    src,D=sys.argv[1],sys.argv[2]; os.makedirs(D,exist_ok=True); which=sys.argv[3:] or ['near','mid','wide','flow','far0','far1']; z=np.load(src); pos,dens,L=z['pos'],z['dens'],float(z['L']); M=rot().astype(np.float64)
    for n,X,Y,nc in (('near',132,75,27),('mid',365,207,5),('wide',900,508,1)):
        if n in which: np.save(f'{D}/{n}.npy',region(pos,dens,L,M,X,Y,nc))
    if 'flow' in which: # 物质沿纤维流向节点：在平滑后的密度场里顺着坡度走
        from scipy.ndimage import gaussian_filter; g=np.load(src.replace('.npz','_grid.npy')).astype(np.float32); c=L/g.shape[0]; G=np.log(np.maximum(gaussian_filter(g,2.2/c,mode='wrap'),.02)); s=G; gx,gy,gz=[((np.roll(s,-1,a)-np.roll(s,1,a))/(2*c)).astype(np.float32) for a in range(3)]; r=np.random.default_rng(3); X,Y=900,508; out=[]
        for q in copies(M,CEN,L,X,Y,HALF):
            i=r.choice(len(pos),1500000,replace=False); i=i[(dens[i]>1.2)&(dens[i]<25)]; P=pos[i]; u=(P+q-CEN)@M.T; ok=(np.abs(u[:,0])<X)&(np.abs(u[:,1])<Y)&(np.abs(u[:,2])<HALF); P=P[ok]
            if len(P): out.append(((trace(P,gx,gy,gz,c,1.15,9)+q-CEN)@M.T.astype(np.float32)).astype(np.float32))
        o=np.concatenate(out); d=np.linalg.norm(o-VOID.astype(np.float32),axis=-1); o=o[(d.min(1)>RV*.85)]; np.save(f'{D}/flow.npy',o[...,:2].reshape(len(o),-1)); print('物质流路径',len(o),flush=True)
    for n,W,H,px in (('far0',6000,3376,.90),('far1',6400,3600,2.4)):
        if n in which: t0=time.time(); cls=np.searchsorted(np.array([1.,3.,9.,30.]),dens).astype(np.int8); g=bigmap(pos,cls,L,M,CEN,copies(M,CEN,L,W*px/2+70,H*px/2+70,HALF+70),W,H,px,HALF,int(os.environ.get('NUMBA_NUM_THREADS','4')) if int(os.environ.get('NUMBA_NUM_THREADS','4'))<9 else 8,5,VOID,RV); m=smooth(g,px,len(pos)/L**3*2*HALF*px*px); np.savez(f'{D}/{n}.npz',m=m.astype(np.float16),px=px); print(n,m.shape,'平均 %.2f 最大 %.0f'%(m.mean(),m.max()),f'{time.time()-t0:.0f}s',flush=True)
    open(D+'/ok','w').write('1')
