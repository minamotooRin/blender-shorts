"""第 34 段 全貌：镜头在球面上，180° 等距视场恰好装下整个可观测宇宙。输入 skybake.py 的分层天球。
用法 python s34_universe.py 天球.npz 输出.exr 宽 高 [圆直径占画面高的比例]"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, cv2; from shortkit import lumen
z=np.load(sys.argv[1]); m,dist=z['slabs'],z['dist']; OUT,W,H=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); D=float(sys.argv[5]) if len(sys.argv)>5 else .90
n=m.shape[1]; u=(np.arange(n)+.5)/n*2-1; r=np.hypot(*np.meshgrid(u,u)); mu=np.cos(np.minimum(r,1)*np.pi/2)
LW=[float(v) for v in os.environ.get('LW','.10,.22,.42,.62,.70,.62,.50,.36,.24,.16').split(',')]; warm,cool=np.array([1.,.93,.84]),np.array([.80,.90,1.]); I=np.zeros((n,n,3),np.float32)
for i in range(len(m)):
    g=np.log10(np.maximum(m[i],1e-2)); k=np.clip((g+.25)/float(os.environ.get('RNG','1.75')),0,1.6); k=k**float(os.environ.get('GAM','2.1')); t=i/(len(m)-1)
    hot=np.clip((g-.75)/1.,0,1)[...,None]; c=cool*(1-hot)+warm*hot; I+=(k[...,None]*c*LW[i]).astype(np.float32)
I*=float(os.environ.get('GN','.30'))
I*=(np.clip(mu,0,1)**.45)[...,None]*np.clip((1-r)*n/2/3,0,1)[...,None]            # 视线越靠边穿过的宇宙越薄
S=int(round(H*D)); I=cv2.resize(I,(S,S),interpolation=cv2.INTER_AREA); out=np.zeros((H,W,3),np.float32); y0=(H-S)//2; x0=(W-S)//2; out[y0:y0+S,x0:x0+S]=I; lumen.write_exr(OUT,out); print(np.percentile(I,[50,99,99.9]))
