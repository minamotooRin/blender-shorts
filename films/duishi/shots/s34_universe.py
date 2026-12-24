"""第 34 段 全貌：镜头在球面上，180° 等距视场恰好装下整个可观测宇宙。输入 webshell.py 的分层天球。
颜色有依据：星系团里以年老的红黄色椭圆星系为主，纤维上多是还在造星的蓝色星系（形态—密度关系），所以节点偏金、纤维偏蓝。
用法 python s34_universe.py 天球.npz 输出.exr 宽 高 [圆直径占画面高的比例]"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, cv2; from shortkit import lumen
z=np.load(sys.argv[1]); m,dist=z['slabs'],z['dist']; OUT,W,H=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); D=float(sys.argv[5]) if len(sys.argv)>5 else .94
e=lambda k,v:float(os.environ.get(k,v)); n=m.shape[1]; k=n/2160; u=(np.arange(n)+.5)/n*2-1; r=np.hypot(*np.meshgrid(u,u)); mu=np.cos(np.minimum(r,1)*np.pi/2); rng=np.random.default_rng(3); C=lambda *a:np.array(a,np.float32); B=lambda a,s:cv2.GaussianBlur(a,(0,0),max(s*k,.3))
LW=[float(v) for v in os.environ.get('LW','1.0,.95,.80,.62,.46,.34,.24,.18').split(',')]
fil,mid,gold,core=C(.17,.36,.88),C(.60,.50,.88),C(1.,.58,.22),C(1.,.85,.60)
ss=lambda g,a,b:(lambda t:t*t*(3-2*t))(np.clip((g-a)/(b-a),0,1))[...,None]
def tint(g): c=fil*(1-ss(g,.15,.75))+mid*ss(g,.15,.75); c=c*(1-ss(g,.55,1.05))+gold*ss(g,.55,1.05); return c*(1-ss(g,1.15,1.8))+core*ss(g,1.15,1.8)
I=np.zeros((n,n,3),np.float32)
for i in range(len(m)):
    a=m[i]; f=(max(dist[i],60)/170)**-.35; near=np.log10(B(a,5*f)*.75+B(a,14*f)*.45+1e-3); g=np.log10(np.maximum(a,1e-3)); c=tint(near+.12)
    web=np.clip((g+.25)/e('RNG','1.9'),0,1.5)**e('GAM','2.0')                       # 星系连成的细丝
    gas=np.clip(B(a,3.2*f),0,6)*.045+np.clip(B(a,11*f),0,5)*.040+np.clip(B(a,38*f),0,3)*.020       # 纤维里弥散的热气体：柔和的底光
    p=np.clip(a,0,40)**1.2; N=rng.poisson(p*e('NP','.028')/(k*k)*(.6+.1*i)); s=np.where(N>0,np.minimum(rng.pareto(1.5,(n,n))+.2,45),0).astype(np.float32); s=B(s,.62)*1.4+B(s,2.4)*2.2   # 单个星系群的星点
    halo=np.maximum(a-9,0); halo=np.minimum(halo,120); halo=B(halo,7*f)*.055+B(halo,26*f)*.10                       # 星系团的辉光
    w=LW[i]; I+=((web*.80)[...,None]*c+gas[...,None]*(c*.6+fil*.4)*e('GAS','1.')+(s*e('PA','.10'))[...,None]*(c*.6+.4*C(1,.95,.9))+halo[...,None]*gold*e('HALO','1.'))*w
I=I*e('GN','.9')+C(.0035,.005,.013); I*=(np.clip(mu,0,1)**.28)[...,None]*np.clip((1-r)*n/2/3,0,1)[...,None]            # 视线越靠边穿过的宇宙越薄
I+=(np.exp(-((r-.992)/.012)**2)*(r<1)*e('RIM','.05'))[...,None]*C(1.,.50,.22)*np.clip((1-r)*n/2/2,0,1)[...,None]                       # 最边缘是最古老的光：3000 K 等离子体的余晖，极淡
S=int(round(H*D)); I=cv2.resize(I,(S,S),interpolation=cv2.INTER_AREA); out=np.zeros((H,W,3),np.float32); y0=(H-S)//2; x0=(W-S)//2; out[y0:y0+S,x0:x0+S]=I
b=np.minimum(out,5); out+=cv2.GaussianBlur(b,(0,0),W*.010)*.07+cv2.GaussianBlur(b,(0,0),W*.045)*.07
lumen.write_exr(OUT,out); print(np.percentile(I,[50,90,99,99.9]))
