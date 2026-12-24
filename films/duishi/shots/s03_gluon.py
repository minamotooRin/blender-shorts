"""第 3 段 夸克与胶子（Lumen 版）。真空作用量密度 = 随机规范场的平方和；三夸克之间的 Y 形通量管把涨落排开。
随时间连续演化：每个分量是两张随机场按相位旋转混合，统计性质不变，可无缝循环。
用法 python s03_gluon.py 输出.exr 宽 高 [t]"""
import sys, os; sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), *['..'] * 3)), os.path.dirname(os.path.abspath(__file__))]
import time
import numpy as np; from shortkit import lumen; from shortkit.noise import band3
import taichi as ti
OUT,W,H=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); t=float(sys.argv[4]) if len(sys.argv)>4 else 0.
NG=int(os.environ.get('NG','448')); SX,SY,SZ=2.9,1.68,1.15; shape=(NG,int(NG*SY/SX),int(NG*SZ/SX)); NN=192; PER=3.3
lumen.init(); V=lumen.Volume(shape,(SX,SY,SZ),W,H)
TH=float(os.environ.get('TH','1.15'))
KS=[(9.5,3),(22.,2),(47.,1),(5.,3)] # (特征数/周期, 分量数)
bank=[band3(NN,k,200+10*i+j+s*500) for i,(k,c) in enumerate(KS) for j in range(c) for s in (0,1)]; M=len(bank)
nz=ti.field(ti.f32,(M,NN,NN,NN)); nz.from_numpy(np.stack(bank)); q=ti.Vector.field(3,ti.f32,3); q.from_numpy(np.array([[-.66,-.34,.12],[.70,-.20,.02],[.02,.58,.10]],np.float32))
@ti.func
def smp(m,p):
    x=(p/PER+.5)*NN; i=ti.floor(x).cast(int); w=x-i; w=w*w*(3-2*w)*.35+w*.65; r=0.
    for a,b,c in ti.static(ti.ndrange(2,2,2)): r+=(w[0] if a else 1-w[0])*(w[1] if b else 1-w[1])*(w[2] if c else 1-w[2])*nz[m,(i[0]+a)%NN,(i[1]+b)%NN,(i[2]+c)%NN]
    return r
@ti.func
def ev(m,p,ph): return smp(2*m,p)*ti.cos(ph)+smp(2*m+1,p)*ti.sin(ph)
@ti.kernel
def field(t:ti.f32):
    n=ti.Vector(shape); S_=ti.Vector([SX,SY,SZ]); J=ti.Vector([.03,0.,.08])
    for I in ti.grouped(V.d):
        p=((I.cast(float)+.5)/n-.5)*S_; w=ti.Vector([ev(6,p,.35*t),ev(7,p,.31*t+1),ev(8,p,.27*t+2)]); u=p+w*.075
        a=0.; b=0.
        for i in ti.static(range(3)): v=ev(i,u,.9*t+i*2.1); a+=v*v/3
        for i in ti.static(range(2)): v=ev(3+i,u+w*.03,1.7*t+i*1.3); b+=v*v/2
        c=ev(5,u,2.9*t); act=a+.42*(b-1)*ti.min(a,1.6)+.12*c*ti.min(a,1.1)
        D=9.
        for i in ti.static(range(3)):
            e=q[i]-J; k=ti.max(0.,ti.min(1.,(p-J).dot(e)/e.dot(e))); z=p-J-k*e; z[2]*=.8; D=ti.min(D,z.norm())
        act*=(1-ti.exp(-(D/.25)**3))*(1+.55*ti.exp(-((D-.34)/.10)**2)); act*=1/(1+ti.exp((p[2]-.44-.08*w[0])/.04))*1/(1+ti.exp((-.52-p[2])/.05))
        k=ti.max(0.,ti.min(1.,(act-TH)/1.5)); V.d[I]=k*(.35+.65*k)*1.8+.018*ti.max(0.,ti.min(1.,(act-.35)/.6))
t0=time.time(); field(t); ti.sync(); t1=time.time()
KEY,AMB=float(os.environ.get('KEY','2.2')),float(os.environ.get('AMB','.02')); sg=float(os.environ.get('SG','17')); V.light(-.86,.40,.30,sg,.014,30,.10,.03); V.ambient(sg,.05); ti.sync(); t2=time.time()
V.render(2.7,sg*1.5,.92,SZ/float(os.environ.get('NS','200')),KEY,AMB,0.,0.,0.,.75); im=V.img.to_numpy(); t3=time.time()
if len(sys.argv)<=4: pass
for f in range(int(os.environ.get('REP','0'))): 
    a=time.time(); field(t+f*.03); b=time.time(); V.light(-.86,.40,.30,sg,.014,30,.10,.03); V.ambient(sg,.05); c=time.time(); V.render(2.7,sg*1.5,.92,SZ/200,KEY,AMB,0.,0.,0.,.75); d=time.time(); print(f'rep field {b-a:.2f} light {c-b:.2f} march {d-c:.2f} total {d-a:.2f}')
fade=.12+.88*np.clip((im[...,2]+.50)/.85,0,1)**1.4; C=im[...,0]*fade; rgb=np.stack([C,C*.985,C*.955],-1); lumen.write_exr(OUT,rgb); print(f'field {t1-t0:.2f} light {t2-t1:.2f} march {t3-t2:.2f} (含首次编译)')
if os.environ.get('SAVE'): np.save(os.environ['SAVE'],V.d.to_numpy())
