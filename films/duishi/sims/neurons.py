"""神经节细胞的骨架，单位微米：胞体、逐级分叉的树突、汇向视神经乳头的轴突。形态参数按哺乳动物神经节细胞的量级取，鲸类的胞体偏大。
用法 python neurons.py 输出.npz。每行一段：两端 x y z r，两端沿信号方向的路程（树突为负、轴突为正），细胞编号，类型(0 树突 1 轴突 2 胞体)"""
import sys, numpy as np
g=np.random.default_rng(23); O=np.array([2600.,-1250.]); S=[]; SO=[]
def tree(cid,p,a,r,dist,depth,kind=0,zz=0.):
    L=g.gamma(5.,15.)*(1.25 if depth<2 else 1.); st=6.; w=0.
    for _ in range(max(int(L/st),3)):
        w=.86*w+g.normal(0,.11); a+=w*.5; q=p+st*np.array([np.cos(a),np.sin(a)]); z2=zz+g.normal(0,.55); r2=max(r*.988,.42); S.append((*p,zz,r,*q,z2,r2,-dist,-(dist+st),cid,kind)); p,zz,r,dist=q,z2,r2,dist+st
        if g.random()<.05: SO.append((*p,zz+.3*r,r*1.55,-dist,cid))      # 小结节
    if depth<6 and r>.46 and dist<g.uniform(300,430):
        sp=g.uniform(.45,1.05); k=g.uniform(.35,.65); tree(cid,p,a+sp*k,r*g.uniform(.72,.86),dist,depth+1,kind,zz); tree(cid,p,a-sp*(1-k),r*g.uniform(.66,.82),dist,depth+1,kind,zz)
def axon(cid,p,z,a,r):
    d=0.; w=0.; bundle=g.normal(0,26)
    for i in range(700):
        to=O-p; n=np.arctan2(to[1],to[0]); y=np.arctan2(p[1]-O[1],p[0]-O[0]); lane=np.round(y/.085)*.085; pull=np.sin(lane-y)*np.linalg.norm(to)
        tgt=n+np.clip(-(pull+bundle*.35)/260.,-.45,.45)*(1-np.exp(-d/220.)); w=.8*w+g.normal(0,.035); a+=.10*np.arctan2(np.sin(tgt-a),np.cos(tgt-a))+w*.4; q=p+9*np.array([np.cos(a),np.sin(a)]); z2=z+.06*(16+6*np.sin(cid*1.7)-z); S.append((*p,z,r,*q,z2,r,d,d+9,cid,1)); p,z,d=q,z2,d+9
        if p[0]>1500 or abs(p[1])>900: break
C=[np.array([128.,54.])]
while len(C)<62:
    q=np.array([g.uniform(-1350,1350),g.uniform(-820,820)])
    if min(np.hypot(*(q-c)) for c in C)>150: C.append(q)
for cid,c in enumerate(C):
    R=g.uniform(11,21) if cid else 17.; z=g.normal(0,5.); n=g.integers(4,8); a0=g.uniform(0,6.283); SO.append((*c,z,R,0.,cid)); SO.append((*(c+R*.42*np.array([np.cos(a0),np.sin(a0)])),z-1,R*.80,0.,cid))
    for k in range(n):
        a=a0+6.283*(k+g.uniform(-.25,.25))/n
        if cid==0 and k==0: a=np.arctan2(-54,-128)
        tree(cid,c+R*.72*np.array([np.cos(a),np.sin(a)]),a,g.uniform(1.9,3.2),R,0,0,z)
    to=O-c; a=np.arctan2(to[1],to[0])+g.normal(0,.7); axon(cid,c+R*.8*np.array([np.cos(a),np.sin(a)]),z+2,a,g.uniform(.95,1.6))
for k in range(70): # 从画面外远处来的轴突，成束穿过
    p=np.array([-1500.,g.uniform(-1300,1500)]); to=O-p; axon(100+k,p,14.,np.arctan2(to[1],to[0]),g.uniform(.7,1.3))
np.savez_compressed(sys.argv[1],seg=np.array(S,np.float32),soma=np.array(SO,np.float32)); print('段',len(S),'胞体与结节',len(SO))
