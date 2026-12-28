"""视黄醛的真实几何：由键长、键角和二面角逐个原子搭出 11-顺式和全反式两种构象，并以第 11 号碳为原点摆进镜头。长度单位：埃。"""
import numpy as np
def place(a,b,c,r,th,ph): # 已知前三个原子，按键长、键角、二面角放第四个
    th,ph=np.radians(th),np.radians(ph); bc=c-b; bc/=np.linalg.norm(bc); n=np.cross(b-a,bc); n/=np.linalg.norm(n)+1e-12; m=np.cross(n,bc); return c+r*(-np.cos(th)*bc+np.sin(th)*np.cos(ph)*m+np.sin(th)*np.sin(ph)*n)
def build(tw): # tw: C11=C12 的扭角，0 为顺式，180 为反式
    P={}; ring=[('C1',0.,1.45,.25),('C6',60.,1.42,0.),('C5',120.,1.42,0.),('C4',180.,1.47,-.05),('C3',240.,1.47,-.35),('C2',300.,1.47,.35)]   # β-紫罗兰酮环，半椅式
    for n,a,r,z in ring: a=np.radians(a); P[n]=np.array([r*np.cos(a),r*np.sin(a),z])
    c=lambda n:P[n]; P['C7']=c('C6')+1.47*(c('C6')-.5*(c('C1')+c('C5')))/np.linalg.norm(c('C6')-.5*(c('C1')+c('C5'))); chain=[('C8',('C5','C6','C7'),1.34,125,-55),('C9',('C6','C7','C8'),1.46,127,180),('C10',('C7','C8','C9'),1.36,119,180),('C11',('C8','C9','C10'),1.44,127,180),('C12',('C9','C10','C11'),1.36,125,172),('C13',('C10','C11','C12'),1.45,129,tw),('C14',('C11','C12','C13'),1.36,119,176),('C15',('C12','C13','C14'),1.45,125,180),('N',('C13','C14','C15'),1.30,123,180),('CE',('C14','C15','N'),1.47,122,180),('CD',('C15','N','CE'),1.53,111,-110),('CG',('N','CE','CD'),1.53,112,175)]
    for n,(a,b,d),r,th,ph in chain: P[n]=place(c(a),c(b),c(d),r,th,ph)
    for n,(a,b,d),r,th,ph in [('C19',('C6','C8','C9'),0,0,0),('C20',('C11','C12','C13'),0,0,0)]: # 甲基：在分支碳上与主链反向
        k={'C19':('C8','C9','C10'),'C20':('C12','C13','C14')}[n]; u=-(c(k[0])-c(k[1]))/np.linalg.norm(c(k[0])-c(k[1]))-(c(k[2])-c(k[1]))/np.linalg.norm(c(k[2])-c(k[1])); P[n]=c(k[1])+1.50*u/np.linalg.norm(u)
    o=c('C1')/np.linalg.norm(c('C1')*[1,1,0]); up=np.array([0,0,1.]); P['C16']=c('C1')+1.54*(.55*o+.83*up); P['C17']=c('C1')+1.54*(.55*o-.83*up); P['C18']=c('C5')+1.50*c('C5')/np.linalg.norm(c('C5')); return P
BONDS=[('C1','C2'),('C2','C3'),('C3','C4'),('C4','C5'),('C5','C6'),('C6','C1'),('C6','C7'),('C7','C8'),('C8','C9'),('C9','C10'),('C10','C11'),('C11','C12'),('C12','C13'),('C13','C14'),('C14','C15'),('C15','N'),('N','CE'),('CE','CD'),('CD','CG'),('C9','C19'),('C13','C20'),('C1','C16'),('C1','C17'),('C5','C18')]
PI=['C5','C6','C7','C8','C9','C10','C11','C12','C13','C14','C15','N']
NAMES=['C1','C2','C3','C4','C5','C6','C7','C8','C9','C10','C11','C12','C13','C14','C15','N','CE','CD','CG','C16','C17','C18','C19','C20']
def norm(v): return v/(np.linalg.norm(v)+1e-12)
def coords(iso): # iso: 0 顺式 → 1 反式；环一侧固定不动，扭动的是连着蛋白的那一侧
    P=build(180.*iso); return np.array([P[n] for n in NAMES])
def frame_(X): # 以共轭链为基准的摆放：链沿画面斜向，分子平面朝镜头倾斜约 62 度，能同时看见 π 云的上下两层
    i={n:k for k,n in enumerate(NAMES)}; o=X[i['C11']]; a=norm(X[i['C11']]-X[i['C7']]); n=norm(np.cross(X[i['C9']]-X[i['C8']],X[i['C10']]-X[i['C9']])); b=np.cross(n,a); A=np.stack([a,b,n]); th=np.radians(62); ph=np.radians(24); R=np.array([[1,0,0],[0,np.cos(th),-np.sin(th)],[0,np.sin(th),np.cos(th)]]); Q=np.array([[np.cos(ph),-np.sin(ph),0],[np.sin(ph),np.cos(ph),0],[0,0,1]]); return Q@R@A,o
_M,_O=frame_(coords(0.))
def scene(iso):
    """返回 原子位置(n,3)、原子序、键、π 系数、每个原子的 π 轴。原点固定在顺式构象的第 11 号碳"""
    X=(coords(iso)-_O)@_M.T; i={n:k for k,n in enumerate(NAMES)}; B=[(i[a],i[b]) for a,b in BONDS]; Z=np.array([7 if n=='N' else 6 for n in NAMES]); ph=np.array([1. if n in PI else 0. for n in NAMES]); nn=np.zeros_like(X); last=None
    for n in PI:
        k=i[n]; nb=[X[b if a==k else a]-X[k] for a,b in B if k in (a,b)]; v=norm(np.cross(nb[0],nb[1])) if len(nb)>1 else last
        if last is not None and v@last<0: v=-v
        nn[k]=v; last=v
    nn[ph==0]=_M@np.array([0,0,1.]); return X,Z,B,ph,nn
HP,RP=.70,.39   # π 云上下两层离分子平面的距离，和每一层的半径
def wobble(tau,n,a=.022): # 热振动：各原子慢慢晃，正中的第 11 号碳不动（镜头跟着它）
    k=np.arange(n)[:,None]; q=np.array([[0.,2.1,4.2]]); f=np.sin(tau*2.1+k*1.7+q)+.7*np.sin(tau*3.4*(1+.05*(k%5))+k*2.9+2*q); return a*(f-f[NAMES.index('C11')])
def shape(X,nn):
    """分子的外形，一组圆头圆柱 (ax,ay,az,ra,bx,by,bz,rb) 和类别。电子云、视黄醛、级联三段都用它，所以形状从头到尾只有一个。
    0：π 云，在共轭链的上下各连成一条，双键扭到一半时断开、转过去再接上；1：饱和的部分，环和甲基，是一团团的 σ 云"""
    i={n:k for k,n in enumerate(NAMES)}; P=[i[n] for n in PI]; C=[]; K=[]; add=lambda a,ra,b,rb,k:(C.append((*a,ra,*b,rb)),K.append(k))
    for a,b in zip(P[:-1],P[1:]):
        c=float(np.clip(nn[a]@nn[b],0,1)); r=RP*c**.45
        for q in (1,-1):
            add(X[a]+q*HP*nn[a],r,X[b]+q*HP*nn[b],r,0)
    for a in P:
        for q in (1,-1): p=X[a]+q*HP*nn[a]; add(p,RP*1.17,p,RP*1.17,0)
    for a,b in [(i[a],i[b]) for a,b in BONDS]:
        if a in P and b in P: continue
        d=(X[b]-X[a])/np.linalg.norm(X[b]-X[a]); u,v=a in P,b in P; add(X[a]+.38*d*u,.22 if u else .44,X[b]-.38*d*v,.22 if v else .44,1)      # 连到共轭链上的一端收细，不盖住原子核
    for n in NAMES:
        if n not in PI: r=.72 if n in ('C16','C17','C18','C19','C20') else .63; add(X[i[n]],r,X[i[n]],r,1)
    return np.array(C),np.array(K)
if __name__=='__main__':
    for iso in (0.,1.):
        X,Z,B,ph,nn=scene(iso); print('最短非键距离 %.2f'%min(np.linalg.norm(X[a]-X[b]) for a in range(len(X)) for b in range(a) if (a,b) not in B and (b,a) not in B),'环到氮 %.1f 埃'%np.linalg.norm(X[4]-X[15]),'键长',np.round([np.linalg.norm(X[a]-X[b]) for a,b in B][:12],2))
