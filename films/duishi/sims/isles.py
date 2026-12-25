"""由真实地形预先算出父岛一带的海岸线、到岸距离、月光下的明暗和涌浪暴露程度。用法 python sims/isles.py 地形.npz 输出.npz"""
import sys, numpy as np, cv2, scipy.ndimage as nd
z=np.load(sys.argv[1]); o={}; mv=np.array([np.sin(np.radians(280)),np.cos(np.radians(280))]); te=np.tan(np.radians(27)); sw=np.array([np.sin(np.radians(305)),np.cos(np.radians(305))])   # 月光来向；涌浪去向（从东南来）
for nm,k,th,mn in (('near',1,3.,60),('far',1,2.,3)):
    a=z[nm].astype(np.float32); x0,y0,p=z[nm+'_g']
    if nm=='near': a=cv2.GaussianBlur(a,(0,0),1.0)
    m=(a>th).astype(np.uint8); lb,n=nd.label(m); sz=np.bincount(lb.ravel()); keep=np.isin(lb,np.nonzero(sz>=mn)[0])&(lb>0); m=keep.astype(np.uint8); D=cv2.distanceTransform(1-m,cv2.DIST_L2,5)-cv2.distanceTransform(m,cv2.DIST_L2,5); D=(cv2.GaussianBlur(D.astype(np.float32),(0,0),1.6)*p).astype(np.float32); h=np.where(D<0,np.maximum(a,1.)*np.clip(-D/(2.5*p),.2,1),0).astype(np.float32); h=cv2.GaussianBlur(h,(0,0),.6)
    gy,gx=np.gradient(h,-p,p); s=(h[...]*0).astype(np.float32); H,W=h.shape
    for i in range(1,41): # 沿月光方向逐步抬高，被更高处挡住就在影子里
        d=i*p*(1+.03*i); q=cv2.warpAffine(h,np.float32([[1,0,-mv[0]*d/p],[0,1,mv[1]*d/p]]),(W,H),flags=cv2.INTER_LINEAR); s=np.maximum(s,np.clip((q-h-d*te)/6.,0,1))
        if d*te>420: break
    n=np.sqrt(1+gx*gx+gy*gy); lam=np.clip((-(gx*mv[0]+gy*mv[1])*np.cos(np.radians(27))+np.sin(np.radians(27)))/n,0,1)*(1-s); ao=np.clip(1-(cv2.GaussianBlur(h,(0,0),9)-h)/90,.45,1.25)
    dy,dx=np.gradient(cv2.GaussianBlur(D,(0,0),4*(1 if nm=='near' else .5)),-p,p); g=np.hypot(dx,dy)+1e-3; ex=np.clip(-(dx*sw[0]+dy*sw[1])/g*.75+.45,0,1)     # 迎着涌浪的海岸浪大
    lee=(D<0).astype(np.float32); sh=lee.copy()
    for i in range(1,60): sh=np.maximum(sh,cv2.warpAffine(lee,np.float32([[1,0,sw[0]*i*70/p],[0,1,-sw[1]*i*70/p]]),(W,H))*np.exp(-i*70/2600.)) if nm=='near' else sh
    sh=cv2.GaussianBlur(sh,(0,0),170/p); dp=cv2.GaussianBlur(np.maximum(-z[nm],0),(0,0),2.)
    o[nm]=np.stack([D,h,lam,ao],-1).astype(np.float32); o[nm+'2']=np.stack([ex,sh,np.hypot(gx,gy),np.minimum(dp,6000)],-1).astype(np.float32); o[nm+'_g']=z[nm+'_g']; print(nm,a.shape,'陆地面积 平方公里 %.1f'%((D<0).sum()*p*p/1e6),'最高',h.max())
np.savez(sys.argv[2],**o)
