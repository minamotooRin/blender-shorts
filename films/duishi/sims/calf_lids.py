"""幼鲸第一次睁眼：眼睑从闭到睁的一串姿势。同一块软组织（lidsim.py）从闭着慢慢拉开，每到一个姿势停一下，渲一层皮肤，睑裂里透明；
再记下每个姿势到下一个姿势皮肤怎样移动，逐帧时顺着它推着走（shots/calf.py），眼睑就是连续地滑开，没有叠影。眼球那两层与母鲸共用。
新生的皮肤：照片里的斑驳与皮纹都淡一些。用法 python sims/calf_lids.py 输出.npz [宽] [采样倍率]"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np, cv2, eye_layers as E, lidsim as ls; from shortkit.raster import Raster
sm=E.sm; OPEN=(0.,.06,.13,.21,.30,.40,.50,.60,.70,.80,.90,1.); CM=16.; ASP=.5625; FW,FH=480,270
def poses():
    s=ls.setup(.05); k=2; s.run(0.,60*k,ls.drive); at=0.
    for o in OPEN:
        while at<o-1e-6: at=min(at+.05,o); s.run(at,40*k,ls.drive)
        s.run(o,(200 if o in (0.,1.) else 60)*k,ls.drive); P=E.canthus(ls.finish(s),s); yield o,s,E.soften(P,s)
def corners(im,o):
    """眼角的窝里太黑，像两块淤青：把那里的暗部提起来，只留一点软软的阴影。睁开时提得少些，和眼角的暗处接得上"""
    c=CM/im.shape[1]; H,W=im.shape[:2]; x=(np.arange(W)+.5-W/2)*c; y=(H/2-np.arange(H)-.5)*c; w=sum(np.exp(-(((x[None]-u)/.95)**2+((y[:,None]-.055*u)/.85)**2)**1.5) for u in (-2.75,2.75))*(1-.55*sm(o/.8)); B=lambda a:cv2.GaussianBlur(a.astype(np.float32),(0,0),.75/c)
    al=im[...,3:4].astype(np.float32); rgb=im[...,:3].astype(np.float32); L=B(rgb)/np.maximum(B(al[...,0]),.05)[...,None]; q=(rgb.sum(-1)/np.maximum(L.sum(-1)*al[...,0],1e-4)); n=np.where(q<.85,.85-(.85-q)*.30,q); k=(1+(n/np.maximum(q,.02)-1)*np.clip(w,0,1))[...,None]; k=np.where(al>.02,np.minimum(k,30.),1.)
    o=rgb*k; t=np.clip(w,0,1)[...,None]*np.clip((k-1)/2,0,.6); o=o*(1-t)+L*al*(o.sum(-1,keepdims=True)/np.maximum((L*al).sum(-1,keepdims=True),1e-5))*t; return np.concatenate([o,al],-1).astype(np.float16)      # 提亮的地方颜色也向周围靠
def flow(P,Q,s):
    """皮肤从 P 到 Q 在画面上移动多少（厘米），记在 P 的位置上；睑裂里的空处沿竖直方向接着最近的睑缘"""
    H,M,_=P.shape; m=s.m0; f=[]
    for a,b in ((0,m+1),(m+1,H)):
        n=b-a; i=np.arange((n-1)*(M-1)).reshape(n-1,M-1); j=i//(M-1)*M+i%(M-1); j=j.ravel(); tri=np.concatenate([np.stack([j,j+1,j+M],-1),np.stack([j+1,j+M+1,j+M],-1)]); R=Raster(FW,FH,CM,2); R.draw(P[a:b].reshape(-1,3).astype(np.float32),tri.astype(np.int32),(Q-P)[a:b,:,:2].reshape(-1,2).astype(np.float32)); f.append((R.A[...,:2].copy(),R.Z>-1e8))
    (lo,ml),(up,mu)=f; r=np.arange(FH)[:,None]*np.ones((1,FW),int); c=np.arange(FW)[None]*np.ones((FH,1),int)
    iu=np.maximum.accumulate(np.where(mu,r,-1),0); il=np.minimum.accumulate(np.where(ml,r,FH)[::-1],0)[::-1]; U=np.where((iu>=0)[...,None],up[np.maximum(iu,0),c],0.); L=np.where((il<FH)[...,None],lo[np.minimum(il,FH-1),c],0.)      # 第 0 行是画面上方
    eu=np.where(mu.any(0),FH-1-np.argmax(mu[::-1],0),FH/2); el=np.where(ml.any(0),np.argmax(ml,0),FH/2); mid=(eu+el)/2; w=np.clip((r-mid[None])/1.5+.5,0,1)[...,None]; return (U*(1-w)+L*w).astype(np.float32)
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve(); W=int(sys.argv[2]) if len(sys.argv)>2 else 2160; q=float(sys.argv[3]) if len(sys.argv)>3 else 1.; H=int(round(W*ASP/2))*2
    for n,k in (('mott',.40),('ridge',.55),('rs',.55),('rh',.55)): E.PM[n]=E.PM[n]*k
    ls.far(); S=[]; G=[]; fw=[]; bk=[]
    for o,s,P in poses():
        S.append(corners(E.layer('skin',CM,W,H,max(int(28*q),4),P,s,str(out.with_suffix('.tmp.exr'))),o)); G.append(P)
        if len(G)>1: fw.append(flow(G[-2],P,s)); bk.append(flow(P,G[-2],s))
        print('眼睑',o,S[-1].shape,flush=True)
    np.savez(out,skin=np.stack(S),open=np.array(OPEN,np.float32),fw=np.stack(fw),bk=np.stack(bk),cm=CM)
