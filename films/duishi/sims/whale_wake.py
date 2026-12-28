"""母子段的荧光尾迹：两头鲸由静到动，推开并搅动海水（二维不可压缩流），剪切强的地方点亮浮游生物，光点随水流走并熄灭。
在跟着母鲸走的坐标里算，所以她的眼睛始终在原点。存下速度场和每个光点的出生记录，逐帧渲染时再把光点推到当时的位置。
用法 python sims/whale_wake.py 输出.npz"""
import sys, os; from pathlib import Path; D=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=shots(D)
import numpy as np, cv2, scipy.fft as sf; from shortkit.noise import Tex; from shortkit.raster import Raster; from shortkit.stage import Film; import humpback as hb, whale_motion as wm
F=Film(D); tr=wm.tref(F); DX=.0297; GW,GH=1344,800; CX=-2.; dt=.035; T0=-12.5; T1=F.key['whales']['seconds']+F.key['migration']['seconds']+2.; n=int((T1-T0)/dt); th=8
T=Tex(1024,8,8); sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); A,B,_,_=hb.pair(T,900,600); R=Raster(GW,GH,GW*DX,2,CX,0.)
for w_,W in ((0.,A),(1.,B)):
    for P,f,V,N in W: R.draw(P,f,np.stack([V[:,3],np.full(len(V),w_)],-1))
Z=R.Z; an=Z>-1e8; vis=np.exp(np.clip(Z,-9,0)/2.6)*an; who=R.A[...,1]>.5; fl=np.abs(R.A[...,0]-4)<.5; b=lambda a:cv2.GaussianBlur(a.astype(np.float32),(0,0),.6); mm,mc,fm,fc=b(vis*~who),b(vis*who),b(fl&an&~who),b(fl&an&who)
kx,ky=np.meshgrid(np.fft.rfftfreq(GW)*2*np.pi,np.fft.fftfreq(GH)*2*np.pi); k2=kx**2+ky**2; k2[0,0]=1; vs=np.exp(-k2*.026); jx,iy=np.meshgrid(np.arange(GW,dtype=np.float32),np.arange(GH,dtype=np.float32)); wx=(jx+.5)*DX-GW*DX/2+CX; wy=(GH/2-iy-.5)*DX
edge=np.clip(np.minimum(np.minimum(jx,GW-1-jx),np.minimum(iy,GH-1-iy))/60,0,1); u=np.zeros((GH,GW),np.float32); v=u.copy(); r=np.random.default_rng(2); ne=3271; tb=Tex(512,8,4); q3=3; sh_=(GH//q3,GW//q3); vel=[]; born=[]; Vs=[]
h=np.radians(hb.CALF[0]); p=[2.05,3.55]; oc=(p[0]-np.sin(h)*hb.CALF[2],p[1]+np.cos(h)*hb.CALF[2])
for q in range(n):
    t=T0+q*dt; V=wm.speed(t)*wm.HEAD; rho=wm.drift(t,tr); dr=(wm.drift(t+dt,tr)-rho)/dt; cb,sb=np.cos(rho),np.sin(rho); cx,cy=(oc[0]-CX)/DX+GW/2-.5,GH/2-oc[1]/DX-.5; M=np.float32([[cb,sb,cx-cb*cx-sb*cy],[-sb,cb,cy+sb*cx-cb*cy]]); c_=cv2.warpAffine(mc,M,(GW,GH)); fc_=cv2.warpAffine(fc,M,(GW,GH))
    bu=mm*V[0]+c_*(V[0]-dr*(wy-oc[1])); bv=mm*V[1]+c_*(V[1]+dr*(wx-oc[0])); full=np.maximum(mm,c_); am=wm.speed(t)/1.55; src=(fm+fc_)*(.5+.5*np.sin((t-tr)*2*np.pi/3.2)**2)*am; a=np.clip(full,0,1); u=(u*(1-a)+bu)*(.9+.1*edge); v=(v*(1-a)+bv)*(.9+.1*edge)
    s_=np.minimum(src,1)*.55; hh=q*.05; N1=tb(wx+hh,wy,.55,q//40%4); g2,g1=np.gradient(N1,-DX,DX); u+=s_*g2*dt*.42; v-=s_*g1*dt*.42; N2=tb(wx-hh,wy+hh,1.4,1+q//25%3); g2,g1=np.gradient(N2,-DX,DX); u+=.012*dt*g2*(.3+am); v-=.012*dt*g1*(.3+am)
    fu,fv=sf.rfft2(u,workers=th),sf.rfft2(-v,workers=th); d=(kx*fu+ky*fv)/k2; d[0,0]=0; u=sf.irfft2((fu-kx*d)*vs,s=u.shape,workers=th); v=-sf.irfft2((fv-ky*d)*vs,s=u.shape,workers=th); ru,rv=(u-V[0]).astype(np.float32),(v-V[1]).astype(np.float32)
    if q%2==0: vel.append(np.stack([cv2.resize(ru,sh_[::-1],interpolation=cv2.INTER_AREA),cv2.resize(rv,sh_[::-1],interpolation=cv2.INTER_AREA)]).astype(np.float16))
    mx,my=(jx-ru*dt/DX).astype(np.float32),(iy+rv*dt/DX).astype(np.float32); u=cv2.remap(u.astype(np.float32),mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)*.996; v=cv2.remap(v.astype(np.float32),mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)*.996
    uy,ux=np.gradient(u,-DX,DX); vy,vx=np.gradient(v,-DX,DX); s=np.sqrt(2*ux**2+2*vy**2+(uy+vx)**2); fb=cv2.resize(cv2.GaussianBlur(cv2.resize(full,(GW//4,GH//4)),(0,0),1.1/DX/4),(GW,GH)); e=np.clip(s-1.4,0,9)**1.15*(1-.85*a)*sm(fb/.10)*edge; pr=np.cumsum(e.ravel().astype(np.float64))
    if pr[-1]>1e-6:
        ix=np.minimum(np.searchsorted(pr,r.random(ne)*pr[-1]),e.size-1); i_,j_=np.unravel_index(ix,e.shape); born.append(np.stack([wx[0,j_]+r.uniform(-.5,.5,ne)*DX,wy[i_,0]+r.uniform(-.5,.5,ne)*DX,np.full(ne,q),min(pr[-1]/900.,3.)*np.minimum(r.pareto(1.9,ne)+.25,12)],-1).astype(np.float32))
    if q%60==0: print(q,n,f'速度 {np.hypot(*V):.2f} 剪切总量 {pr[-1]:.0f}',flush=True)
np.savez(sys.argv[1],vel=np.stack(vel),born=np.concatenate(born),T0=T0,dt=dt,dx=DX*q3,cx=CX,n=n); print('光点',sum(map(len,born)))
