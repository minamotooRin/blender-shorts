"""小笠原周围 460 公里海面的中尺度涡旋：二维湍流自由演化，再把每一点倒着追回它原来的位置。渲染时在原来的位置上取浮游植物的浓淡，
涡旋就把它们自然地拉成细丝和螺线，而且可以无限放大。用法 python sims/ocean_flow.py 输出.npz"""
import sys, numpy as np, scipy.fft as sf, cv2, os
N=640; L=460.; th=min(os.cpu_count() or 4,8); r=np.random.default_rng(14); kx,ky=np.meshgrid(np.fft.rfftfreq(N,L/N)*2*np.pi,np.fft.fftfreq(N,L/N)*2*np.pi); k2=kx**2+ky**2; k2[0,0]=1; k=np.sqrt(k2)
w=sf.rfft2(r.standard_normal((N,N)),workers=th)*np.exp(-((np.log(2*np.pi/k)-np.log(105.))/.42)**2); w[0,0]=0; v=sf.irfft2(w,s=(N,N)); w*=1/v.std(); J,I=np.meshgrid(np.arange(N,dtype=np.float32),np.arange(N,dtype=np.float32)); dx=L/N; hv=np.exp(-(k/(.70*k.max()))**8*.35); DT=(.30,.12); D=np.zeros((2,N,N),np.float32); n1,n2=160,78
def vel(w): p=-w/k2; f=lambda F:sf.irfft2(F,s=(N,N),workers=th).astype(np.float32); return -f(1j*ky*p),f(1j*kx*p)     # 行向下为 +y
rm=lambda a,mx,my:cv2.remap(cv2.copyMakeBorder(a,8,8,8,8,cv2.BORDER_WRAP),mx+8,my+8,cv2.INTER_CUBIC)
for q in range(n1+n2):
    u,v=vel(w); s=DT[q>=n1]; mx=((J-u*s/dx)%N).astype(np.float32); my=((I-v*s/dx)%N).astype(np.float32); o=rm(sf.irfft2(w,s=(N,N),workers=th).astype(np.float32),mx,my); w=sf.rfft2(o,workers=th)*hv
    if q>=n1: D=np.stack([rm(D[0],mx,my)-u*s,rm(D[1],mx,my)-v*s])
o=sf.irfft2(w,s=(N,N)); o/=o.std(); D[1]*=-1; print('最大位移 公里',np.abs(D).max(),'涡度',np.percentile(o,[1,50,99])); np.savez_compressed(sys.argv[1],d=D.astype(np.float32),w=o.astype(np.float16),L=L)
