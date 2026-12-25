"""把已定稿的地球（shots/s22_earth.py）渲染成一张带透明边的小图，供月球段和内太阳系使用。用法 python earth_sprite.py 输出.npz"""
import os,sys,subprocess,numpy as np,cv2; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(H,'..','..','..'))
from shortkit import grade
o=sys.argv[1]; x=o+'.exr'; e=dict(os.environ,SS='2',STAR='0'); subprocess.run([sys.executable,os.path.join(H,'..','shots','s22_earth.py'),x,'1600','900','2.0'],check=True,env=e); a=grade.load(x); os.remove(x)
h,w=a.shape[:2]; R=w/2.0/2; a=a[:,w//2-h//2:w//2+h//2]   # 地球直径 = 宽/2
n=a.shape[0]; y,z=np.mgrid[:n,:n]; r=np.hypot(z+.5-n/2,y+.5-n/2)/R; k=np.clip((1.055-r)/.03,0,1); cov=np.clip((1.0-r)*R*.7+.5,0,1); np.savez(o,rgb=(a*k[...,None]).astype(np.float16),cov=cov.astype(np.float16),R=R)
