"""统一成像：所有工具输出线性 EXR，经同一套曝光、光晕、颗粒和胶片曲线，看起来才出自同一台镜头。
用法 python grade.py in.exr out.png [曝光档] [种子]"""
import os,sys; os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
import numpy as np, cv2
def load(p):
    import OpenEXR; c=OpenEXR.File(p).channels(); a=c['RGB'].pixels if 'RGB' in c else c['RGBA'].pixels[...,:3] if 'RGBA' in c else np.stack([c[k].pixels for k in 'RGB'],-1)
    return np.nan_to_num(a.astype(np.float32))
def grade(a,ev=0.,seed=0,halo=.045,grain=.018,contrast=1.12,vig=.16,sat=1.):
    a=np.maximum(a,0)*2**ev; h,w=a.shape[:2]; b=np.minimum(a,12.)
    hl=sum(cv2.GaussianBlur(b,(0,0),w*s)*k for s,k in ((.0025,.5),(.009,.3),(.03,.2))); a=a*(1-halo)+hl*halo
    y,x=np.mgrid[0:h,0:w]; r=np.hypot((x-w/2)/w,(y-h/2)/w)*2; a*=(1-vig*np.clip(r-.35,0,1)**1.6)[...,None]
    l=a@np.array([.2126,.7152,.0722],np.float32); a=l[...,None]+(a-l[...,None])*sat
    a=.18*(np.maximum(a,1e-6)/.18)**contrast
    v=np.clip(a*(2.51*a*.62+.03)*.62/(a*.62*(2.43*a*.62+.59)+.14),0,1) # 胶片肩部
    v=v**(1/2.2); g=np.random.default_rng(seed).standard_normal((h,w)).astype(np.float32); g=cv2.GaussianBlur(g,(0,0),.55*w/1920+.2); g/=g.std(); m=v.mean(-1); return np.clip(v+(g*grain*(.35+.9*np.sqrt(np.clip(m*(1-m),0,1))))[...,None],0,1)
if __name__=='__main__':
    a=load(sys.argv[1]); v=grade(a,float(sys.argv[3]) if len(sys.argv)>3 else 0.,int(sys.argv[4]) if len(sys.argv)>4 else 0,contrast=float(os.environ.get('CON','1.12')),sat=float(os.environ.get('SAT','1'))); cv2.imwrite(sys.argv[2],(v[...,::-1]*255+.5).astype(np.uint8))
