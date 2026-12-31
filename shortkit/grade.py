"""统一成像：所有工具输出线性 EXR，经同一套曝光、光晕、颗粒和胶片曲线，看起来才出自同一台镜头。
用法 python grade.py in.exr out.png [曝光档] [种子]"""
import os,sys; os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
import numpy as np, cv2
from shortkit import fast
def load(p):
    import OpenEXR; c=OpenEXR.File(p).channels(); a=c['RGB'].pixels if 'RGB' in c else c['RGBA'].pixels[...,:3] if 'RGBA' in c else np.stack([c[k].pixels for k in 'RGB'],-1)
    a=a.astype(np.float32); return a if np.isfinite(a).all() else np.nan_to_num(a)
GRAIN=.007      # 颗粒的轻重：中间调标准差约 1.4/255，近黑处约 .6。从前是 3.6 和 2，满屏都看得出噪点；再轻，暗部的渐变会出色带
def grade(a,ev=0.,seed=0,halo=.045,grain=GRAIN,contrast=1.12,vig=.16,sat=1.):
    """曝光、镜头光晕、暗角、饱和、反差与胶片肩部、颗粒。算法在 fast.py，逐像素只走一遍"""
    v=fast.develop(a,ev,halo,contrast,vig,sat); fast._grain(v,fast.film_grain(*v.shape[:2],seed),grain); return v
if __name__=='__main__':
    a=load(sys.argv[1]); v=grade(a,float(sys.argv[3]) if len(sys.argv)>3 else 0.,int(sys.argv[4]) if len(sys.argv)>4 else 0,contrast=float(os.environ.get('CON','1.12')),sat=float(os.environ.get('SAT','1'))); cv2.imwrite(sys.argv[2],(v[...,::-1]*255+.5).astype(np.uint8))
