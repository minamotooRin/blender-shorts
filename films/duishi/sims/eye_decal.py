"""把定稿的鲸眼渲染成一张线性小图，供“母与子”一段在画面还很近时贴回鲸的身上。用法 python sims/eye_decal.py 输出.npz [宽]"""
import sys, os, subprocess, numpy as np; from pathlib import Path; D=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(D.parents[1]))
from shortkit import grade
o=Path(sys.argv[1]); w=int(sys.argv[2]) if len(sys.argv)>2 else 960; x=o.with_suffix('.exr'); subprocess.run([sys.executable,str(D/'shots/s14_eye.py'),str(x),str(w),str(w*9//16),'32'],check=True,env={**os.environ,'Q':'.6','PYTHONPATH':str(D.parents[1])})
a=grade.load(str(x)); h,w=a.shape[:2]; X,Y=np.meshgrid((np.arange(w)+.5)/w*15.5-7.75,(h/2-np.arange(h)-.5)/w*15.5); r=np.hypot((X-.1)/5.4,(Y-.25)/3.15); t=np.clip((1.0-r)/.34,0,1); np.savez_compressed(o,rgb=a.astype(np.float16),a=(t*t*(3-2*t)).astype(np.float16),fw=.155); x.unlink()
