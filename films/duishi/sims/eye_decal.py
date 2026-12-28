"""鲸眼四周的皮肤，供“鲸皮”“母与子”两段使用，与鲸眼一段是同一套几何、同一套肤色（shots/2_whale/eyeskin.py）：
wide  眼睛居中、40 厘米见方的线性渲染（海水已经退下去）；core  中间 14 厘米的高分辨率版本；
a1    54×44 厘米、a2  300×300 厘米的皮肤贴图，四个分量依次是起伏（厘米）、明暗、水膜粗糙度、浅色疤痕，母子一段的着色从这里取细节。
用法 python sims/eye_decal.py 输出.npz [宽]"""
import sys, os, subprocess, numpy as np; from pathlib import Path; D=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(D.parents[1])); from shortkit.paths import shots; sys.path[1:1]=shots(D)
from shortkit import grade; import eyeskin as es
o=Path(sys.argv[1]); w=int(sys.argv[2]) if len(sys.argv)>2 else 2048; out={}
def shot(name,fw,W,H,spp,q): x=o.with_name(o.stem+'_'+name+'.exr'); subprocess.run([sys.executable,str(D/'shots/stills/s14_eye.py'),str(x),str(W),str(H),str(spp)],check=True,env={**os.environ,'FW':str(fw),'WL':'-40','Q':f'{q:.2f}','SKIRT':'1','PYTHONPATH':str(D.parents[1])}); a=grade.load(str(x)); x.unlink(); return a.astype(np.float16)
out['wide']=shot('wide',40,w,w,32,max(w/2048*.7,.35)); c=int(w*.8)//2*2; out['core']=shot('core',14,c,c*9//16,40,max(w/2048*1.,.4))
def maps(p): m=lambda c:c@np.float32([.25,.5,.25]); l=m(p.col); pale=np.clip(p.mark*.5+p.spot*.62+np.clip(p.ring,0,1)*.55,0,1); return np.stack([p.det,l/.0475,p.cr,pale],-1)[::-1].astype(np.float16)   # 第一行是画面上方
out['a1']=maps(es.patch(54.,44.,1700)); out['a2']=maps(es.patch(300.,300.,2048,eye=False)); np.savez(o,**out)
