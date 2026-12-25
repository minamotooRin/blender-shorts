"""宇宙全貌的圆盘底图：直接执行定稿样张 s34_universe.py 里合成天球的那一段（缩放和辉光留给镜头），存成 2160 见方的浮点图。
用法 python web_disc.py 天球.npz 输出.npz（参数走环境变量，和样张相同）"""
import sys, os, numpy as np
p=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','shots','s34_universe.py'); src=open(p).read().split('S=int(round(H*D))')[0]
a,out=sys.argv[1:3]; sys.argv=[p,a,'-','1920','1080','.96']; g={'__file__':p,'__name__':'disc'}; exec(compile(src,p,'exec'),g); np.savez(out,I=g['I'].astype(np.float16)); print(out,np.percentile(g['I'],[50,90,99,99.9]))
