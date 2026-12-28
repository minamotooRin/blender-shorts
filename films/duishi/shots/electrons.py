"""电子云。镜头从碳原子核退出来，先是一片漆黑，再依次是 1s 的壳、暗隙、2s2p 的几瓣，瓣与相邻的碳连成共轭链，这就是能吸收光的那条链。
体积在 orbitals.py 里：真实的碳原子波函数，只由一盏硬侧光照亮。末尾交给凝胶（cascade.py 的那个场景，下一段也由它成像）：不是叠化，是同一条 π 云由疏到密——
雾状的瓣往密度最高的脊线上收紧、变稀，凝胶的外形同时从那条脊线上长粗，两边互相遮挡；与下一段交接之前已经完全是凝胶，所以交接处是同一张画面。"""
import numpy as np
from shortkit import lumen; from shortkit.stage import Shot; from shortkit.silver import silver
import orbitals
LOOK={'electrons':[[0,{'ev':.1,'contrast':1.18}],[4.2,{'ev':-.10,'contrast':1.2}],[9.,{'ev':-.10,'contrast':1.2}]]}
GEL=2.65e-10,4.28e-10      # 画面宽（米）：从第一个宽度起开始收成凝胶，到第二个宽度只剩凝胶，比与下一段的套合早一点
class Electrons(Shot):
    def setup(s): lumen.init(); s.next=None; s.a=1.
    def frame(s,t,w):
        T=s.ctx.film.real(s.shot['t0']+t); f=w/1e-10; x=float(np.clip(np.log(w/GEL[0])/np.log(GEL[1]/GEL[0]),0,1)); a=x*x*(3-2*x)
        if a>=1: return s.gel(t,w,1.)[0]
        c,tr,X,g=orbitals.cloud(s.W,s.H,T,f,1-a,a); c=c+orbitals.speck(s.W,s.H,s.K,f,X,g)*(.5+.5*tr)*(1-a)
        if a<=0: return silver(c)
        G,tg=s.gel(t,w,a); return (silver(c)*(.5+.5*tg)[...,None]+G*(.5+.5*tr)[...,None]).astype(np.float32)      # 两团介质混在同一处，各挡住对方一半
    def gel(s,t,w,a): # 下一段的那个场景：分子、口袋、水都在原处，只是画面还窄。a：长成了多少，1 就是下一段的画面，一点不差
        import cascade
        if s.next is None: # 只在外面包一层：外形的权重小于一时，柔和相融的边界均匀地往骨架上缩
            s.next=cascade.Cascade(s.ctx,s.shot); act=s.next.actors
            def grown(t,nm):
                P,Q=act(t,nm)
                if s.a<1: Q=Q.copy(); Q[:,3]*=np.exp(-4.4*(1-s.a))
                return P,Q
            s.next.actors=grown
        s.a=a; im=s.next.frame(t,w); return (im,None) if a>=1 else (im*a,1-a*(1-s.next.R.Nn.to_numpy()[...,2]))
make=Electrons
