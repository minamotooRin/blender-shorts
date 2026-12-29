"""银河旋臂：从太阳周围两千五百光年拉远到整个银盘，十秒，一次曝光。
先是本地旋臂里的星云、暗云与星团，它们缩成旋臂上的光斑，尘埃带从四周铺开，最后整个盘面收进画面。它一直在极慢地转。
尺度、位置与亮度都由 neb_disc.py 决定；与前后两段是同一片天空。"""
from shortkit import lumen; from shortkit.stage import Shot
from neb_disc import Disc
LOOK={'arms':[[0.,{'ev':.35,'contrast':1.18,'sat':1.10}],[13.,{'ev':.3,'contrast':1.13,'sat':1.2}]]}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'}}
class Arms(Shot):
    def setup(s): lumen.init(); s.d=Disc(s.ctx)
    def shoot(s,t): # 快门开得比别处短：满画面的星要是一粒粒尖锐的光，不是一道道短划
        s.rate,q=.6*getattr(s,'rate',1.),getattr(s,'rate',1.); o=Shot.shoot(s,t); s.rate=q; return o
    def frame(s,t,w): return s.d.main(w,s.ctx.film.real(s.shot['t0']+t),189.)
make=Arms
