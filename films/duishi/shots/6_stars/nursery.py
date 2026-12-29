"""星云尘埃：从一百光年拉远到两千五百光年。上一段的邻近恒星和气体留在画面中央继续缩小，金牛、英仙、蛇夫的暗云从四周收进来，猎户座星云在段尾从左侧入画，每一处都在它的真实方向和距离上。
没有特写，没有第二次曝光：画面里的一切只随变焦缩小。主曝光与后面的“银河旋臂”“银河”共用 neb_disc.py，所以三段之间没有接缝。"""
from shortkit import lumen; from shortkit.stage import Shot
from neb_disc import Disc
LOOK={'nursery':{'ev':.35,'contrast':1.18,'sat':1.10}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'star_frame':{'script':'sims/star_frame.py','args':['{cache}/star_frame.npz'],'makes':'star_frame.npz'}}
class Nursery(Shot):
    def setup(s): lumen.init(); s.d=Disc(s.ctx)
    def shoot(s,t): # 快门开得比别处短：满画面的星要是一粒粒尖锐的光，不是一道道短划
        s.rate,q=.6*getattr(s,'rate',1.),getattr(s,'rate',1.); o=Shot.shoot(s,t); s.rate=q; return o
    def frame(s,t,w): T=s.shot['t0']+t; return s.d.main(w,s.ctx.film.real(T),T)
make=Nursery
