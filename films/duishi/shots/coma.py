"""后发座星系团：一千个成员星系从右上方涌进画面，中间是两颗巨椭圆星系和被扯出来的星系团内弥散光；随着变焦继续，它缩成宇宙网里最亮的一个节点。
没有移焦，没有第二次曝光。天空与“本星系群”共用（localgroup.Sky），后半段与“长城”共用同一张宇宙网（web_core.Web）。"""
import numpy as np
from shortkit.stage import Shot
from localgroup import Sky
LOOK={'coma':[[0.,{'ev':.35,'contrast':1.12,'sat':1.15}],[6.,{'ev':.35,'contrast':1.12,'sat':1.15}],[11.,{'ev':.5,'contrast':1.18,'sat':1.}]]}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
class ComaShot(Shot):
    def setup(s): s.s=Sky(s.ctx)
    def frame(s,t,w): return s.s.draw(6.+t*9/11,w)
make=ComaShot
