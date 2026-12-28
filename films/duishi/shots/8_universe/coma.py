"""后发座星系团：一千个成员星系从右上方涌进画面，中间是两颗巨椭圆星系和被扯出来的星系团内弥散光，背后的星系被它的引力弯成一道道光弧；随着变焦继续，它缩成宇宙网里最亮的一个节点。
没有移焦，没有第二次曝光。画法在 localgroup.Sky 与 gal_coma.py。"""
from localgroup import make
LOOK={'coma':{'ev':.35,'contrast':1.15,'sat':1.1}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'near500':{'script':'sims/nbody.py','args':['320','480','500','30','23','{cache}/near500.npz','near'],'deps':['sims/nearby.py','sims/nearby_start.json'],'makes':'near500.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'cosmos_points':{'script':'sims/cosmos_points.py','args':['{cache}/near500.npz','{cache}/web500.npz','{cache}/cosmos_points.npz'],'makes':'cosmos_points.npz','deps':['sims/nearby.py','sims/nearby_start.json'],'needs':['near500','web500']}}
