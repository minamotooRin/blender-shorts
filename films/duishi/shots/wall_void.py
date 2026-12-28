"""长城与牧夫座空洞：后发座星系团缩成长城上最亮的一个节点，长城横贯画面，由一个个星系织成；它下方的牧夫座空洞里几乎什么都没有。
画法在 cosmos.py：引力模拟的粒子（sims/nbody.py 的约束初值 + sims/cosmos_points.py）摆成真正的立体，画面只由宽度决定。"""
from localgroup import make
LOOK={'wall_void':{'ev':.35,'contrast':1.15,'sat':1.1}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'near500':{'script':'sims/nbody.py','args':['320','480','500','30','23','{cache}/near500.npz','near'],'deps':['sims/nearby.py','sims/nearby_start.json'],'makes':'near500.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'cosmos_points':{'script':'sims/cosmos_points.py','args':['{cache}/near500.npz','{cache}/web500.npz','{cache}/cosmos_points.npz'],'makes':'cosmos_points.npz','deps':['sims/nearby.py','sims/nearby_start.json'],'needs':['near500','web500']}}
