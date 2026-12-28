"""宇宙全貌：碗壁从四面收拢，可观测宇宙合成一个完整的圆，周围只剩黑暗。与“宇宙网”是同一台往后退的镜头，画法在 cosmos.py；终点的画面宽就是 cosmos.FULL。"""
from localgroup import make
LOOK={'universe':{'ev':.35,'contrast':1.15,'sat':1.1}}
SIMS={'near500':{'script':'sims/nbody.py','args':['320','480','500','30','23','{cache}/near500.npz','near'],'deps':['sims/nearby.py','sims/nearby_start.json'],'makes':'near500.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'cosmos_points':{'script':'sims/cosmos_points.py','args':['{cache}/near500.npz','{cache}/web500.npz','{cache}/cosmos_points.npz'],'makes':'cosmos_points.npz','deps':['sims/nearby.py','sims/nearby_start.json'],'needs':['near500','web500']}}
