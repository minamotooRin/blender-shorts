"""宇宙网：从长城拉远到上百亿光年。纤维从四面八方收进画面，一层压着一层；正中那条最长的金色弧线始终是长城。
与前后各段是同一批点、同一台往后退的镜头，画法在 cosmos.py。"""
from localgroup import make
LOOK={'web':{'ev':.35,'contrast':1.15,'sat':1.1}}
SIMS={'near500':{'script':'sims/nbody.py','args':['320','480','500','30','23','{cache}/near500.npz','near'],'deps':['sims/nearby.py','sims/nearby_start.json'],'makes':'near500.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'cosmos_points':{'script':'sims/cosmos_points.py','args':['{cache}/near500.npz','{cache}/web500.npz','{cache}/cosmos_points.npz'],'makes':'cosmos_points.npz','deps':['sims/nearby.py','sims/nearby_start.json'],'needs':['near500','web500']}}
