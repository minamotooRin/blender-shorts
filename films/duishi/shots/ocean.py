"""海的纹理：画面宽 2 万到 30 万米。内波一道道掠过小笠原岛链，涡旋把浮游植物卷成螺线。与雷暴、气辉、地球共用一个渲染器，所以云和海能一直接下去。"""
import numpy as np; from shortkit import lens; from earth import Earth
LOOK={'ocean':[[0,{'ev':.55,'contrast':1.14,'sat':1.}],[2.5,{'ev':.88,'contrast':1.14,'sat':1.}],[6,{'ev':1.05,'contrast':1.13,'sat':1.}]]}
SIMS={'ocean_flow':{'script':'sims/ocean_flow.py','args':['{cache}/ocean_flow.npz'],'makes':'ocean_flow.npz'},'isles':{'script':'sims/isles.py','args':['{cache}/chichijima_dem.npz','{cache}/isles.npz'],'makes':'isles.npz','needs':['chichijima_dem']},'chichijima_dem':{'script':'tools/fetch_terrain.py','args':[],'makes':'chichijima_dem.npz'}}
class Ocean(Earth):
    THIN=1.
    def thin(s,w): return float(1-lens.sm(np.log(2.4e4),np.log(1.5e5),np.log(w)))      # 贴近海面时云很少，拉远后才一片片进来
make=Ocean
