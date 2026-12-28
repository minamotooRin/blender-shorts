"""海的纹理：画面宽 2 万到 30 万米。从月夜里的父岛接过来。涡旋把浮游植物卷成螺线。与雷暴、气辉、地球共用一个渲染器，所以云和海能一直接下去。"""
import numpy as np; from shortkit import lens; from earth import Earth, CLEAR
LOOK={'ocean':[[0,{'ev':.55,'contrast':1.14,'sat':1.}],[3.,{'ev':.88,'contrast':1.14,'sat':1.}],[7.2,{'ev':1.05,'contrast':1.13,'sat':1.}]]}
SIMS={'ocean_flow':{'script':'sims/ocean_flow.py','args':['{cache}/ocean_flow.npz'],'makes':'ocean_flow.npz'},'isles':{'script':'sims/isles.py','args':['{cache}/chichijima_dem.npz','{cache}/island_raw.npz','{cache}/isles.npz'],'makes':'isles.npz','needs':['chichijima_dem','island_raw']},'chichijima_dem':{'script':'tools/fetch_terrain.py','args':[],'makes':'chichijima_dem.npz'},'island_raw':{'script':'tools/fetch_island.py','args':[],'makes':'island_raw.npz','needs':['chichijima_dem']}}
class Ocean(Earth):
    THIN=1.
    def thin(s,w): return float(1-lens.sm(*CLEAR,np.log(w)))      # 贴近海面时云很少，拉远后才一片片进来
    def dusk(s,w): # 刚从父岛拉上来时还是那片只有月光的海；画面越宽，浮游植物的光和云上的月光越多，海慢慢亮起来
        k=1-lens.sm(np.log(2.8e4),np.log(2.4e5),np.log(w)); return np.float32([.235,.285,.385])**k,np.float32([1.55,1.33,1.])**k
make=Ocean
