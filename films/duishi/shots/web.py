"""宇宙网：从牧夫座空洞拉远到一百六十亿光年。物质沿冷蓝的纤维流向暖金的节点，正中那个最亮的节点就是后发座星系团；视场越大景深越深，前后几层网叠出纵深。
一次曝光，没有插入任何特写。网来自引力模拟（sims/web_slices.py），画法全部在 web_core.py 里，与“长城与空洞”“宇宙全貌”是同一张网。"""
import numpy as np
from shortkit.stage import Shot; from web_core import Web, MPC
LOOK={'web':{'ev':.5,'contrast':1.18}}
SIMS={'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']},
 'shell2160':{'script':'sims/webshell.py','args':['2160','{cache}/shell2160.npz'],'env':{'DIST':'80,130,210,330,520,850,1400','TH':'14,15,17,20,24,28,34'},'makes':'shell2160.npz'},
 'web_disc':{'script':'sims/web_disc.py','args':['{cache}/shell2160.npz','{cache}/web_disc.npz'],'env':{'GAM':'2.75','GAS':'.30','HALO':'.45','NP':'.011','PA':'.12','GN':'.95','LW':'1.15,1.0,.72,.44,.26,.16,.09'},'makes':'web_disc.npz','needs':['shell2160']}}
class CosmicWeb(Shot):
    def setup(s): s.web=Web(s.ctx,flow=True)
    def frame(s,t,w): return np.ascontiguousarray(s.web.main(w/MPC,26.+t),np.float32)   # 时间接着“长城与空洞”往下走
make=CosmicWeb
