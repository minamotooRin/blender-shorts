"""长城与牧夫座空洞：长城正面朝着镜头，薄得像一张网，由一个个星系织成；随后视场张开，牧夫座空洞进入画面右上方，里面几乎什么都没有，只有零星几粒星系依次亮起。
星系来自引力模拟（sims/web_slices.py），空洞放在真实方位。画面宽度严格跟随全片的变焦。"""
import numpy as np
from shortkit import lens; from shortkit.lens import C; from shortkit.stage import Shot; from web_core import *
LOOK={'wall_void':{'ev':.5,'contrast':1.18}}
SIMS={'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
GL=[(6.2,57.,61.,(1.,.80,.52),1.,.5),(7.4,98.,96.,(.66,.86,1.2),.95,.35),(8.9,70.,109.,(1.,.90,.72),.85,.8),(10.,106.,66.,(.60,.82,1.25),1.,.4)]   # 亮起时刻、位置（Mpc）、颜色、亮度、扁率
class WallVoid(Shot):
    def setup(s): s.web=Web(s.ctx)
    def glints(s,o,t,w): # 空洞里的几粒星系：亮起来，然后一直留在那里
        K=s.K; px=w/s.W
        for t0,x,y,c,I,e in GL:
            d=t-t0+.5/30
            if d<0: continue
            g=I*(.55+2.2*np.exp(-d/.75))*min(1.,(d+.02)/.07); X,Y=x/px+s.W/2,s.H/2-y/px; k=np.array(c,np.float32); r=min(max(.85/px*.22,.9*K),7*K)
            G=np.zeros((1,12),np.float32); G[0]=[x,y,r*px,.8,.6,e,g*.55,*k,0,1]; lens.galaxies(o,G,px); lens.stars(o,[X],[Y],[k*g*14*K*K],.8*max(K,.6)); lens.stars(o,[X],[Y],[k*g*16*K*K],4.2*K); lens.stars(o,[X],[Y],[k*g*np.exp(-d/.5)*60*K*K],17*K)
        return o
    def frame(s,t,w): m=w/MPC; return s.glints(np.ascontiguousarray(s.web.image(m)),t,m).astype(np.float32)
make=WallVoid
