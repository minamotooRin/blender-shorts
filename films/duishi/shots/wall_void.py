"""长城与牧夫座空洞：后发座星系团缩成长城上最亮的一个节点，长城正面朝着镜头，由一个个星系织成；视场继续张开，牧夫座空洞进入画面右上方，里面几乎什么都没有，只有零星几粒星系。
开头与“后发座星系团”共用同一片天空（localgroup.Sky），其后是引力模拟的宇宙网（sims/web_slices.py），空洞放在真实方位。画面宽度严格跟随全片的变焦。"""
import numpy as np
from shortkit import lens; from shortkit.lens import C; from shortkit.stage import Shot; from localgroup import Sky; from web_core import *
LOOK={'wall_void':{'ev':.5,'contrast':1.18}}
SIMS={'gal_movie':{'script':'sims/gal_movie.py','args':['1.5','960','390','745','{cache}/gal_movie','465','5'],'env':{'MD':'5.6e10','RH':'4.2','MB':'.7e10','Q':'1.1'},'makes':'gal_movie.npz'},'web500':{'script':'sims/nbody.py','args':['256','384','500','32','11','{cache}/web500.npz'],'makes':'web500_grid.npy'},'web_slices':{'script':'sims/web_slices.py','args':['{cache}/web500.npz','{cache}/web_slices'],'makes':'web_slices/ok','needs':['web500']}}
GL=[(57.,61.,(1.,.80,.52),1.,.5),(98.,96.,(.66,.86,1.2),.95,.35),(70.,109.,(1.,.90,.72),.85,.8),(106.,66.,(.60,.82,1.25),1.,.4)]   # 空洞里的几粒星系：位置（Mpc，以星系团为原点）、颜色、亮度、扁率
class WallVoid(Shot):
    def setup(s): s.s=Sky(s.ctx)
    def glints(s,o,w): # 它们一直在那里，随变焦从画面外收进来，再缩进网里
        K=s.K; px=w/s.W; a=S(np.log(60),np.log(140),np.log(w))*(1-S(np.log(330),np.log(700),np.log(w)))
        if a<=0: return o
        for x,y,c,I,e in GL:
            g=I*.62*a; X,Y=(x+C0[0])/px+s.W/2,s.H/2-(y+C0[1])/px; k=np.array(c,np.float32); r=min(max(.85/px*.22,.9*K),7*K); G=np.zeros((1,12),np.float32); G[0]=[x+C0[0],y+C0[1],r*px,.8,.6,e,g*.55,*k,0,1]; lens.galaxies(o,G,px); lens.stars(o,[X],[Y],[k*g*14*K*K],.8*max(K,.6)); lens.stars(o,[X],[Y],[k*g*16*K*K],4.2*K)
        return o
    def frame(s,t,w): return s.glints(np.ascontiguousarray(s.s.draw(6.+9+t,w),np.float32),w/MPC)
make=WallVoid
