"""鲸皮：从眼睛四周退到整个头，画面单位厘米。鲸的身体、皮肤、眼睛、海面与母子一段是同一个模型、同一套着色（whales.py），这里只多一层海水的散射光（gaze.py 的 sea），
画面放宽到一米多时水色渐渐让开，露出头部的轮廓和发光的海面。藤壶见 barnacles.py。"""
import numpy as np; from shortkit import lumen; from shortkit.stage import Shot, Ctx; import whales
LOOK={'skin':[[0.,{'ev':.55,'contrast':1.15,'sat':1.05}],[4.,{'ev':.55,'contrast':1.15,'sat':1.05}],[10.1,{'ev':.55,'contrast':1.15,'sat':1.}]]}      # 饱和度在交给母子一段之前慢慢落到 1，换手那一帧颜色不跳
class Skin(Shot):
    def setup(s):
        lumen.init(); i=lumen.init; lumen.init=lambda *a:None      # 鲸的模块里不要再初始化一次显卡
        try: s.wh=whales.make(Ctx(s.ctx.film,s.W,s.H,s.ctx.fps,s.ctx.q),s.ctx.film.key['whales'])
        finally: lumen.init=i
    def frame(s,t,w):
        h=s.wh; t=t-s.shot['seconds']; b=h.frame(t,w).astype(np.float32); m=np.ones((s.H,s.W),np.float32)
        if h.mask is not None: m[h.mask[0]]=h.mask[1]
        return h.gz.sea(b,w*100,h.clock(t),m)
make=Skin
