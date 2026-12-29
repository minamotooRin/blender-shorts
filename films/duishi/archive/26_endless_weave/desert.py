"""看得见的缩放。弦和夸克之间隔着十几个数量级，已知的物理里什么也没有；镜头在 0:10–0:13 里一口气穿过去，每一格缩小一倍半，前后两格对不上，看上去反而像停住了；
过了那里又慢下来，一秒只缩小一倍多。那里没有带尺寸的东西，也就没有什么能告诉眼睛走了多远。所以画的时候按“看得见的画面宽”来缩：
从 0:10 到 0:23，一圈圈的弦网都以每秒 .6 个数量级稳稳地缩，不快不慢，到夸克入画时才与镜头真正的画面宽合上。
它只是真正画面宽的单调函数，片尾倒着放大时原样退回去。"""
import numpy as np
from shortkit import lens
CAP=.60; SPAN=(9.1,9.9,22.0,25.2)      # 每秒缩几个数量级；在片中哪几秒起作用（渐入、渐出）
class Seen:
    def __init__(s,width):
        t=np.arange(7.,28.,.002); s.L=np.log([width(x) for x in t]); r=np.gradient(s.L,t); a,b,c,d=SPAN; g=lens.sm(a,b,t)*(1-lens.sm(c,d,t)); v=r**(1-g)*(CAP*np.log(10))**g; s.t=t; s.A=s.L[0]+np.r_[0,np.cumsum((v[1:]+v[:-1])/2)*.002]
    def __call__(s,w): # 真正的画面宽（米）→ 看得见的画面宽（以弦网一头为准）
        l=np.log(w); return float(np.exp(np.interp(l,s.L,s.A) if s.L[0]<l<s.L[-1] else l if l<=s.L[0] else l+s.A[-1]-s.L[-1]))
def shoot(s,t): # 与 Shot.shoot 相同，只是变焦模糊按看得见的缩放来拖
    f=s.ctx.film; T=s.shot['t0']+t; d=.5/s.ctx.fps; return lens.zoomblur(np.asarray(s.frame(t,f.width(T)),np.float32),s.see(f.width(T+d/2))/s.see(f.width(T-d/2)))
