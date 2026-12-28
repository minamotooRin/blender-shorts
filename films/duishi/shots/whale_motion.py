"""母子段的运动时间表：画面、尾迹模拟和大迁徙一段共用。时间从该段开头起算，单位秒、米。"""
import numpy as np
HEAD=np.array([np.cos(np.radians(14.)),np.sin(np.radians(14.))])       # 母鲸航向
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
def tref(film): # 画面宽 28.5 米、与定稿样张对应的时刻
    q=film.key['whales']; a,b=q['t0'],q['t1']+.5
    for _ in range(50): m=(a+b)/2; a,b=(m,b) if film.width(m)<28.5 else (a,m)
    return a-q['t0']
def speed(t): return 1.55*(.08+.92*float(sm(-6.45,1.55,t)))             # 先静静浮着，再慢慢游起来
def drift(t,tr): return .18*(1-np.exp(-(tr-t)/9.)) if t<tr else -.02*(t-tr)   # 幼鲸从落后处跟上来
def travel(t): g=np.linspace(-16,max(t,-15.9),900); return float(np.trapezoid([speed(x) for x in g],g))      # 相对海水走过的路程
def breath(t): return float(sm(-1.35,.75,t)*(1-sm(2.1,4.3,t)))         # 换气时翻身露出气孔
BLOW=1.                                                                # 呼气开始：画面宽约 9 米，气孔已经在画内
