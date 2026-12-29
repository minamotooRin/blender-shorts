"""银河转动的总账：从星云、旋臂到银河全貌，再到它缩成一粒旋涡，全用这一份，所以转得快慢处处相接，没有哪一刻忽然动起来。
转得极慢，按真实的方向（顺时针）。快慢从零起步，SLOW 到 FULL 之间匀匀地加上去，到银河收全时正好是太阳那一圈真实的角速度：银幕 1 秒约 150 万年。
太阳附近看时，画面跟着太阳走，万物绕着画面正中转；越拉越远，转动的中心顺着连线滑向银心，看到整个银盘时就是绕着银心转。
起先整张盘像一块板那样转（里外的快慢之差，在这么小的一片里看不出来）；银河的轮廓进来以后，改由动力学模拟自己的钟接着转，里圈快、外圈慢。两种转法此消彼长，太阳那一圈的快慢始终连着。"""
import numpy as np
GC=np.array([6.885,-4.452])   # 银心相对太阳的投影位置，千秒差距
SLOW,FULL=194.5,218.5   # 起步、走匀的时刻（全片秒数）
OM=-.0313*1.5           # 走匀以后太阳那一圈的角速度，弧度每秒；负号是顺时针
W0,W1=1.6e20,5.0e20     # 画面宽在这两者之间时，转动的中心从太阳滑到银心
TM,RATE=600.,1.5        # 模拟的钟：起先停在哪一刻，走匀以后每秒多少百万年
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def rot(x,y,a): c,s=np.cos(a),np.sin(a); return c*x-s*y,s*x+c*y
class Spin:
    """at(T) 返回 (盘面转过的角度, 银心此刻在画面里的位置)；clock(T) 是模拟的钟。T 为全片秒数"""
    one={}
    def __new__(c,film):
        f=getattr(film,'f',film); k=id(f)
        if k not in c.one: s=super().__new__(c); s.make(f); c.one[k]=s
        return c.one[k]
    def __init__(s,film): pass
    def make(s,f):
        g=np.linspace(190.,226.,36001); h=g[1]-g[0]; w=np.array([f.width(t) for t in g[::20]]); w=np.interp(g,g[::20],w); om=OM*sm(SLOW,FULL,g); t1=f.when(W1); r=sm(t1,t1+4.2,g)      # r：交给模拟自己的钟的那一份
        c=sm(np.log(W0),np.log(W1),np.log(w)); I=lambda y:np.r_[0,np.cumsum((y[1:]+y[:-1])/2)*h]; s.g=g; s.ck=I(RATE*r*om/OM); a=I((1-c)*om); s.a=a-a[-1]; s.th=I(om*(1-r))+s.a[0]
    def at(s,T): a=float(np.interp(T,s.g,s.a)); return float(np.interp(T,s.g,s.th)),np.array(rot(*GC,a))
    def clock(s,T): return TM+float(np.interp(T,s.g,s.ck))+RATE*max(T-s.g[-1],0.)
