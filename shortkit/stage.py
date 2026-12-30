"""片场：时间轴、镜头接口、逐帧输出。每个镜头是一个类，只需要回答“第 t 秒、画面宽 w 米时，画面是什么”。"""
import json, os, sys, time; from pathlib import Path; import numpy as np
from scipy.interpolate import PchipInterpolator
from . import paths, lens
class Clock:
    """镜头脚本自己的钟。spec 为空：与全片同一只钟；为数：全片秒数加上它；为 [[画面宽, 脚本时刻], ...]：按画面宽对时，中间平滑，两端照原速延伸"""
    def __init__(s,film,spec):
        s.d=float(spec or 0) if not isinstance(spec,list) else None
        if s.d is None: x=[film.when(w) for w,_ in spec]; f=PchipInterpolator(x,[v for _,v in spec]); s.x=np.linspace(x[0],x[-1],4000); s.y=f(s.x); s.r=[(s.y[1]-s.y[0])/(s.x[1]-s.x[0]),(s.y[-1]-s.y[-2])/(s.x[-1]-s.x[-2])]
    def __call__(s,t):
        if s.d is not None: return t+s.d
        return float(s.y[0]+(t-s.x[0])*s.r[0] if t<s.x[0] else s.y[-1]+(t-s.x[-1])*s.r[1] if t>s.x[-1] else np.interp(t,s.x,s.y))
    def inv(s,v): # 脚本时刻 → 全片秒数
        if s.d is not None: return v-s.d
        return float(s.x[0]+(v-s.y[0])/s.r[0] if v<s.y[0] else s.x[-1]+(v-s.y[-1])/s.r[1] if v>s.y[-1] else np.interp(v,s.y,s.x))
    def rate(s,t): return s(t+.01)/.02-s(t-.01)/.02
def curve(c):
    """变焦曲线：每秒拉远几个数量级（rate）是画面宽的函数，对数插值；起步与收尾按时间收，整体再乘一个系数，使拉远正好用 forward 秒。随后定格 hold 秒，再用 back 秒放大回起点。linger 让后面某一段尺度多用几秒。
    返回 (时间, 画面宽的自然对数, 拉远结束的时刻, 开始放大的时刻)"""
    e=lambda x:(lambda t:t*t*(3-2*t))(np.clip(x,0,1)); l0,l1=np.log10(c['from']),np.log10(c['to']); X=np.array(c['rate'],float); f=PchipInterpolator(X[:,0],np.log(X[:,1])); dt=1/240.
    g=np.linspace(l0,l1+.5,60001); g_=np.exp(-f(np.clip(g,X[0,0],X[-1,0]))); tau=np.r_[0,np.cumsum((g_[1:]+g_[:-1])/2)*(g[1]-g[0])]      # 速率为一倍时走到各个宽度要多久
    n=int(round(c['forward']/dt)); t=np.arange(n+1)*dt; h=lambda x:np.where(x<1,x**3-x**4/2,x-.5)      # h 是平滑起步的积分
    E=.04*t+.96*c['in']*h(t/c['in']); r1=1/np.interp(l1,g,g_); E1=lambda k:k*r1*c['out']*h(np.clip((c['forward']-t)/c['out'],0,1))      # 收尾那几秒从终点倒着算
    def run(k): a=np.interp(k*E,tau,g); b=l1-E1(k); m=int(n-c['out']/dt); return a,b,m,a[m]-b[m]
    lo,hi=.8,1.25
    for _ in range(40): k=(lo+hi)/2; lo,hi=(lo,k) if run(k)[3]>0 else (k,hi)
    a,b,m,_=run(k); v=np.r_[a[:m],b[m:]]; v[0]=l0; u=t; end=c['forward']; q=c['back']
    if c.get('linger'): # 放慢：画面宽进入 shape 的范围后，时间按比例拉长，正好多用 seconds 秒；在此之前的时刻一帧不动
        L=c['linger']; S=np.array(L['shape'],float); s=np.where(v>S[0,0],PchipInterpolator(S[:,0],S[:,1])(np.clip(v,S[0,0],S[-1,0])),0); x=np.r_[0,np.cumsum((s[1:]+s[:-1])/2)*dt]; u=t+x*L['seconds']/x[-1]; end+=L['seconds']
    h=end+c['hold']
    x=np.linspace(l0,l1,6000); (a0,a1),(b0,b1)=q['skip']; m=1-q['faster']*e((x-a0)/(a1-a0))*(1-e((x-b0)/(b1-b0))); m=np.r_[0,np.cumsum((m[1:]+m[:-1])/2)]; m/=m[-1]      # 反向时，空无一物的那一段再快一些
    d=np.linspace(0,q['seconds'],int(round(q['seconds']/dt))+1); y=np.clip(d/q['ramp'],0,1)**3*np.clip((q['seconds']-d)/q['settle'],0,1)**2.6; y=np.r_[0,np.cumsum((y[1:]+y[:-1])/2)]; y/=y[-1]
    return np.r_[u,h+d],np.r_[v,np.interp(1-y,m,x)]*np.log(10),end,h
class Film:
    """时间表。film.json 的 curve 定下整条变焦曲线，每一段只写画面宽从多少到多少，起止时刻由曲线算出，所以拉远从头到尾没有顿挫；拉远时只增不减，最后一段原路放大回起点。
    没有 curve 的影片照旧：画面宽度由每段的平均变焦速度积分而来，速度再平滑过一遍"""
    def __init__(s,folder):
        s.dir=Path(folder); s.j=json.load(open(s.dir/'film.json',encoding='utf-8')); s.shots=s.j['shots']; s.ov=s.j.get('overlap',.5); s.turn=None; c=s.j.get('curve')
        if c:
            s._g,s._l,s.end,s.turn=curve(c); n=int(np.searchsorted(s._g,s.end+1e-9)); s._f=s._g[:n],s._l[:n]; s._b=s._g[n:][::-1],s._l[n:][::-1]; s.seconds=round(s.turn+c['back']['seconds'],6)
            for q in s.shots: q['t0'],q['t1']=[s.when(w,q.get('back')) for w in q['width_m']]; q['t1']=s.turn if q.get('hold') else q['t1']
            s.shots[0]['t0']=0.; s.shots[-1]['t1']=s.seconds
            for a,b in zip(s.shots,s.shots[1:]):
                if b.get('back') and not a.get('back'): b['t0']=a['t1']
                assert abs(a['t1']-b['t0'])<1e-6,(a['key'],b['key'])
            for q in s.shots: q['seconds']=q['t1']-q['t0']
        else: s.old()
        for i,q in enumerate(s.shots): q['no']=i+1
        s.key={q['key']:q for q in s.shots}; k=s.j.get('clocks',{}); s.clocks={q['key']:Clock(s,k.get(q.get('clock_of'))) for q in s.shots}
        for q in s.shots: # src：这一段在脚本自己的钟上从几点到几点
            if not c and q.get('src'): f=Clock(s,None); a,b=q['src']; r=(b-a)/q['seconds']; f.d=None; f.x=np.array([q['t0'],q['t1']]); f.y=np.array([a,b],float); f.r=[r,r]; s.clocks[q['key']]=f
            q['src']=[s.clocks[q['key']](q['t0']),s.clocks[q['key']](q['t1'])]
    def old(s):
        t=0; T=[0.]; L=[np.log(s.shots[0]['width_m'][0])]
        for q in s.shots:
            q['t0']=t
            for a,w in q.get('zoom',[]): T.append(t+a); L.append(np.log(w))
            t+=q['seconds']; T.append(t); L.append(np.log(q['width_m'][1])); q['t1']=t
        s.seconds=t; n=240; g=np.arange(-2*n,int((t+2)*n)+1)/n; v=np.gradient(np.interp(g,T,L,left=L[0]+0.,right=L[-1]),1/n); v[g<0]=v[(g>=0)&(g<.2)].mean(); sg=s.j.get('ease',.55)*n; k=np.arange(-int(4*sg),int(4*sg)+1); k=np.exp(-.5*(k/sg)**2); k/=k.sum(); v=np.convolve(np.pad(v,len(k)//2,mode='edge'),k,'valid'); l=np.concatenate([[0],np.cumsum((v[1:]+v[:-1])/2/n)]); i0=2*n; l=l-l[i0]+L[0]; e=np.interp(t,g,l); l=l+(L[-1]-e)*np.clip((g-T[1])/(t-T[1]),0,1); s._g,s._l=g,np.maximum.accumulate(l); s._f=s._b=s._g,s._l
    def width(s,t): return float(np.exp(np.interp(t,s._g,s._l)))   # 全片时间 t（秒）对应的画面宽（米）
    def when(s,w,back=False): t,l=s._b if back else s._f; return float(np.interp(np.log(w),l,t))   # 画面宽到 w 米的时刻；back：收尾放大时经过它的时刻
    def seam(s,i): # 第 i 段与上一段的套合：[起, 止]；同一空间或剪辑处没有
        q=s.shots[i]
        if i==0 or q.get('cut') or q.get('join')=='same': return None
        return [q['t0']-q.get('lead',s.ov),q['t0']+q.get('tail',s.ov)]
    def frames(s,key,fps): # 该段需要渲染的全片帧号，套合的两端各多出一截；收尾放大由前面的画面合成，不用渲
        i=s.key[key]['no']-1; q=s.shots[i]; a=s.seam(i); b=s.seam(i+1) if i+1<len(s.shots) else None; return range(int(round((a[0] if a else q['t0'])*fps)),int(round((b[1] if b else q['t1'])*fps))) if q.get('module') else range(0)
    def layers(s,t): # 时刻 t 由哪几段组成：[(key, 套合参数)]；套合参数=(起, 止)
        for i,q in enumerate(s.shots):
            if t<q['t1'] or i==len(s.shots)-1: break
        for k in (i+1,i):
            m=s.seam(k) if k<len(s.shots) else None
            if m and m[0]<=t<m[1]: return [(s.shots[k-1]['key'],None),(s.shots[k]['key'],m)]
        return [(q['key'],None)]
    def clock(s,key,t): q=s.key[key]; return s.clocks[key](q['t0']+t)-q['src'][0]   # 段内时刻换成镜头脚本自己的时钟
class Inner:
    """镜头脚本看到的时间表：它按自己的钟走，画面宽度则取全片现在的变焦"""
    def __init__(s,film,key): s.f,s.dir,s.j,s.seconds,s.shots,s.c=film,film.dir,film.j,film.seconds,film.shots,film.clocks[key]; s.key={k:{**q,'t0':q['src'][0],'t1':q['src'][1],'seconds':q['src'][1]-q['src'][0]} for k,q in film.key.items()}
    def real(s,T): return s.c.inv(T)      # 脚本时刻 → 全片秒数
    def width(s,T): return s.f.width(s.real(T))
    def when(s,w): return s.f.when(w)      # 画面宽到 w 米的全片秒数
def fine(W,most): # 每个像素横竖各取几个点。画幅超过 most 时默认只取一个，省时省显存；--super 时大画幅也取两个，水面高光、海浪这类细碎的东西更稳
    return W<=most or os.environ.get('SHORTS_SUPER')=='1'
def detail(W): # 细纹淡出的界线按画面比例定：画幅再大，也按 1920 宽时看得见的那些细纹来画，4K 与 1080p 是同一张画面。乘在“一个像素有多大”上；--detail 3840 则让 4K 多画一层更细的底纹
    return max(W/float(os.environ.get('SHORTS_DETAIL') or 1920),1.)
class Ctx:
    """一次渲染的环境：画幅、帧率、缓存和数据目录、质量"""
    def __init__(s,film,W,H,fps,q=1.): s.film,s.W,s.H,s.fps,s.q=film,W,H,fps,q; s.cache=paths.cache(film.dir.name); s.data=Path(os.environ.get('SHORTS_DATA',film.dir/'data')); s.K=W/1920
class Shot:
    """镜头基类。shot 为 film.json 里的那一段；frame(t,w) 返回 (H,W,3) 线性光，t 从该段开头起算（交接处会略小于 0 或超过时长）"""
    def __init__(s,ctx,shot): s.ctx,s.shot,s.W,s.H,s.K=ctx,shot,ctx.W,ctx.H,ctx.K; s.setup()
    def setup(s): pass
    def frame(s,t,w): raise NotImplementedError
    def shoot(s,t): # 含变焦模糊的一格，t 为脚本自己的时钟；frame 也可以返回 (主曝光, 不参与变焦模糊的第二次曝光)
        f=s.ctx.film; T=s.shot['t0']+t; w=f.width(T); d=.5/s.ctx.fps*getattr(s,'rate',1.); r=f.width(T+d/2)/f.width(T-d/2); o=s.frame(t,w)
        if isinstance(o,tuple): return lens.zoomblur(np.asarray(o[0],np.float32),r)+o[1]
        return lens.zoomblur(np.asarray(o,np.float32),r)
