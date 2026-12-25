"""片场：时间轴、镜头接口、逐帧输出。每个镜头是一个类，只需要回答“第 t 秒、画面宽 w 米时，画面是什么”。"""
import json, os, sys, time; from pathlib import Path; import numpy as np
from scipy.interpolate import PchipInterpolator
from . import paths, lens
class Film:
    """时间表。画面宽度由每段的平均变焦速度积分而来，速度再平滑过一遍，所以拉远从头到尾没有顿挫；只增不减。"""
    def __init__(s,folder):
        s.dir=Path(folder); s.j=json.load(open(s.dir/'film.json',encoding='utf-8')); s.shots=s.j['shots']; t=0; T=[0.]; L=[np.log(s.shots[0]['width_m'][0])]
        for i,q in enumerate(s.shots):
            q['t0']=t
            for a,w in q.get('zoom',[]): T.append(t+a); L.append(np.log(w))
            t+=q['seconds']; T.append(t); L.append(np.log(q['width_m'][1])); q['t1']=t; q['no']=i+1; q['src']=q.get('src') or [q['t0'],q['t1']]
        s.seconds=t; s.key={q['key']:q for q in s.shots}; s.ov=s.j.get('overlap',.5)
        n=240; g=np.arange(-2*n,int((t+2)*n)+1)/n; v=np.gradient(np.interp(g,T,L,left=L[0]+0.,right=L[-1]),1/n); v[g<0]=v[(g>=0)&(g<.2)].mean(); sg=s.j.get('ease',.55)*n; k=np.arange(-int(4*sg),int(4*sg)+1); k=np.exp(-.5*(k/sg)**2); k/=k.sum(); v=np.convolve(np.pad(v,len(k)//2,mode='edge'),k,'valid'); l=np.concatenate([[0],np.cumsum((v[1:]+v[:-1])/2/n)]); i0=2*n; l=l-l[i0]+L[0]; e=np.interp(t,g,l); l=l+(L[-1]-e)*np.clip((g-T[1])/(t-T[1]),0,1); s._g,s._l=g,np.maximum.accumulate(l)
    def width(s,t): return float(np.exp(np.interp(t,s._g,s._l)))   # 全片时间 t（秒）对应的画面宽（米）
    def seam(s,i): # 第 i 段与上一段的套合：[起, 止]；同一空间或剪辑处没有
        q=s.shots[i]
        if i==0 or q.get('cut') or q.get('join')=='same': return None
        return [q['t0']-q.get('lead',s.ov),q['t0']+q.get('tail',s.ov)]
    def frames(s,key,fps): # 该段需要渲染的全片帧号，套合的两端各多出一截
        i=s.key[key]['no']-1; q=s.shots[i]; a=s.seam(i); b=s.seam(i+1) if i+1<len(s.shots) else None; return range(int(round((a[0] if a else q['t0'])*fps)),int(round((b[1] if b else q['t1'])*fps)))
    def layers(s,t): # 时刻 t 由哪几段组成：[(key, 套合参数)]；套合参数=(起, 止)
        for i,q in enumerate(s.shots):
            if t<q['t1'] or i==len(s.shots)-1: break
        for k in (i+1,i):
            m=s.seam(k) if k<len(s.shots) else None
            if m and m[0]<=t<m[1]: return [(s.shots[k-1]['key'],None),(s.shots[k]['key'],m)]
        return [(q['key'],None)]
    def clock(s,key,t): q=s.key[key]; return t*(q['src'][1]-q['src'][0])/q['seconds']   # 段内时刻换成镜头脚本自己的时钟
class Inner:
    """镜头脚本看到的时间表：它按自己的时钟（src 区间）走，画面宽度则取全片现在的变焦"""
    def __init__(s,film,key):
        s.f,s.dir,s.j,s.seconds=film,film.dir,film.j,film.seconds; s.key={k:{**q,'t0':q['src'][0],'t1':q['src'][1],'seconds':q['src'][1]-q['src'][0]} for k,q in film.key.items()}; s.q=film.key[key]; o=[q for q in film.shots if q['src'][0]!=q['t0'] or q is s.q]; s.shots=film.shots
        s.a=[x for q in o for x in (q['src'][0],q['src'][1]-1e-6)]; s.b=[x for q in o for x in (q['t0'],q['t1'])]
    def real(s,T):
        a,b=s.q['src']; e=(b-a)*.8+2
        return s.q['t0']+(T-a)*s.q['seconds']/(b-a) if a-e<=T<=b+e else float(np.interp(T,s.a,s.b))
    def width(s,T): return s.f.width(s.real(T))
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
