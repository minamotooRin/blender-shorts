"""片场：时间轴、镜头接口、逐帧输出。每个镜头是一个类，只需要回答“第 t 秒、画面宽 w 米时，画面是什么”。"""
import json, os, sys, time; from pathlib import Path; import numpy as np
from scipy.interpolate import PchipInterpolator
from . import paths, lens
class Film:
    def __init__(s,folder):
        s.dir=Path(folder); s.j=json.load(open(s.dir/'film.json',encoding='utf-8')); s.shots=s.j['shots']; t=0; T=[0.]; L=[np.log(s.shots[0]['width_m'][0])]
        for i,q in enumerate(s.shots):
            q['t0']=t
            for a,w in q.get('zoom',[]): T.append(t+a); L.append(np.log(w))
            t+=q['seconds']; T.append(t); L.append(np.log(q['width_m'][1])); q['t1']=t; q['no']=i+1
        s.seconds=t; s._w=PchipInterpolator(np.array(T,float),np.array(L),extrapolate=True); s.key={q['key']:q for q in s.shots}; s.ov=s.j.get('overlap',.5)
    def width(s,t): return float(np.exp(s._w(np.clip(t,-1,s.seconds+1))))   # 全片时间 t（秒）对应的画面宽（米）
    def frames(s,key,fps): # 该段需要渲染的全片帧号，两端各多出 ov 秒用于交接
        q=s.key[key]; i=q['no']; a=q['t0']-(s.ov if i>1 and not q.get('cut') else 0); b=q['t1']+(s.ov if i<len(s.shots) and not s.shots[i].get('cut') else 0); return range(int(round(a*fps)),int(round(b*fps)))
    def layers(s,t): # 时刻 t 由哪几段组成：[(key, 交接进度)]
        for i,q in enumerate(s.shots):
            if t<q['t1'] or i==len(s.shots)-1: break
        if i+1<len(s.shots) and not s.shots[i+1].get('cut') and t>q['t1']-s.ov: return [(q['key'],None),(s.shots[i+1]['key'],(t-(q['t1']-s.ov))/(2*s.ov))]
        if i and not q.get('cut') and t<q['t0']+s.ov: return [(s.shots[i-1]['key'],None),(q['key'],(t-(q['t0']-s.ov))/(2*s.ov))]
        return [(q['key'],None)]
class Ctx:
    """一次渲染的环境：画幅、帧率、缓存和数据目录、质量"""
    def __init__(s,film,W,H,fps,q=1.): s.film,s.W,s.H,s.fps,s.q=film,W,H,fps,q; s.cache=paths.cache(film.dir.name); s.data=Path(os.environ.get('SHORTS_DATA',film.dir/'data')); s.K=W/1920
class Shot:
    """镜头基类。shot 为 film.json 里的那一段；frame(t,w) 返回 (H,W,3) 线性光，t 从该段开头起算（交接处会略小于 0 或超过时长）"""
    def __init__(s,ctx,shot): s.ctx,s.shot,s.W,s.H,s.K=ctx,shot,ctx.W,ctx.H,ctx.K; s.setup()
    def setup(s): pass
    def frame(s,t,w): raise NotImplementedError
    def shoot(s,t): # 含变焦模糊的一格；frame 也可以返回 (主曝光, 不参与变焦模糊的第二次曝光)
        f=s.ctx.film; T=s.shot['t0']+t; w=f.width(T); d=.5/s.ctx.fps; r=f.width(T+d/2)/f.width(T-d/2); o=s.frame(t,w)
        if isinstance(o,tuple): return lens.zoomblur(np.asarray(o[0],np.float32),r)+o[1]
        return lens.zoomblur(np.asarray(o,np.float32),r)
