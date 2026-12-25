#!/usr/bin/env python3
"""《对视》的统一入口。
  python films/duishi/render.py --list                        列出全部镜头、起止时间和帧号
  python films/duishi/render.py --prepare                     生成全部模拟数据（只需一次，可断点续做）
  python films/duishi/render.py --frames all --gpu 0          渲染全片；每块显卡各开一个进程，互相自动分帧
  python films/duishi/render.py --frames moon,sun --res 960x540 --fps 15   只渲染某几段，先看低清
  python films/duishi/render.py --peek jupiter@3.5            渲染某段第 3.5 秒的一张 PNG
  python films/duishi/render.py --assemble                    交接、统一成像、编码成片，并混入 score.wav 与 sfx.wav（有就混）
  python films/duishi/render.py --still eye                   渲染已定稿的样张
分帧靠占位文件：同时开多少个进程、开在几台共享磁盘的机器上都可以，不会重复渲染；中断后重跑同一条命令即可续渲。"""
import argparse, ast, functools, importlib, json, os, subprocess, sys, time, socket
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent; sys.path[:0]=[str(ROOT),str(HERE),str(HERE/'shots'),str(HERE/'sims')]
ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__)
ap.add_argument('--list',action='store_true'); ap.add_argument('--prepare',action='store_true'); ap.add_argument('--frames',metavar='镜头'); ap.add_argument('--peek',nargs='*',metavar='镜头@秒'); ap.add_argument('--assemble',action='store_true'); ap.add_argument('--still',nargs='*')
ap.add_argument('--res'); ap.add_argument('--fps',type=float); ap.add_argument('--gpu',help='显卡编号；cpu 表示只用处理器'); ap.add_argument('--part',help='i/n：只渲染第 i 份（从 0 数起），不写则自动抢帧'); ap.add_argument('--samples',type=int); ap.add_argument('--stale',type=float,default=60,help='占位文件超过多少分钟算作中断'); ap.add_argument('--force',action='store_true'); ap.add_argument('--out',default=str(HERE/'out')); ap.add_argument('--name',default='duishi'); ap.add_argument('--crf',default='16')
a=ap.parse_args()
if a.gpu is not None: os.environ['SHORTS_GPU']='cpu' if a.gpu=='cpu' else 'gpu'; os.environ['CUDA_VISIBLE_DEVICES']='' if a.gpu=='cpu' else a.gpu
from shortkit.stage import Film, Ctx
import numpy as np
F=Film(HERE); J=F.j; W,H=map(int,(a.res or f"{J['width']}x{J['height']}").split('x')); FPS=a.fps or J['fps']; OUT=Path(a.out); FR=OUT/f'{W}x{H}_{FPS:g}fps'
def run(script,args,env):
    e={**os.environ,**env,'PYTHONPATH':str(ROOT)}; print('>',script,*args,flush=True); subprocess.run([sys.executable,str(HERE/script),*args],check=True,env=e,cwd=CACHE)
from shortkit.paths import cache; CACHE=cache('duishi')
def sim(k,force=False):
    s=J['sims'][k]
    if (CACHE/s['makes']).exists() and not force: return print('已有',s['makes'])
    for n in s.get('needs',[]): sim(n)
    run(s['script'],[x.format(cache=CACHE) for x in s['args']],s.get('env',{}))
def ready(q): return (HERE/'shots'/(q['module']+'.py')).exists()
@functools.lru_cache(None)
def meta(module): # 读镜头脚本顶部的 LOOK（成像参数）和 SIMS（需要的模拟数据），不必导入整个脚本
    o={'LOOK':{},'SIMS':{}}; f=HERE/'shots'/(module+'.py')
    if f.exists():
        for n in ast.parse(f.read_text(encoding='utf-8')).body:
            if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in o: o[n.targets[0].id]=ast.literal_eval(n.value)
    return o
for _q in F.shots: J['sims'].update(meta(_q['module'])['SIMS'])
def load(key):
    q=F.key[key]
    for k in meta(q['module'])['SIMS']: sim(k)
    return importlib.import_module(q['module']).make(Ctx(F,W,H,FPS),q)
def keys(s): return [q['key'] for q in F.shots if ready(q)] if s=='all' else s.split(',')
def save(p,im): from shortkit import lumen; t=p.with_suffix('.tmp.exr'); lumen.write_exr(str(t),np.nan_to_num(im,nan=0.,posinf=6e4)); os.replace(t,p)
def claim(p):
    if p.exists() and not a.force: return False
    if a.part: return True
    l=p.with_suffix('.lock')
    if l.exists() and time.time()-l.stat().st_mtime>a.stale*60: l.unlink(missing_ok=True)
    try: fd=os.open(l,os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.write(fd,f'{socket.gethostname()} {os.getpid()}'.encode()); os.close(fd); return True
    except FileExistsError: return False
def frames(sel):
    i,n=map(int,a.part.split('/')) if a.part else (0,1); FR.mkdir(parents=True,exist_ok=True)
    for key in keys(sel):
        if not ready(F.key[key]): print('尚未搭建',key); continue
        d=FR/key; d.mkdir(exist_ok=True); todo=[f for f in F.frames(key,FPS) if (f%n==i) and (a.force or not (d/f'{f:06d}.exr').exists())]; S=None; t0=time.time(); m=0
        for f in todo:
            p=d/f'{f:06d}.exr'
            if not claim(p): continue
            S=S or load(key); im=S.shoot((f+.5)/FPS-F.key[key]['t0']); save(p,im); p.with_suffix('.lock').unlink(missing_ok=True); m+=1
            if m in (1,5) or m%30==0: print(f'{key} 第 {f} 帧，已渲 {m}，平均 {(time.time()-t0)/m:.2f} 秒/帧',flush=True)
        if m: print(f'{key} 完成 {m} 帧，用时 {time.time()-t0:.0f} 秒',flush=True)
        if S is not None: S=None; import gc; gc.collect(); reset()
def reset():
    if 'taichi' in sys.modules:
        import taichi as ti; ti.reset()
def look(key,t): # 该段的成像参数：镜头脚本里的 LOOK={key: {...}}，或随时间变化的关键帧 [[秒, {...}], ...]
    g=meta(F.key[key]['module'])['LOOK'].get(key,{}); b={'ev':0.,'contrast':1.12,'sat':1.}
    if isinstance(g,dict): return {**b,**g}
    ts=[x[0] for x in g]; ks=set(k for x in g for k in x[1]); return {**b,**{k:float(np.interp(t,ts,[x[1].get(k,b.get(k,0.)) for x in g])) for k in ks}}
def peek(items):
    import cv2; from shortkit import grade
    P=OUT/'peek'; P.mkdir(parents=True,exist_ok=True); last=None
    for it in items:
        key,_,s=it.partition('@'); q=F.key[key]
        if last is None or last[0]!=key: last and reset(); last=(key,load(key))
        for x in (s or '0').split('/'): t0=time.time(); im=last[1].shoot(float(x)); t1=time.time(); v=grade.grade(np.nan_to_num(im),**look(key,float(x))); f=P/f'{key}_{float(x):05.2f}.png'; cv2.imwrite(str(f),(v[...,::-1]*255+.5).astype('uint8')); print(f,f'{t1-t0:.1f} 秒','画面宽 %.3g 米'%F.width(q['t0']+float(x)),'分位 50/90/99/99.9',np.round(np.percentile(im,[50,90,99,99.9]),3),flush=True)
def soft(a,b): # 同一幅星空的前后两段（主曝光连续）用平滑叠化；尺度相接的两段用由外向内的嵌套交接
    S={'planets','nearstars'}; return (F.key[a]['module'] in S and F.key[b]['module'] in S) or F.key[a]['module']==F.key[b]['module'] or F.key[b].get('join')=='fade'
def fade(a,b,u): u=u*u*(3-2*u); return a*(1-u)+b*u
def compose(f):
    """第 f 帧成片画面（0-1 RGB）。缺哪一段就用黑场占位"""
    from shortkit import grade, lens
    T=(f+.5)/FPS; L=F.layers(T); im=None; g=None
    for key,u in L:
        p=FR/key/f'{f:06d}.exr'; x=grade.load(str(p)) if p.exists() else np.zeros((H,W,3),np.float32); lk=look(key,T-F.key[key]['t0'])
        if im is None: im,g=x*2**lk['ev'],lk
        else: im=fade(im,x*2**lk['ev'],u) if soft(L[0][0],key) else lens.nest(im,x*2**lk['ev'],u); g={k:g[k]*(1-u)+lk[k]*u for k in g}
    g=dict(g); g['ev']=0.; v=grade.grade(im,seed=f,**g); fade=float(np.clip(T/.8,0,1)*np.clip((F.seconds-T)/.5,0,1)); return v*fade
def assemble():
    from concurrent.futures import ProcessPoolExecutor; N=int(round(F.seconds*FPS)); mp=OUT/f'{a.name}_{W}x{H}_{FPS:g}fps.mp4'; aud=[OUT/x for x in ('score.wav','sfx.wav') if (OUT/x).exists()]
    cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-r',f'{FPS:g}','-i','-']
    for x in aud: cmd+=['-i',str(x)]
    if aud: cmd+=['-filter_complex',''.join(f'[{i+1}:a]' for i in range(len(aud)))+f'amix=inputs={len(aud)}:normalize=0[a]','-map','0:v','-map','[a]','-c:a','aac','-b:a','320k']
    cmd+=['-c:v','libx265','-tag:v','hvc1','-pix_fmt','yuv420p10le','-crf',a.crf,'-preset','medium','-x265-params','log-level=error','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(mp)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE); t0=time.time()
    with ProcessPoolExecutor(max(1,min(os.cpu_count()-1,16))) as ex:
        for i,b in enumerate(ex.map(_enc,range(N),chunksize=4)):
            p.stdin.write(b)
            if i%300==0: print(f'合成 {i}/{N}  {time.time()-t0:.0f} 秒',flush=True)
    p.stdin.close(); p.wait(); print('完成',mp,'音轨',[x.name for x in aud] or '无')
def _enc(f): return (compose(f)*65535+.5).astype('<u2').tobytes()
def still(i):
    s=J['stills'][i]; exr=OUT/f'{i}_{W}x{H}.exr'; png=exr.with_suffix('.png'); OUT.mkdir(exist_ok=True)
    if png.exists() and not a.force: return print('已有',png.name)
    for k in s['needs']: sim(k)
    run(s['script'],[x.format(out=exr,w=W,h=H,spp=a.samples or s.get('spp',64),cache=CACHE) for x in s['args']],dict(s['env']))
    import cv2; from shortkit import grade
    v=grade.grade(grade.load(str(exr)),**s['grade']); cv2.imwrite(str(png),(v[...,::-1]*255+.5).astype('uint8')); print('完成',png)
if __name__=='__main__':
    if a.prepare: [sim(k) for k in J['sims']]
    if a.still: [still(i) for i in a.still]
    if a.peek: peek(a.peek)
    if a.frames: frames(a.frames)
    if a.assemble: assemble()
    if a.list or not (a.prepare or a.still or a.peek or a.frames or a.assemble):
        for q in F.shots: r=F.frames(q['key'],FPS); print(f"{q['no']:>2} {int(q['t0']//60)}:{q['t0']%60:04.1f} +{q['seconds']:<3} {q['key']:<15}{'●' if ready(q) else '○'} {q['name']}  {q['width_m'][0]:.0e}→{q['width_m'][1]:.0e} 米  帧 {r.start}-{r.stop-1}")
        print(f"共 {F.seconds} 秒，{int(F.seconds*FPS)} 帧；● 已搭建，○ 未搭建")
