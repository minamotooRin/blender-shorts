#!/usr/bin/env python3
"""《对视》的统一入口。
  python films/duishi/render.py --list                        列出全部镜头、起止时间和帧号
  python films/duishi/render.py --prepare                     生成全部模拟数据（只需一次，可断点续做）
  python films/duishi/render.py --frames all --gpu auto       渲染全片；看这台机器有几块显卡、多少内存和核，自动决定开几个进程
  python films/duishi/render.py --frames moon,sun --res 960x540 --fps 15   只渲染某几段，先看低清
  python films/duishi/render.py --peek jupiter@3.5            渲染某段第 3.5 秒的一张 PNG
  python films/duishi/render.py --checks --gpu auto           每段各渲三张检查图，并拼成小样
  python films/duishi/render.py --assemble                    交接、统一成像、编码成片，切成小段并行，断了可以接着合；混入 score.wav 与 sfx.wav（有就混），并列出突变的帧
  python films/duishi/render.py --still eye                   渲染已定稿的样张
分帧靠占位文件：同时开多少个进程、开在几台共享磁盘的机器上都可以，不会重复渲染；中断后重跑同一条命令即可续渲。"""
import argparse, ast, functools, importlib, json, os, subprocess, sys, time, socket
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent; sys.path[:0]=[str(ROOT),str(HERE),str(HERE/'sims')]
from shortkit.paths import shots; sys.path[1:1]=shots(HERE)
ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__)
ap.add_argument('--list',action='store_true'); ap.add_argument('--prepare',action='store_true'); ap.add_argument('--adopt',metavar='数据名',help='认领已有的缓存，不再重算；名字用逗号隔开'); ap.add_argument('--frames',metavar='镜头'); ap.add_argument('--peek',nargs='*',metavar='镜头@秒'); ap.add_argument('--assemble',action='store_true'); ap.add_argument('--checks',nargs='?',const='all',metavar='镜头'); ap.add_argument('--still',nargs='*')
ap.add_argument('--res'); ap.add_argument('--fps',type=float); ap.add_argument('--gpu',help='用哪几块显卡，如 1 或 1,2,3；同一块写两遍就开两个进程；auto 自动决定；cpu 表示只用处理器'); ap.add_argument('--jobs',type=int,help='最多开几个进程；合成时是同时压几小段'); ap.add_argument('--part',help='i/n：只渲染第 i 份（从 0 数起），不写则自动抢帧'); ap.add_argument('--samples',type=int); ap.add_argument('--range',metavar='起-止',help='只渲或只合成全片的某一区间，单位秒，如 56-96'); ap.add_argument('--stale',type=float,default=60,help='别的机器留下的占位文件，超过多少分钟算作中断；本机的看进程在不在'); ap.add_argument('--force',action='store_true'); ap.add_argument('--out',default=str(HERE/'out')); ap.add_argument('--name',default='duishi'); ap.add_argument('--crf',default='16')
a=ap.parse_args()
def memory(): # 还空着多少内存（GB）
    try: return next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable'))/1048576
    except OSError: return 32.
CORES=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 4
def cards(vram=6.,ram=8.,cores=2.5): # 每个进程要多少显存、内存（GB）和几个核。别人占着的显存不算在内，所以共用的机器上也不会挤到别人
    try: L=[[float(x) for x in l.split(',')] for l in subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout.split('\n') if l.strip()]
    except (OSError,subprocess.CalledProcessError): sys.exit('找不到可用的显卡（nvidia-smi 没有回应）。只用处理器时写 --gpu cpu')
    v=os.environ.get('CUDA_VISIBLE_DEVICES'); L=[(int(i),m/1024) for i,m in L if not v or str(int(i)) in v.split(',')]; n={i:int(m//vram) for i,m in L}; top=int(min(a.jobs or 99,memory()//ram,CORES//cores)); o=[]
    for k in range(max(n.values(),default=0)): o+=[str(i) for i,c in n.items() if c>k]      # 先每块卡一个，再轮着加
    o=o[:max(top,1)]
    if not o: sys.exit('显卡都没有空出 6 GB 显存，稍后再试，或用 --gpu 指明')
    print(f'显卡 {len(L)} 块，空着的显存 '+'、'.join(f'{m:.0f}' for _,m in L)+f' GB；{CORES} 核，空着的内存 {memory():.0f} GB；开 {len(o)} 个进程：'+','.join(o),flush=True); return ','.join(o)
if a.gpu=='auto': a.gpu=cards()
GPUS=a.gpu.split(',') if a.gpu else [None]
if len(GPUS)>1: # 几个进程同时跑时平分处理器，免得互相抢
    for v in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','OPENCV_FOR_THREADS_NUM'): os.environ.setdefault(v,str(max(CORES//len(GPUS),2)))
os.environ.setdefault('TI_SKIP_VERSION_CHECK','ON')
if a.gpu is not None: os.environ['SHORTS_GPU']='cpu' if a.gpu=='cpu' else 'gpu'; os.environ['CUDA_VISIBLE_DEVICES']='' if a.gpu=='cpu' else a.gpu
from shortkit.stage import Film, Ctx, Inner
import numpy as np
F=Film(HERE); J=F.j; W,H=map(int,(a.res or f"{J['width']}x{J['height']}").split('x')); FPS=a.fps or J['fps']; OUT=Path(a.out); FR=OUT/f'{W}x{H}_{FPS:g}fps'
def run(script,args,env):
    e={**os.environ,**env,'PYTHONPATH':os.pathsep.join([str(ROOT),*shots(HERE),str(HERE/'sims')])}; print('>',script,*args,flush=True); subprocess.run([sys.executable,str(HERE/script),*args],check=True,env=e,cwd=CACHE)
from shortkit.paths import cache; CACHE=cache('duishi')
def stamp(k): # 脚本、参数或依赖改过，旧缓存就作废
    import hashlib; s=J['sims'][k]; h=hashlib.sha1(json.dumps([s['args'],s.get('env',{})],sort_keys=True).encode())
    for x in [s['script'],*s.get('deps',[])]: h.update((HERE/x).read_bytes())
    for n in s.get('needs',[]): h.update(stamp(n).encode())
    return h.hexdigest()
def sim(k,force=False):
    s=J['sims'][k]; st=CACHE/'stamps'/k; want=stamp(k)
    for n in s.get('needs',[]): sim(n)
    if (CACHE/s['makes']).exists() and not force and st.exists() and st.read_text()==want: return
    lk=CACHE/'stamps'/(k+'.lock'); lk.parent.mkdir(exist_ok=True)
    while True: # 几个进程同时要同一份数据时，只算一次
        try: fd=os.open(lk,os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.write(fd,f'{socket.gethostname()} {os.getpid()}'.encode()); os.close(fd); break
        except FileExistsError:
            if not alive(lk): lk.unlink(missing_ok=True); continue
            time.sleep(3)
    try:
        if not (st.exists() and st.read_text()==want and (CACHE/s['makes']).exists()) or force:
            t0=time.time(); run(s['script'],[x.format(cache=CACHE) for x in s['args']],s.get('env',{})); st.write_text(want); print(f'{k} 用时 {time.time()-t0:.0f} 秒',flush=True)
    finally: lk.unlink(missing_ok=True)
RG=tuple(float(x) for x in a.range.split('-')) if a.range else None
def inside(f): return RG is None or RG[0]<=(f+.5)/FPS<RG[1]
def where(module): return next((HERE/'shots').glob(f'*/{module}.py'),None)      # 镜头脚本按尺度分在 shots/ 的子目录里
def ready(q): return bool(q['module']) and where(q['module']) is not None
@functools.lru_cache(None)
def meta(module): # 读镜头脚本顶部的 LOOK（成像参数）和 SIMS（需要的模拟数据），不必导入整个脚本
    o={'LOOK':{},'SIMS':{}}; f=where(module)
    if f:
        for n in ast.parse(f.read_text(encoding='utf-8')).body:
            if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in o: o[n.targets[0].id]=ast.literal_eval(n.value)
    return o
for _q in F.shots: J['sims'].update(meta(_q['module'])['SIMS'])
def load(key):
    q=F.key[key]
    for k in meta(q['module'])['SIMS']: sim(k)
    return Runner(key)
class Runner: # 把全片时间换成镜头脚本自己的时钟再去拍
    def __init__(s,key):
        q=F.key[key]; f=Inner(F,key); s.key,s.t0,s.c=key,q['t0'],F.clocks[key]; s.S=importlib.import_module(q['module']).make(Ctx(f,W,H,FPS),f.key[key])
    def shoot(s,t): s.S.rate=s.c.rate(s.t0+t); return s.S.shoot(F.clock(s.key,t))
def keys(s): return [q['key'] for q in F.shots if ready(q)] if s=='all' else s.split(',')
def save(p,im): from shortkit import lumen; t=p.with_suffix('.tmp.exr'); lumen.write_exr(str(t),np.nan_to_num(im,nan=0.,posinf=6e4)); os.replace(t,p)
def alive(l): # 占位文件的主人还在不在：同一台机器查进程号，别的机器看时间
    try: h,pid=l.read_text().split()[:2]
    except Exception: return time.time()-l.stat().st_mtime<120 if l.exists() else False
    if h==socket.gethostname():
        try: os.kill(int(pid),0); return True
        except ProcessLookupError: return False
        except PermissionError: return True
    return time.time()-l.stat().st_mtime<a.stale*60
def claim(p):
    if p.exists() and not a.force: return False
    if a.part: return True
    l=p.with_suffix('.lock')
    if l.exists() and not alive(l): l.unlink(missing_ok=True)
    try: fd=os.open(l,os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.write(fd,f'{socket.gethostname()} {os.getpid()}'.encode()); os.close(fd); return True
    except FileExistsError: return False
def left(key,i=0,n=1): d=FR/key; return [f for f in F.frames(key,FPS) if f%n==i and inside(f) and (a.force or not (d/f'{f:06d}.exr').exists())]
def child(args,gpu=None): # 每个镜头单独开一个进程：显存用完即还，某一段崩溃也不连累后面
    gpu=a.gpu if gpu is None else gpu
    r=subprocess.run([sys.executable,str(HERE/'render.py'),*args]+sum([[k,str(v)] for k,v in (('--res',f'{W}x{H}'),('--fps',f'{FPS:g}'),('--gpu',gpu),('--part',a.part),('--out',a.out),('--stale',a.stale),('--range',a.range)) if v is not None],[])+(['--force'] if a.force else [])); return r.returncode
def missing(sel,part=(0,1)): return {k:len(left(k,*part)) for k in keys(sel) if left(k,*part)}
def frames(sel):
    if len(GPUS)>1: # 一个进程一次领一段；哪一段剩得最多就去帮哪一段，靠占位文件分帧。某一段连着出错三次就先放下，最后再报
        from concurrent.futures import ThreadPoolExecutor; import threading
        lock=threading.Lock(); busy={k:0 for k in keys(sel)}; bad=dict(busy); t0=time.time(); N=sum(missing(sel).values())
        def seat(g):
            while True:
                with lock:
                    m={k:n for k,n in missing(sel).items() if bad[k]<3}; q={k:n/(1+busy[k]) for k,n in m.items() if not busy[k] or n/(1+busy[k])>12}      # 快渲完的一段不再加人：光是装载就比剩下的几帧还久
                    if q: k=max(q,key=q.get); busy[k]+=1; print(f'{(time.time()-t0)/60:.0f} 分钟，还剩 {sum(missing(sel).values())}/{N} 帧，显卡 {g} 去渲 {k}',flush=True)
                if not q:
                    if not m: return
                    time.sleep(5); continue
                c=child(['--frames',k],g)
                with lock: busy[k]-=1; bad[k]+=c!=0
        with ThreadPoolExecutor(len(GPUS)) as ex: list(ex.map(seat,GPUS))
        if missing(sel): sys.exit('还缺这些帧：'+'，'.join(f'{k} {n} 帧' for k,n in missing(sel).items())+'。重跑同一条命令即可续渲')
        return
    i,n=map(int,a.part.split('/')) if a.part else (0,1); ks=[k for k in keys(sel)]
    if len(ks)>1:
        bad=[]
        for key in ks:
            if not left(key,i,n): continue
            for q in range(3):
                c=child(['--frames',key])
                if c==0: break
                print(f'{key} 进程异常退出（{c}），第 {q+1} 次',flush=True)
            else: bad.append(key)
        if bad: sys.exit('这些镜头没有渲完：'+'、'.join(bad))
        return
    key=ks[0]; d=FR/key; d.mkdir(parents=True,exist_ok=True); S=None; t0=time.time(); m=0; err=[]
    for f in left(key,i,n):
        p=d/f'{f:06d}.exr'
        if not claim(p): continue
        S=S or load(key)
        try: im=S.shoot((f+.5)/FPS-F.key[key]['t0'])
        except Exception: # 一帧出错只丢这一帧，其余照常渲完，最后再报
            import traceback; traceback.print_exc(); p.with_suffix('.lock').unlink(missing_ok=True); err.append(f); print(f'{key} 第 {f} 帧出错',flush=True)
            if len(err)>=20: break
            continue
        save(p,im); p.with_suffix('.lock').unlink(missing_ok=True); m+=1
        if m==1: t1=time.time()
        if m in (5,) or m%30==0: print(f'{key} 第 {f} 帧，已渲 {m}，稳定后 {(time.time()-t1)/(m-1):.2f} 秒/帧',flush=True)
    if m: print(f'{key} 完成 {m} 帧，用时 {time.time()-t0:.0f} 秒',flush=True)
    if err: sys.exit(f'{key} 有 {len(err)} 帧出错：'+'、'.join(map(str,err)))
def look(key,t): # t 为段内秒数；该段的成像参数：镜头脚本里的 LOOK={key: {...}}，或随时间变化的关键帧 [[秒, {...}], ...]
    g=meta(F.key[key]['module'])['LOOK'].get(key,{}); b={'ev':0.,'contrast':1.12,'sat':1.}
    if isinstance(g,dict): return {**b,**g}
    t=F.clock(key,t); ts=[x[0] for x in g]; ks=set(k for x in g for k in x[1]); return {**b,**{k:float(np.interp(t,ts,[x[1].get(k,b.get(k,0.)) for x in g])) for k in ks}}
def peek(items):
    if len({x.partition('@')[0] for x in items})>1:
        import queue; from concurrent.futures import ThreadPoolExecutor
        free=queue.Queue(); [free.put(g) for g in GPUS]
        def one(x):
            g=free.get()
            try: return child(['--peek',x],g)
            finally: free.put(g)
        with ThreadPoolExecutor(len(GPUS)) as ex: bad=[x for x,c in zip(items,ex.map(one,items)) if c]
        if bad: sys.exit('没有渲出：'+'、'.join(bad))
        return
    import cv2; from shortkit import grade
    P=OUT/'peek'; P.mkdir(parents=True,exist_ok=True); S=None
    for it in items:
        key,_,s=it.partition('@'); q=F.key[key]; S=S or load(key)
        for x in (s or '0').split('/'): t0=time.time(); im=S.shoot(float(x)); t1=time.time(); v=grade.grade(np.nan_to_num(im),**look(key,float(x))); f=P/f'{key}_{float(x):05.2f}.png'; cv2.imwrite(str(f),(v[...,::-1]*255+.5).astype('uint8')); print(f,f'{t1-t0:.1f} 秒','画面宽 %.3g 米'%F.width(q['t0']+float(x)),'分位 50/90/99/99.9',np.round(np.percentile(im,[50,90,99,99.9]),3),flush=True)
def checks(sel): # 每段取三张（前、中、后），另拼成一页九张的小样
    import cv2; Q=[F.key[k] for k in keys(sel)]; T={q['key']:[q['seconds']*x for x in (.22,.55,.88)] for q in Q}; err=None
    try: peek([k+'@'+'/'.join(f'{x:.2f}' for x in v) for k,v in T.items()])
    except SystemExit as e: err=e
    rows=[]
    for k,v in T.items():
        I=[cv2.imread(str(OUT/'peek'/f'{k}_{float(f"{x:.2f}"):05.2f}.png')) for x in v]; r=np.hstack([cv2.resize(x,(640,360),interpolation=cv2.INTER_AREA) if x is not None else np.zeros((360,640,3),np.uint8) for x in I]); cv2.putText(r,f"{F.key[k]['no']} {k}",(12,28),0,.8,(255,255,255),2,cv2.LINE_AA); rows.append(r)
    for i in range(0,len(rows),3): f=OUT/'peek'/f'sheet_{i//3+1:02d}.jpg'; cv2.imwrite(str(f),np.vstack(rows[i:i+3]),[1,92]); print(f,flush=True)
    if err: raise err
def blend(T,L,X):
    """把同一时刻的一到两层合成一幅：X=[(线性光画面, 成像参数), ...]。小尺度的画面固定在它的真实位置继续缩小，直到只剩几个像素才让位，中途绝不原地淡出。
    例外是 match=true 的衔接：两段画的是同一批物体、同一个位置和同一种光，换谁来画都一样"""
    from shortkit import lens
    im,g=X[0]
    if len(L)>1:
        q=F.key[L[1][0]]; a0,a1=L[1][1]; u=(T-a0)/(a1-a0); R=1.30/.45*F.width(a0)/F.width(T); v=float(np.clip((u-.6)/.4,0,1)) if q.get('match') else 0.; k=float(np.clip(u*1.4,0,1)); k=k*k*(3-2*k)
        im=lens.nest(im,X[1][0],R,seed=q['no'],gone=1-v*v*(3-2*v)); g={n:g[n]*(1-k)+X[1][1][n]*k for n in g}
    return im,g
def compose(f):
    """第 f 帧成片画面（0-1 RGB）。缺哪一段就用黑场占位。没有淡入淡出：最后一帧接得上第一帧"""
    from shortkit import grade
    T=(f+.5)/FPS; im,g=rewind(T) if F.key[F.layers(T)[0][0]].get('back') and not F.key[F.layers(T)[0][0]]['module'] else plate(f)
    return grade.grade(im,seed=f,**g)
def plate(f):
    """第 f 帧的线性光画面（已乘曝光）和成像参数"""
    from shortkit import grade
    T=(f+.5)/FPS; L=F.layers(T); X=[]
    for key,_ in L: p=FR/key/f'{f:06d}.exr'; lk=look(key,T-F.key[key]['t0']); X.append(((grade.load(str(p)) if p.exists() else np.zeros((H,W,3),np.float32))*2**lk['ev'],lk))
    im,g=blend(T,L,X); g=dict(g); g['ev']=0.; return im,g
def rewind(T,shutter=.6,step=.03):
    """收尾的极速放大：不另渲画面。把快门打开这段时间里经过的每个画面宽，都到前面拉远时的同一个宽度去取，叠在一起，就是真实的拖影。
    shutter：快门开多少格；step：最多隔多少个数量级取一张。相邻两张之间，再各自沿半径匀开"""
    import cv2; from shortkit import lens
    t0=F.turn; a,b=[np.log10(F.width(min(max(T+x*shutter/2/FPS,t0),F.seconds))) for x in (-1,1)]; d=a-b; n=int(np.clip(np.ceil(d/step),1,14)); im=0.; g={}
    for j in range(n):
        l=a-d*(j+.5)/n; f=min(int(np.ceil(F.when(10**l)*FPS-.5)),int(round(F.turn*FPS))-1); q,k=plate(f); z=F.width((f+.5)/FPS)/10**l      # 取刚好宽一点点的那一张，再放大到位，四边不会露空
        if z>1.0002: q=cv2.warpAffine(q,np.float32([[z,0,(1-z)*(W-1)/2],[0,z,(1-z)*(H-1)/2]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        e=10**(d/n); im=im+lens.zoomblur(q,e,max(2,int(np.ceil(np.log(e)*W/2/1.4))) if np.log(e)*W/2>=.35 else None)/n; g={x:g.get(x,0.)+v/n for x,v in k.items()}
    k=F.j['curve']['back'].get('dark')      # 反向进真空：画面宽从 k[1] 缩到 k[0] 之间把光收走，正好在配乐收声的那一刻全暗
    if k: x=float(np.clip((((a+b)/2-np.log10(k[0]))/np.log10(k[1]/k[0])),0,1)); im=im*(x*x*(3-2*x))
    d=F.j['curve']['back'].get('dive')      # 从夜里的海面扎进荧光照亮的水里只有三帧，按 [画面宽, 倍数] 压住曝光，让水在八九帧里慢慢亮起来
    if d: from scipy.interpolate import PchipInterpolator; x,y=np.array(d).T; im=im*float(PchipInterpolator(np.log10(x),y)(np.clip((a+b)/2,np.log10(x[0]),np.log10(x[-1]))))
    return im.astype(np.float32),g
def ffmpeg(): # 系统里没有 ffmpeg 时，用 imageio-ffmpeg 自带的那一份
    import shutil
    if shutil.which('ffmpeg'): return 'ffmpeg'
    try: import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError: sys.exit('找不到 ffmpeg：请安装它，或运行 python -m pip install imageio-ffmpeg')
X265=['-c:v','libx265','-tag:v','hvc1','-pix_fmt','yuv420p10le','-crf',a.crf,'-preset','medium','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']
def piece(p,fs):
    """合成并压一小段：每个进程自己管自己的编码器，核多就同时压更多段。返回缩小的绿色通道，留给突变扫描"""
    q=p.with_suffix('.npy')
    if p.exists() and q.exists(): return np.load(q)
    import cv2; cv2.setNumThreads(1); t=p.with_suffix('.tmp.mp4'); small=[]; h,w=H//8*8,W//8*8
    c=subprocess.Popen([ffmpeg(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-r',f'{FPS:g}','-i','-',*X265,'-x265-params','log-level=error:pools=4:frame-threads=2',str(t)],stdin=subprocess.PIPE)
    for f in fs: v=(compose(f)*65535+.5).astype('<u2'); c.stdin.write(v.tobytes()); small.append((v[:h,:w,1].reshape(h//8,8,w//8,8).mean((1,3))/65535).astype(np.float32))
    c.stdin.close()
    if c.wait(): raise RuntimeError(f'{p.name} 没有压成')
    small=np.array(small); np.save(q,small); os.replace(t,p); return small
def assemble(secs=5.):
    """每 5 秒切一小段，几段同时合成、同时压，最后原样接起来。压好的小段留着，断了重跑只补没压完的；画面或代码改过，旧的小段作废"""
    import hashlib; from concurrent.futures import ProcessPoolExecutor, as_completed; from multiprocessing import get_context
    fs=[f for f in range(int(round(F.seconds*FPS))) if inside(f)]; mp=OUT/f"{a.name}_{W}x{H}_{FPS:g}fps{'_'+a.range+'s' if a.range else ''}.mp4"; aud=[OUT/x for x in ('score.wav','sfx.wav') if (OUT/x).exists() and RG is None]
    m=missing('all')
    if m: print('注意：缺这些帧，用黑场占位：'+'，'.join(f'{k} {n}' for k,n in m.items()),flush=True)
    T={f:(FR/k/f'{f:06d}.exr') for f in range(int(round(F.seconds*FPS))) for k,_ in F.layers((f+.5)/FPS)}; age={f:(p.stat().st_mtime_ns if p.exists() else 0) for f,p in T.items()}; code=b''.join(x.read_bytes() for x in (Path(__file__),HERE/'film.json',ROOT/'shortkit/grade.py',ROOT/'shortkit/lens.py',ROOT/'shortkit/stage.py'))+repr((a.crf,[meta(q['module'])['LOOK'] for q in F.shots])).encode()
    n=max(int(round(secs*FPS)),1); D=OUT/'pieces'/mp.stem; D.mkdir(parents=True,exist_ok=True); P=[]
    for i in range(0,len(fs),n):
        q=fs[i:i+n]; back=any((f+.5)/FPS>=F.turn for f in q); h=hashlib.sha1(code+repr([age[f] for f in (age if back else q)]).encode()).hexdigest()[:12]; P.append((D/f'{q[0]:06d}_{h}.mp4',q))
    keep={p.stem for p,_ in P}; [x.unlink() for x in D.iterdir() if x.name.split('.')[0] not in keep]      # 只清掉自己以前压的、已经作废的小段
    J_=max(1,min(a.jobs or 999,CORES//2,int(memory()//3),len(P))); t0=time.time(); S={}; print(f'{len(P)} 小段，已有 {sum(p.exists() for p,_ in P)} 段，同时压 {J_} 段',flush=True)
    for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[v]='1'
    with ProcessPoolExecutor(J_,mp_context=get_context('spawn'),initializer=_argv,initargs=(sys.argv,)) as ex:
        R={ex.submit(piece,p,q):p for p,q in P}
        for i,r in enumerate(as_completed(R)): S[R[r]]=r.result(); print(f'合成 {i+1}/{len(P)} 段  {time.time()-t0:.0f} 秒',flush=True)
    l=D/'list.txt'; l.write_text(''.join(f"file '{p.name}'\n" for p,_ in P)); cmd=[ffmpeg(),'-y','-loglevel','error','-f','concat','-safe','0','-i',str(l)]
    for x in aud: cmd+=['-i',str(x)]
    if aud: cmd+=['-filter_complex',''.join(f'[{i+1}:a]' for i in range(len(aud)))+f'amix=inputs={len(aud)}:normalize=0[a]','-map','0:v','-map','[a]','-c:a','aac','-b:a','320k']
    subprocess.run(cmd+['-c:v','copy','-tag:v','hvc1','-movflags','+faststart',str(mp)],check=True); print('完成',mp,'音轨',[x.name for x in aud] or '无')
    scan(np.concatenate([S[p] for p,_ in P]),mp.with_suffix('.csv'),fs)
def _argv(v): sys.argv=v
def scan(S,out,fs): # 逐帧量亮度和相邻帧差，挑出突然的一跳：可能是闪烁、断帧或没接好的交接
    m=np.array([x.mean() for x in S]); d=np.r_[0,[np.abs(b-a).mean() for a,b in zip(S,S[1:])]]; q=np.array([np.median(np.r_[d[max(i-4,1):i],d[i+1:i+5]]) if i else 0 for i in range(len(d))]); r=d/(q+.0015)
    L=[''.join(k if not j else '|'+k for j,(k,_) in enumerate(F.layers((i+.5)/FPS))) for i in fs]
    out.write_text('帧,秒,镜头,平均亮度,与上一帧之差,相对前后的倍数\n'+'\n'.join(f'{fs[i]},{(fs[i]+.5)/FPS:.2f},{L[i]},{m[i]:.4f},{d[i]:.4f},{r[i]:.1f}' for i in range(len(S))),encoding='utf-8-sig'); I=[i for i in np.argsort(-r) if r[i]>2.5 and d[i]>.008][:40]
    print('突变最大的帧（对照画面看是不是有意的切换）：' if I else '没有发现突变的帧'); [print(f'  第 {fs[i]} 帧 {(fs[i]+.5)/FPS:.2f} 秒 {L[i]} 亮度 {m[i]:.3f} 帧差 {d[i]:.3f}，是前后的 {r[i]:.1f} 倍') for i in sorted(I)]; print('这里只看整幅画面，局部的东西一帧之内出现或消失看不出来。另跑：python films/duishi/tools/scan_pops.py',out.with_suffix('.mp4'))
def still(i):
    s=J['stills'][i]; exr=OUT/f'{i}_{W}x{H}.exr'; png=exr.with_suffix('.png'); OUT.mkdir(exist_ok=True)
    if png.exists() and not a.force: return print('已有',png.name)
    for k in s['needs']: sim(k)
    run(s['script'],[x.format(out=exr,w=W,h=H,spp=a.samples or s.get('spp',64),cache=CACHE) for x in s['args']],dict(s['env']))
    import cv2; from shortkit import grade
    v=grade.grade(grade.load(str(exr)),**s['grade']); cv2.imwrite(str(png),(v[...,::-1]*255+.5).astype('uint8')); print('完成',png)
if __name__=='__main__':
    if a.adopt:
        for k in a.adopt.split(','): (CACHE/'stamps').mkdir(exist_ok=True); ok=(CACHE/J['sims'][k]['makes']).exists(); print('认领' if ok else '没有这份缓存，稍后重算',k); ok and (CACHE/'stamps'/k).write_text(stamp(k))
    if a.prepare: [sim(k) for k in J['sims']]
    if a.still: [still(i) for i in a.still]
    if a.peek: peek(a.peek)
    if a.checks: checks(a.checks)
    if a.frames: frames(a.frames)
    if a.assemble: assemble()
    if a.list or not (a.prepare or a.adopt or a.still or a.peek or a.checks or a.frames or a.assemble):
        for q in F.shots: r=F.frames(q['key'],FPS); print(f"{q['no']:>2} {int(q['t0']//60)}:{q['t0']%60:04.1f} +{q['seconds']:<5.2f} {q['key']:<15}{'●' if ready(q) else '合' if q.get('back') else '○'} {q['name']}  {q['width_m'][0]:.0e}→{q['width_m'][1]:.0e} 米  "+(f'帧 {r.start}-{r.stop-1}' if len(r) else f"帧 {round(q['t0']*FPS)}-{round(q['t1']*FPS)-1}，由前面的画面合成"))
        print(f"共 {F.seconds} 秒，{int(F.seconds*FPS)} 帧；● 要渲染，合 由前面的画面合成，○ 未搭建")
