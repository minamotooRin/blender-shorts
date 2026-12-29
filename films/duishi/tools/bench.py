#!/usr/bin/env python3
"""在本机上测速：每段各渲几帧，分清装载、第一帧（含编译）和稳定以后每帧多少秒，再按全片帧数推出总用时。只读缓存，不写层帧，不碰正在用的输出目录。
  python films/duishi/tools/bench.py --gpu auto                                   各段在 1080p30 下测一遍
  python films/duishi/tools/bench.py --gpu 0,1,2,3 --res 3840x2160 --fps 120      换一种规格
  python films/duishi/tools/bench.py --gpu auto --keep /tmp/a                     把测到的画面也留下，改代码前后各跑一次
  python films/duishi/tools/bench.py --diff /tmp/a /tmp/b                         逐像素比两次的画面
  python films/duishi/tools/bench.py --curve 8,12,16,20                           进程数与总速度：按全片的比例派活，装载好以后一起渲一会儿，量每分钟能渲多少
  python films/duishi/tools/bench.py --sweep 40 --res 480x270 --fps 60 --keep /tmp/a   每段从第一帧到最后一帧密密地抽 40 帧，头尾加密，奇数帧偶数帧都有。查只在某一小截里才出的错；两份代码各跑一次再 --diff，就是全片的新旧对比
  python films/duishi/tools/bench.py --prof --keys skin,eye --gpu 0               一格的时间花在哪些函数、哪些显卡程序上
每段另记处理器用时、显存、内存，看得出瓶颈在处理器还是显卡。缺缓存的段跳过，不会去重算。"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__)
ap.add_argument('--gpu',default='auto'); ap.add_argument('--res',default='1920x1080'); ap.add_argument('--fps',type=float,default=30.); ap.add_argument('--keys',default='all'); ap.add_argument('--n',type=int,default=3,help='稳定以后量几帧'); ap.add_argument('--keep'); ap.add_argument('--sweep',type=int,default=0); ap.add_argument('--diff',nargs=2); ap.add_argument('--repo',default=str(Path(__file__).resolve().parents[3]),help='测哪一份代码'); ap.add_argument('--out'); ap.add_argument('--one'); ap.add_argument('--curve'); ap.add_argument('--secs',type=float,default=25.); ap.add_argument('--gate'); ap.add_argument('--prof',action='store_true'); ap.add_argument('--limit',type=float,default=240.,help='一段最多测多少秒')
a=ap.parse_args(); DS=Path(a.repo)/'films/duishi'
def one():
    if a.prof: import taichi as ti; init=ti.init; ti.init=lambda *x,**k:init(*x,**{**k,'kernel_profiler':True})
    import resource, threading; sys.argv=['render.py','--gpu',a.gpu,'--res',a.res,'--fps',f'{a.fps:g}','--list']; sys.path.insert(0,str(DS)); t=time.time(); out=sys.stdout; sys.stdout=open(os.devnull,'w'); import render as r, numpy as np; sys.stdout=out
    def sim(k,force=False):
        for n in r.J['sims'][k].get('needs',[]): sim(n)
        if not (r.CACHE/r.J['sims'][k]['makes']).exists(): raise FileNotFoundError(f'没有缓存 {k}')
    r.sim=sim; q=r.F.key[a.one]; t1=time.time(); S=r.load(a.one); t2=time.time(); fr=r.F.frames(a.one,a.fps); L=q['seconds']; X=[L*x for x in np.linspace(.12,.9,a.n)]; o=[]; P=[]
    if a.sweep: sweep(r,S,q,fr); return
    S.shoot(X[0]+1/a.fps); t3=time.time()
    if a.gate: # 等所有进程都装载好，再一起渲 secs 秒
        g=Path(a.gate); [S.shoot(x) for x in X]; (g/f'{os.getpid()}.ready').touch(); i=0
        while not (g/'go').exists(): time.sleep(.05)
        t=time.time(); c=time.process_time()
        while time.time()-t<a.secs: S.shoot(L*(.06+.88*((i*.618)%1))); i+=1
        print('BENCH '+json.dumps(dict(key=a.one,n=i,secs=time.time()-t,cpu=time.process_time()-c)),flush=True); return
    if a.prof: profile(S,X); return
    for x in X: S.shoot(x-1/a.fps); c=time.process_time(); t=time.time(); im=S.shoot(x); o.append(time.time()-t); P.append(time.process_time()-c); a.keep and (Path(a.keep).mkdir(parents=True,exist_ok=True),np.save(Path(a.keep)/f'{a.one}_{x/L:.2f}.npy',np.asarray(im,np.float16)))
    from shortkit import lumen; p=Path('/tmp')/f'bench_{os.getpid()}.exr'; w=[]
    for _ in range(2): t=time.time(); lumen.write_exr(str(p),np.nan_to_num(im)); w.append(time.time()-t)
    z=p.stat().st_size; p.unlink(); v=0
    try: v=max([int(l.split(',')[1]) for l in subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.splitlines() if l.split(',')[0].strip()==str(os.getpid())]+[0])
    except Exception: pass
    print('BENCH '+json.dumps(dict(key=a.one,load=t2-t1,first=t3-t2,frame=sum(o)/len(o),worst=max(o),cpu=sum(P)/len(P),write=min(w),mb=z/1e6,vram=v,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,frames=len(fr))),flush=True)
def sweep(r,S,q,fr): # 与正式渲染取同样的时刻；一帧出错不影响下一帧
    import numpy as np; n=len(fr); I=sorted({min(max(int(x),0),n-1) for x in np.concatenate([np.linspace(0,n-1,a.sweep)+np.arange(a.sweep)%2,[0,1,2,n-3,n-2,n-1],n*np.array([.01,.02,.03,.045,.06,.08,.92,.94,.955,.97,.98,.99])])}); bad=[]; dark=[]; t=time.time(); d=Path(a.keep) if a.keep else None; d and d.mkdir(parents=True,exist_ok=True)
    for i in I:
        try: im=np.asarray(S.shoot((fr[i]+.5)/a.fps-q['t0']),np.float32)
        except Exception as e: bad.append((fr[i],f'{type(e).__name__}: {e}'[:160])); continue
        if not np.isfinite(im).all(): dark.append((fr[i],int((~np.isfinite(im)).sum())))
        if d: np.save(d/f'{a.one}_{fr[i]:05d}.npy',im.astype(np.float16))
    print('BENCH '+json.dumps(dict(key=a.one,n=len(I),bad=bad,nan=dark,secs=time.time()-t)),flush=True)
def profile(S,X):
    import cProfile, pstats, taichi as ti; ti.profiler.clear_kernel_profiler_info(); p=cProfile.Profile(); p.enable(); t=time.time(); [S.shoot(x) for x in X]; t=(time.time()-t)/len(X); p.disable(); st=pstats.Stats(p).stats; n=len(X); o=[f'== {a.one} {a.res}：每帧 {t:.2f} 秒，显卡程序 {ti.profiler.get_kernel_profiler_total_time()/n:.2f} 秒']
    try: R=ti.profiler.get_kernel_profiler_records() if hasattr(ti.profiler,'get_kernel_profiler_records') else __import__('taichi').lang.impl.get_runtime().prog.get_kernel_profiler_records(); A={}; [A.__setitem__(r.name,A.get(r.name,0)+r.kernel_time) for r in R]; o+=[f'   显卡 {v/n/1e3:6.3f} 秒 {k[:70]}' for k,v in sorted(A.items(),key=lambda q:-q[1])[:8]]
    except Exception as e: o.append(f'   （没有显卡明细：{e}）')
    o+=[f'   函数 {q[2]/n:6.3f}/{q[3]/n:.3f} 秒 {os.path.basename(k[0])}:{k[1]} {k[2][:44]} ×{q[1]/n:.0f}' for k,q in sorted(st.items(),key=lambda q:-q[1][2])[:14]]; print('BENCH '+json.dumps('\n'.join(o)),flush=True)
def curve(): # 先把每段占全片多少活算出来，按比例分给 N 个进程；一起渲同样久，看渲完的活抵得上单进程多少秒
    import tempfile; sys.argv=['render.py','--gpu','cpu','--res',a.res,'--fps',f'{a.fps:g}','--list']; sys.path.insert(0,str(DS)); out=sys.stdout; sys.stdout=open(os.devnull,'w'); import render as r; sys.stdout=out; C=json.loads((DS/'cost.json').read_text(encoding='utf-8')); G=[l.split(',')[0] for l in subprocess.run(['nvidia-smi','--query-gpu=index','--format=csv,noheader'],capture_output=True,text=True).stdout.split()] if a.gpu=='auto' else sorted(set(a.gpu.split(','))); ref={k:len(r.F.frames(k,a.fps))*C['seconds'][k] for k in r.keys('all')}; tot=sum(ref.values()); base={}
    print(f'进程数与总速度，{a.res}：{len(G)} 块显卡，{r.CORES} 核',flush=True)
    for N in map(int,a.curve.split(',')):
        c={k:0 for k in ref}; seats=[]
        for i in range(N): g=G[i%len(G)]; k=max((k for k in ref if not(k in C['solo'] and (k,g) in {(x,y) for x,y in seats if x in C['solo']}|{(k,y) for x,y in seats if x in C['solo']})),key=lambda k:ref[k]/(1+c[k])/(1 if c[k]==0 else 1.)); c[k]+=1; seats.append((k,g))
        with tempfile.TemporaryDirectory() as d:
            env={**os.environ,**{v:str(max(r.CORES//N,2)) for v in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','OPENCV_FOR_THREADS_NUM')}}; P=[subprocess.Popen([sys.executable,__file__,'--one',k,'--gpu',g,'--res',a.res,'--fps',f'{a.fps:g}','--n','1','--secs',str(a.secs),'--gate',d,'--repo',a.repo],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env) for k,g in seats]; t=time.time()
            while sum(1 for _ in Path(d).glob('*.ready'))<sum(p.poll() is None for p in P) and time.time()-t<a.limit: time.sleep(.3)
            (Path(d)/'go').touch(); U=[l0 for t0 in range(2) if not time.sleep(a.secs/3) for l0 in [subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()]] if a.gpu!='cpu' else []; O=[p.communicate() for p in P]
        R=[json.loads(l[6:]) for o,_ in O for l in o.splitlines() if l.startswith('BENCH ')]; bad=len(P)-len(R); T={}
        for x in R: T.setdefault(x['key'],[]).append(x['secs']/x['n'])
        v={k:sum(q)/len(q) for k,q in T.items()}; slow=sum(ref[k]*v[k]/C['seconds'][k] for k in v)/sum(ref[k] for k in v); h=tot*slow/N/3600; util=sum(float(u) for q in U for u in q)/max(sum(len(q) for q in U),1)
        print(f'{N:3d} 个进程：全片约 {h*60:6.1f} 分钟，用掉 {sum(x["cpu"]/x["secs"] for x in R):.1f} 核，显卡 {util:.0f}%'+(f'，{bad} 个没起来（'+'；'.join(f"{k}：{(e.strip().splitlines() or ['?'])[-1][:90]}" for (k,_),(o,e) in zip(seats,O) if 'BENCH ' not in o)+'）' if bad else '')+'　'+' '.join(f'{k} {v[k]:.2f}' for k in sorted(v,key=lambda k:-ref[k])),flush=True)
def diff(x,y):
    import numpy as np; sys.path.insert(0,str(Path(__file__).resolve().parents[3])); from shortkit import grade
    print(f"{'画面':26s}{'线性相对差 平均':>14s}{'最大':>10s}   成像后（10 比特的级）平均   99.99%    最大")
    bad=0
    for p in sorted(Path(x).glob('*.npy')):
        q=Path(y)/p.name
        if not q.exists(): print(p.stem,'只有一边有'); continue
        u,v=[np.nan_to_num(np.load(z).astype(np.float32),posinf=6e4) for z in (p,q)]; d=np.abs(u-v)/(np.abs(u)+max(float(np.abs(u).mean()),1e-3)); e=np.abs(grade.grade(u,grain=0.)-grade.grade(v,grain=0.)).max(-1)*1023; k=float(np.percentile(e,99.99)); bad+=k>1.; print(f'{p.stem:26s}{d.mean():14.1e}{d.max():10.1e}{e.mean():16.3f}{k:12.2f}{e.max():10.2f}{"   ←" if k>1 else ""}')
    print('99.99% 的像素相差超过一级的画面：',bad)
def main():
    import queue; from concurrent.futures import ThreadPoolExecutor; sys.argv=['render.py','--gpu',a.gpu,'--res',a.res,'--fps',f'{a.fps:g}','--list']; sys.path.insert(0,str(DS)); out=sys.stdout; sys.stdout=open(os.devnull,'w'); import render as r; sys.stdout=out; G=r.GPUS; K=[k for k in r.keys(a.keys)]; free=queue.Queue(); [free.put(g) for g in G]; R=[]; t0=time.time()
    print(f'{len(K)} 段，{a.res} {a.fps:g} 帧，同时 {len(G)} 个进程：{",".join(map(str,G))}；处理器 {r.CORES} 核',flush=True)
    def run(k):
        g=free.get()
        try:
            o=subprocess.run([sys.executable,__file__,'--one',k,'--gpu',str(g),'--res',a.res,'--fps',f'{a.fps:g}','--n',str(a.n),'--repo',a.repo]+(['--keep',a.keep] if a.keep else [])+(['--prof'] if a.prof else [])+(['--sweep',str(a.sweep)] if a.sweep else []),capture_output=True,text=True,timeout=a.limit); l=[x for x in o.stdout.splitlines() if x.startswith('BENCH ')]
            if l and a.sweep: d=json.loads(l[0][6:]); R.append(d); print(f"{k:12s} 查了 {d['n']} 帧，出错 {len(d['bad'])}，有坏点的 {len(d['nan'])}，{d['secs']:.0f} 秒"+(f"   ← 第 {'、'.join(str(x[0]) for x in d['bad'])} 帧：{d['bad'][0][1]}" if d['bad'] else '')+(f"   ← 坏点 {d['nan'][:6]}" if d['nan'] else ''),flush=True)
            elif l and a.prof: print(json.loads(l[0][6:]),flush=True)
            elif l: d=json.loads(l[0][6:]); R.append(d); print(f"{k:12s} 装载 {d['load']:5.1f} 首帧 {d['first']:5.1f} 稳定 {d['frame']:6.2f} 秒/帧（最慢 {d['worst']:.2f}，处理器 {d['cpu']:.2f}）写盘 {d['write']:.2f} 秒 {d['mb']:.1f} MB 显存 {d['vram']} 内存 {d['rss']:.0f} MB",flush=True)
            else: print(f'{k:12s} 没测成：',(o.stderr.strip().splitlines() or ['?'])[-1][:200],flush=True)
        except subprocess.TimeoutExpired: print(f'{k:12s} 超过 {a.limit:.0f} 秒，放弃',flush=True)
        finally: free.put(g)
    with ThreadPoolExecutor(len(G)) as ex: list(ex.map(run,K))
    if a.sweep: print(f"扫了 {len(R)}/{len(K)} 段 {sum(d['n'] for d in R)} 帧；出错的帧 {sum(len(d['bad']) for d in R)}，有坏点的帧 {sum(len(d['nan']) for d in R)}；没扫成的段：{'、'.join(k for k in K if k not in {d['key'] for d in R}) or '没有'}；用了 {time.time()-t0:.0f} 秒")
    if a.prof or a.sweep: return
    s=sum((d['frame']+d['write'])*d['frames'] for d in R); n=sum(d['frames'] for d in R); print(f"测到 {len(R)} 段，共 {n} 帧；单进程要 {s/3600:.1f} 小时，{len(G)} 个进程同时渲约 {s/3600/len(G):.2f} 小时；层帧共约 {sum(d['mb']*d['frames'] for d in R)/1e3:.0f} GB；本次测速用了 {time.time()-t0:.0f} 秒")
    if a.out: Path(a.out).write_text(json.dumps(dict(res=a.res,fps=a.fps,procs=len(G),cores=r.CORES,shots=R),ensure_ascii=False,indent=1),encoding='utf-8')
if __name__=='__main__': diff(*a.diff) if a.diff else one() if a.one else curve() if a.curve else main()
