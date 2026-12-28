#!/usr/bin/env python3
"""在本机上测速：每段各渲几帧，分清装载、第一帧（含编译）和稳定以后每帧多少秒，再按全片帧数推出总用时。只读缓存，不写层帧，不碰正在用的输出目录。
  python films/duishi/tools/bench.py --gpu auto                                   各段在 1080p30 下测一遍
  python films/duishi/tools/bench.py --gpu 0,1,2,3 --res 3840x2160 --fps 120      换一种规格
  python films/duishi/tools/bench.py --gpu auto --keep /tmp/a                     把测到的画面也留下，改代码前后各跑一次
  python films/duishi/tools/bench.py --diff /tmp/a /tmp/b                         逐像素比两次的画面
每段另记处理器用时、显存、内存，看得出瓶颈在处理器还是显卡。缺缓存的段跳过，不会去重算。"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__)
ap.add_argument('--gpu',default='auto'); ap.add_argument('--res',default='1920x1080'); ap.add_argument('--fps',type=float,default=30.); ap.add_argument('--keys',default='all'); ap.add_argument('--n',type=int,default=3,help='稳定以后量几帧'); ap.add_argument('--keep'); ap.add_argument('--diff',nargs=2); ap.add_argument('--repo',default=str(Path(__file__).resolve().parents[3]),help='测哪一份代码'); ap.add_argument('--out'); ap.add_argument('--one'); ap.add_argument('--limit',type=float,default=240.,help='一段最多测多少秒')
a=ap.parse_args(); DS=Path(a.repo)/'films/duishi'
def one():
    import resource, threading; sys.argv=['render.py','--gpu',a.gpu,'--res',a.res,'--fps',f'{a.fps:g}','--list']; sys.path.insert(0,str(DS)); t=time.time(); out=sys.stdout; sys.stdout=open(os.devnull,'w'); import render as r, numpy as np; sys.stdout=out
    def sim(k,force=False):
        for n in r.J['sims'][k].get('needs',[]): sim(n)
        if not (r.CACHE/r.J['sims'][k]['makes']).exists(): raise FileNotFoundError(f'没有缓存 {k}')
    r.sim=sim; q=r.F.key[a.one]; t1=time.time(); S=r.load(a.one); t2=time.time(); fr=r.F.frames(a.one,a.fps); L=q['seconds']; X=[L*x for x in np.linspace(.12,.9,a.n)]; o=[]; P=[]
    S.shoot(X[0]+1/a.fps); t3=time.time()
    for x in X: S.shoot(x-1/a.fps); c=time.process_time(); t=time.time(); im=S.shoot(x); o.append(time.time()-t); P.append(time.process_time()-c); a.keep and (Path(a.keep).mkdir(parents=True,exist_ok=True),np.save(Path(a.keep)/f'{a.one}_{x/L:.2f}.npy',np.asarray(im,np.float16)))
    from shortkit import lumen; p=Path('/tmp')/f'bench_{os.getpid()}.exr'; w=[]
    for _ in range(2): t=time.time(); lumen.write_exr(str(p),np.nan_to_num(im)); w.append(time.time()-t)
    z=p.stat().st_size; p.unlink(); v=0
    try: v=max([int(l.split(',')[1]) for l in subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.splitlines() if l.split(',')[0].strip()==str(os.getpid())]+[0])
    except Exception: pass
    print('BENCH '+json.dumps(dict(key=a.one,load=t2-t1,first=t3-t2,frame=sum(o)/len(o),worst=max(o),cpu=sum(P)/len(P),write=min(w),mb=z/1e6,vram=v,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,frames=len(fr))),flush=True)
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
            o=subprocess.run([sys.executable,__file__,'--one',k,'--gpu',str(g),'--res',a.res,'--fps',f'{a.fps:g}','--n',str(a.n),'--repo',a.repo]+(['--keep',a.keep] if a.keep else []),capture_output=True,text=True,timeout=a.limit); l=[x for x in o.stdout.splitlines() if x.startswith('BENCH ')]
            if l: d=json.loads(l[0][6:]); R.append(d); print(f"{k:12s} 装载 {d['load']:5.1f} 首帧 {d['first']:5.1f} 稳定 {d['frame']:6.2f} 秒/帧（最慢 {d['worst']:.2f}，处理器 {d['cpu']:.2f}）写盘 {d['write']:.2f} 秒 {d['mb']:.1f} MB 显存 {d['vram']} 内存 {d['rss']:.0f} MB",flush=True)
            else: print(f'{k:12s} 没测成：',(o.stderr.strip().splitlines() or ['?'])[-1][:200],flush=True)
        except subprocess.TimeoutExpired: print(f'{k:12s} 超过 {a.limit:.0f} 秒，放弃',flush=True)
        finally: free.put(g)
    with ThreadPoolExecutor(len(G)) as ex: list(ex.map(run,K))
    s=sum((d['frame']+d['write'])*d['frames'] for d in R); n=sum(d['frames'] for d in R); print(f"测到 {len(R)} 段，共 {n} 帧；单进程要 {s/3600:.1f} 小时，{len(G)} 个进程同时渲约 {s/3600/len(G):.2f} 小时；层帧共约 {sum(d['mb']*d['frames'] for d in R)/1e3:.0f} GB；本次测速用了 {time.time()-t0:.0f} 秒")
    if a.out: Path(a.out).write_text(json.dumps(dict(res=a.res,fps=a.fps,procs=len(G),cores=r.CORES,shots=R),ensure_ascii=False,indent=1),encoding='utf-8')
if __name__=='__main__': diff(*a.diff) if a.diff else one() if a.one else main()
