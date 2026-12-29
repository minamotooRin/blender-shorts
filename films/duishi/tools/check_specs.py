#!/usr/bin/env python3
"""换一种画幅、帧率，同一时刻的画面还是不是同一张。每段取三个时刻，拿基准规格和另一种规格各渲一张，缩到一样大再比；另查两件事：同一时刻先后渲两次、中间隔着别的时刻，结果要一样（各帧才能分给任意多个进程，帧率才能随便改）；快门开得一样久时，帧率不影响画面。
  python films/duishi/tools/check_specs.py --gpu auto                                        1080p 对 4K，全部镜头
  python films/duishi/tools/check_specs.py --gpu auto --fps 30,120                           连帧率也换：快门短了，拖影随之变短，明暗应当不变
  python films/duishi/tools/check_specs.py --gpu auto --to 2560x1080 --keys earth,web        宽银幕；画幅比例不同时只比中间共有的一块
  python films/duishi/tools/check_specs.py --gpu cpu --base 480x270 --to 960x540 --shots /tmp/看     没有显卡时用小画幅，并把两边的图并排存下来
只读缓存，不写层帧。亮度差超过 3%，或缩小、略微模糊以后平均相差超过 6 级（10 比特）的，标 ← 供人看图判断。"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__)
ap.add_argument('--gpu',default='auto'); ap.add_argument('--base',default='1920x1080'); ap.add_argument('--to',default='3840x2160'); ap.add_argument('--keys',default='all'); ap.add_argument('--at',default='.1,.5,.9'); ap.add_argument('--fps',default='30,30',help='两边各是多少帧'); ap.add_argument('--shots',help='把两边的画面并排存到这里'); ap.add_argument('--one'); ap.add_argument('--limit',type=float,default=400.)
a=ap.parse_args(); DS=Path(__file__).resolve().parents[1]
def load(res):
    sys.argv=['render.py','--gpu',a.gpu,'--res',res,'--fps',a.fps.split(',')[0],'--list']; sys.path.insert(0,str(DS)); out=sys.stdout; sys.stdout=open(os.devnull,'w'); import render as r; sys.stdout=out
    def sim(k,force=False):
        for n in r.J['sims'][k].get('needs',[]): sim(n)
        if not (r.CACHE/r.J['sims'][k]['makes']).exists(): raise FileNotFoundError(f'没有缓存 {k}')
    r.sim=sim; return r
def shoot(res,out): # 一种画幅一个进程：Taichi 一次只能开一套画布
    import numpy as np; r=load(res); q=r.F.key[a.one]; S=r.load(a.one); L=q['seconds']; o={}; X=[L*float(x) for x in a.at.split(',')]
    for i,x in enumerate(X): o[f'i{i}']=np.asarray(S.shoot(x),np.float32)
    o['again']=np.asarray(S.shoot(X[0]),np.float32); np.savez(out,**o)
def fit(im,hw): # 按面积缩小；比例不同时各取中间共有的一块（画面宽是同一个尺度，所以按宽对齐）
    import cv2; h,w=hw; H=int(round(im.shape[0]*w/im.shape[1])); im=cv2.resize(im,(w,H),interpolation=cv2.INTER_AREA); c=(H-h)//2; return im[c:c+h] if H>=h else im
def one():
    import tempfile, numpy as np, cv2
    with tempfile.TemporaryDirectory() as d:
        P=[subprocess.run([sys.executable,__file__,'--one',a.one,'--gpu',a.gpu,'--base',res,'--at',a.at,'--fps',a.fps.split(',')[i],'--shots',f'{d}/{i}.npz','--to','-'],capture_output=True,text=True) for i,res in enumerate((a.base,a.to))]
        for p in P:
            if p.returncode: print('SPEC '+json.dumps(dict(key=a.one,error=(p.stderr.strip().splitlines() or ['?'])[-1][:160]),ensure_ascii=False)); return
        A,B=[np.load(f'{d}/{i}.npz') for i in (0,1)]; sys.path.insert(0,str(DS.parents[1])); from shortkit import grade; o=[]; G=lambda x:grade.grade(np.nan_to_num(x,posinf=6e4),grain=0.)
        for i in range(len(a.at.split(','))):
            u,v=A[f'i{i}'],B[f'i{i}']; w=min(u.shape[1],v.shape[1]); h=min(int(round(x.shape[0]*w/x.shape[1])) for x in (u,v)); gu,gv=[fit(G(x),(h,w)) for x in (u,v)]; lu,lv=[float(fit(np.minimum(x,50),(h,w)).mean())+2e-3 for x in (u,v)]; s=1.2*w/960; e=np.abs(cv2.GaussianBlur(gu,(0,0),s)-cv2.GaussianBlur(gv,(0,0),s))*1023; o.append((lv/lu-1,float(e.mean()),float(np.percentile(e,99.9))))
            if a.shots: Path(a.shots).mkdir(parents=True,exist_ok=True); cv2.imwrite(str(Path(a.shots)/f'{a.one}_{i}.png'),(np.concatenate([gu,gv],1)[...,::-1]*255+.5).astype(np.uint8))
        r=[float(np.abs(G(X['again'])-G(X['i0'])).max()*1023) for X in (A,B)]; print('SPEC '+json.dumps(dict(key=a.one,rows=o,again=r)))
def main():
    import queue; from concurrent.futures import ThreadPoolExecutor; r=load(a.base); K=r.keys(a.keys); free=queue.Queue(); [free.put(g) for g in r.GPUS]; bad=[]; miss=[]; t=time.time()
    print(f'{a.base} 对 {a.to}，帧率 {a.fps}，{len(K)} 段，同时 {len(r.GPUS)} 个进程\n{"":14s}亮度差（三个时刻）          画面平均差／99.9%（级）          重渲一次最大差',flush=True)
    def run(k):
        g=free.get()
        try: o=subprocess.run([sys.executable,__file__,'--one',k,'--gpu',str(g),'--base',a.base,'--to',a.to,'--at',a.at,'--fps',a.fps]+(['--shots',a.shots] if a.shots else []),capture_output=True,text=True,timeout=a.limit); l=[x for x in o.stdout.splitlines() if x.startswith('SPEC ')]; d=json.loads(l[-1][5:]) if l else dict(error=(o.stderr.strip().splitlines() or ['?'])[-1][:160])
        except subprocess.TimeoutExpired: d=dict(error=f'超过 {a.limit:.0f} 秒')
        finally: free.put(g)
        if 'error' in d: miss.append(k); print(f'{k:14s}没查成：{d["error"]}',flush=True); return
        f=any(abs(x)>.03 or e>6 for x,e,_ in d['rows']) or max(d['again'])>1.5; f and bad.append(k); print(f'{k:14s}'+' '.join(f'{x*100:+6.1f}%' for x,_,_ in d['rows'])+'    '+' '.join(f'{e:5.1f}/{p:<5.0f}' for _,e,p in d['rows'])+f'    {max(d["again"]):.2f}'+('   ←' if f else ''),flush=True)
    with ThreadPoolExecutor(len(r.GPUS)) as ex: list(ex.map(run,K))
    print(f'{len(K)-len(bad)-len(miss)} 段一致；要看图判断的：{"、".join(bad) or "没有"}；没查成的：{"、".join(miss) or "没有"}；用了 {time.time()-t:.0f} 秒')
if __name__=='__main__': main() if not a.one else shoot(a.base,a.shots) if a.to=='-' else one()
