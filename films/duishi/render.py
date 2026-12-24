#!/usr/bin/env python3
"""《对视》的统一入口。
  python films/duishi/render.py --list                 列出 35 段和已有样张
  python films/duishi/render.py --still 14             渲染第 14 段的样张（缺少的模拟数据会先自动生成）
  python films/duishi/render.py --still 14 --res 3840x2160 --samples 256 --device gpu
已经存在的结果会跳过，加 --force 重做。逐帧动画渲染在场景搭建完成后加入。"""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent; sys.path.insert(0,str(ROOT))
from shortkit.paths import cache
F=json.load(open(HERE/'film.json',encoding='utf-8')); C=cache('duishi'); OUT=HERE/'out'; OUT.mkdir(exist_ok=True)
def run(script,args,env):
    e={**os.environ,**env,'PYTHONPATH':str(ROOT)}; print('>',script,*args,flush=True); subprocess.run([sys.executable,str(HERE/script),*args],check=True,env=e,cwd=C)
def sim(k,force):
    s=F['sims'][k]
    if (C/s['makes']).exists() and not force: return print('已有',s['makes'])
    run(s['script'],[a.format(cache=C) for a in s['args']],s.get('env',{}))
def still(i,a):
    s=F['stills'][str(i)]; w,h=map(int,a.res.split('x')); exr=OUT/f's{i:02d}_{w}x{h}.exr'; png=exr.with_suffix('.png')
    if png.exists() and not a.force: return print('已有',png.name)
    for k in s['needs']: sim(k,False)
    env=dict(s['env']); env['SHORTS_GPU']={'cpu':'cpu','gpu':'gpu','auto':'auto'}[a.device]
    run(s['script'],[x.format(out=exr,w=w,h=h,spp=a.samples or s.get('spp',64),cache=C) for x in s['args']],env)
    import cv2; from shortkit import grade
    v=grade.grade(grade.load(str(exr)),**s['grade']); cv2.imwrite(str(png),(v[...,::-1]*255+.5).astype('uint8')); print('完成',png)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--list',action='store_true'); p.add_argument('--still',type=int,nargs='*'); p.add_argument('--res',default=f"{F['width']}x{F['height']}"); p.add_argument('--samples',type=int); p.add_argument('--device',choices=['auto','cpu','gpu'],default='auto'); p.add_argument('--force',action='store_true'); a=p.parse_args()
    if a.still: [still(i,a) for i in a.still]
    else:
        t=0
        for s in F['shots']: print(f"{s['id']:>2} {t:>4}s +{s['seconds']:<3}{'*' if str(s['id']) in F['stills'] else ' '} {s['name']}  [{s['tool']}]"); t+=s['seconds']
        print(f"共 {t} 秒，{t*F['fps']} 帧；* 表示已有样张")
