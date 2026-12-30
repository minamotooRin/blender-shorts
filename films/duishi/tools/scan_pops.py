#!/usr/bin/env python3
"""找“一帧之内凭空出现或消失”的东西。render.py 收尾时的扫描只看整幅画面的平均差，局部的小东西会被平均掉；这里按画面逐块比。
  python films/duishi/tools/scan_pops.py films/duishi/out/duishi_1920x1080_30fps.mp4        查成片
  python films/duishi/tools/scan_pops.py films/duishi/out/640x360_30fps/rods                 查某一段的层帧（NNNNNN.exr）
  python films/duishi/tools/scan_pops.py films/duishi/out/640x360_30fps                      逐段查全部层帧
做法：1. 画面本来就在缩小，先按时间表里的画面宽度把前一帧缩到这一帧的大小，再相减，剩下的才是画面自己的变化；
2. 在细、中、粗三种颗粒上分别取块（约画面宽的 1/75、1/20、1/7），小东西和大片极淡的光晕都不会被平均掉，颗粒噪声在粗的一级自然抵消；
3. 只算留得住的变化：这一帧的变化，与“后几帧的平均减去前几帧的平均”逐点相乘再求和。颗粒、闪烁、闪电变了又变回去，乘出来互相抵消；凭空出现或消失的东西变了就不再变回来；
4. 每一块只跟自己前后各几帧比：一直在动的地方不算，平时安静、只有这一帧突然变的才算；把前一帧挪一挪就能对上的，只是东西在动，往后排。
输出按强度排序：帧、时刻、镜头、位置、大小、类型；另写 pops.csv，并把最强的几十处裁成“前一帧 | 这一帧 | 差”的小图（a 开头是一帧之内，b 开头是几帧之内），拼在 sheet.jpg 里。
闪电、岸边亮起的灯、鲸眼的小跳动是有意的，会列出来，对照小图认一下即可。逐帧顺序解码，不跳读。
要查的画面至少 960×540：更小的预览里星点不到五分之一个像素，自己就会一明一灭，太阳系以外的几段会列出一大片假的。"""
import argparse, ast, collections, os, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
HERE=Path(__file__).resolve().parent.parent; sys.path[:0]=[str(HERE.parent.parent)]
import numpy as np, cv2, warnings; warnings.filterwarnings('ignore',message='Mean of empty|Degrees of freedom|All-NaN')
from shortkit.stage import Film
NB,NS,NA=4,3,11      # 与前后各几帧相比；“留得住”看前后各几帧的平均；判断一帧要等到它后面第几帧
BOLT=('storm','airglow','earth')      # 有闪电的几段：忽然亮起来的多半是它，亮几帧到半秒才暗，往后排
GAPS=(1,4)     # 与前一帧比，也与四帧以前比：有的东西是三四帧里长出来的，看上去一样突然
LV=((1.6,.0110),(6.,.0045),(16.,.0022))      # 三级颗粒：每格相当于 960 宽画面的几个像素，以及肉眼刚能察觉的差（0-1）
LEAD=40        # 分段同时查时，每段前后多看几帧
BK=8           # 每块 8×8 格，隔 4 格取一块
def warp(a,r,box=None): # 把宽 w0 的一帧换到宽 w1=w0·r 的画面里：绕正中缩小 r 倍，画外的部分记为 nan。box=(x0,y0,x1,y1)：只算这一块
    h,w=a.shape[:2]; x0,y0,x1,y1=box or (0,0,w,h); return cv2.warpAffine(a,np.float32([[r,0,(1-r)*(w-1)/2+r*x0],[0,r,(1-r)*(h-1)/2+r*y0]]),(x1-x0,y1-y0),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=(np.nan,)*3)
def small(a,s): h,w=a.shape[:2]; k=w/960*s; return cv2.resize(a,(max(int(round(w/k)),BK),max(int(round(h/k)),BK)),interpolation=cv2.INTER_AREA)
def pool(D,S): # 某一级颗粒上每块“留得住的变化”。D：这一帧的变化，S：前后几帧平均之差，都已缩到这一级；画外为 nan
    n,m=D.shape[:2]; q=(D*S).mean(-1); ok=~np.isnan(q); f=lambda x:cv2.boxFilter(x.astype(np.float32),-1,(BK,BK),anchor=(0,0),borderType=cv2.BORDER_CONSTANT)[:n-BK+1:4,:m-BK+1:4]; c=f(ok); return np.where(c>.5,np.sqrt(np.maximum(f(np.where(ok,q,0)),0)/np.maximum(c,.05)),0.).astype(np.float32),(BK/m,BK/n,4/m,4/n)
def zoomed(e,r): # 变化图也跟着画面缩放，再向四邻匀开一点：移动的亮边从一块走到另一块，不算突变
    h,w=e.shape; x=cv2.warpAffine(e,np.float32([[r,0,(1-r)*(w-1)/2],[0,r,(1-r)*(h-1)/2]]),(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE); return np.maximum(x,.8*cv2.dilate(x,np.ones((3,3),np.uint8)))
def lap(a,b): return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])
class Scan:
    def __init__(s,wid,name,keep=40,thr=1.6,cuts=()): s.wid,s.name,s.keep,s.thr,s.cuts=wid,name,keep,thr,set(cuts); s.hits=[]; s.reset()
    def reset(s): s.I=collections.OrderedDict(); s.P={}; s.D={}; s.E={}
    def add(s,f,im): # 依次送入每一帧（0-1 的 RGB）
        if s.I and next(reversed(s.I))!=f-1: s.flush(); s.reset()
        s.I[f]=im.astype(np.float32); s.P[f]=[small(s.I[f],k) for k,_ in LV]
        for g in GAPS:
            if f-g not in s.I or g>1 and s.wid(f)/s.wid(f-g)>1.35 or s.wid(f)/s.wid(f-g)<.74: continue      # 拉得太快时，几帧以前的画面放不到这一帧上比；收尾放大得更快，画面都是拖影，用的又是前面查过的画面，也跳过
            D=s.I[f]-warp(s.I[f-g],s.wid(f)/s.wid(f-g)); m=int(D.shape[1]*.013)+1; D[:m]=D[-m:]=np.nan; D[:,:m]=D[:,-m:]=np.nan; s.D[g,f]=[small(D,k) for k,_ in LV]      # 最外一圈不算：那里是正在进画面的东西，变焦模糊也取不到画外
        s.keepers(f-NS); s.judge(f-NA)
        for q in [q for q in s.I if q<f-NA-2*NB]: s.I.pop(q); s.P.pop(q)
        for d in (s.D,s.E): [d.pop(q) for q in [q for q in d if q[1]<f-NA-2*NB-NS]]
    def keepers(s,f): # 第 f 帧的变化里留得住的部分
        near=lambda q:q in s.P and max(s.wid(f)/s.wid(q),s.wid(q)/s.wid(f))<1.6
        for g in GAPS:
            B=[q for q in range(f-g-NS,f-g) if near(q)]; A=[q for q in range(f+1,f+NS+1) if near(q)]
            if (g,f) not in s.D or not A or not B: continue
            s.E[g,f]=[]; s.G=[]; av=lambda Q,l:sum(warp(s.P[q][l],s.wid(f)/s.wid(q)) for q in Q)/len(Q)
            for l in range(len(LV)): e,q=pool(s.D[g,f][l],av(A,l)-av(B,l)); s.E[g,f].append(e); s.G.append(q)
    def flush(s): # 收尾：最后几帧用现有的邻帧判断
        if s.I: e=next(reversed(s.I)); [s.keepers(f) for f in range(e-NS+1,e+1)]; [s.judge(f) for f in range(e-NA+1,e+1)]
    def judge(s,f):
        O=[]
        for g in GAPS:
            if (g,f) not in s.E or any(f-g<c<=f for c in s.cuts): continue
            N=[q for d in range(g,g+NB) for q in (f-d,f+d) if (g,q) in s.E and not any(q-g<c<=q for c in s.cuts)]
            if sum(q<f for q in N)<2 or sum(q>f for q in N)<2: continue      # 片头片尾和区间两头，前后都要有得比
            for l,(k,fl) in enumerate(LV):
                e=s.E[g,f][l]; n=np.sort([zoomed(s.E[g,q][l],s.wid(f)/s.wid(q)) for q in N],0); n=.5*n[len(N)//2]+.5*n[-2]; z=(e-n)/(fl+.6*n)      # 平时的活动量取中位数与第二大的平均；只比平时大一点的不算
                c,lab,st,_=cv2.connectedComponentsWithStats((z>s.thr*.6).astype(np.uint8),connectivity=8); bw,bh,dx,dy=s.G[l]
                for i in range(1,c):
                    m=lab==i; p=float(z[m].max())
                    if p<s.thr: continue
                    x,y,a,b=st[i][:4]; O.append((p,g,l,(x*dx,y*dy,min((x+a-1)*dx+bw,1.),min((y+b-1)*dy+bh,1.)),float(e[m].max()),float((e[m]/(n[m]+fl*.25)).max())))
        K=[]
        for c in sorted(O,reverse=True): # 几级颗粒、两种间隔看到的是同一处时只留最明显的
            if not any(o[1]==c[1] and lap(c[3],o[3]) for o in K): K.append(c)
        for g in GAPS: [s.weigh(f,*c) for c in [c for c in K if c[1]==g][:4]]
    def weigh(s,f,p,G,l,b,a,r): # 变化有没有留住，是多了还是少了
        h,w=s.I[f].shape[:2]; near=lambda q:q in s.I and max(s.wid(f)/s.wid(q),s.wid(q)/s.wid(f))<1.5
        k=max(int(round(w/960*LV[l][0])),1); mx,my=max((b[2]-b[0])*w*.4,3*k),max((b[3]-b[1])*h*.4,3*k); x0,x1,y0,y1=[int(np.clip(v,0,m)) for v,m in ((b[0]*w-mx,w),(b[2]*w+mx,w),(b[1]*h-my,h),(b[3]*h+my,h))]      # 连四周一圈一起取
        g=lambda q:cv2.resize(warp(s.I[q],s.wid(f)/s.wid(q),(x0,y0,x1,y1)),(max((x1-x0)//k,1),max((y1-y0)//k,1)),interpolation=cv2.INTER_AREA); c=g(f).shape; Y,X=np.mgrid[:c[0],:c[1]]; X,Y=(X+.5)*(x1-x0)/c[1]+x0,(Y+.5)*(y1-y0)/c[0]+y0; In=(X>b[0]*w)&(X<b[2]*w)&(Y>b[1]*h)&(Y<b[3]*h)
        P=[g(q) for q in range(f-G-2,f-G+1) if near(q)] or [g(f-G)]; Q=[g(q) for q in range(f+NA//2,f+NA+1) if near(q)] or [g(q) for q in range(f+1,f+NA//2) if near(q)] or [g(f)]
        A=np.nanmean(P[-3:],0); D=g(f)-P[-1]; S=np.nanmean(Q,0)-A; ok=~np.isnan(D+S)&In[...,None]; hold=float((D[ok]*S[ok]).sum()/((D[ok]**2).sum()+1e-9)) if ok.any() else 0.; near3=[g(q) for q in range(f,f+3) if near(q)]; B=np.nanmean(near3,0)
        far=lambda a:float(np.sqrt(np.nanmean((a[In]-np.nanmedian(a[~In],0))**2))) if (~In).any() else float(np.nanstd(a[In])); v0,v1=far(A),far(B); dm=float(np.nanmean(B[In])-np.nanmean(A[In])); kind='闪一下' if hold<.35 else '出现' if v1>v0*1.15 else '消失' if v0>v1*1.15 else '变亮' if dm>.6*a else '变暗' if dm<-.6*a else '换了样子'      # 与四周的反差变大是出现，变小是消失
        up=float(D[ok].mean()) if ok.any() else 0.; bolt=any(k in s.name(f) for k in BOLT) and up>max(.35*float(np.sqrt((D[ok]**2).mean())),.012); mv=s.moved(f,G,l,b); kind='移动' if mv<.5 and hold>=.35 else kind; z=p*float(np.clip(hold,.25,1.)*np.clip((2.3-hold)/.9,.1,1.))*min(1.,(mv/.75)**2)*(.25 if bolt else 1.); kind='闪电' if bolt else kind      # 整片一起亮起来、亮得又明显的才算闪电；留住的比例该在 1 上下：太小是闪，太大是一直在朝一个方向变
        H=dict(f=f,gap=G,name=s.name(f),box=b,lv=l,kind=kind,z=z,amp=a*255,ratio=r,hold=hold)
        for o in s.hits: # 同一处在前后两帧里都报，只留强的那次
            if 0<=f-o['f']<=max(GAPS)+1 and lap(o['box'],b) and (o['gap']==G or o['gap']<G and o['z']>1.):
                if o['gap']==G and o['z']<z: o.update(H); s.crop(o)
                return
        s.crop(H); s.hits.append(H); T=sorted([o for o in s.hits if o['gap']==G],key=lambda o:-o['z'])[s.keep:]; [o.pop('img',None) for o in T]      # 只给最强的几十处留小图
    def moved(s,f,G,l,b): # 把前一帧的同一处挪一挪再比：挪一下就对得上，说明只是东西在动（蛋白互相滑过、鲸摆鳍），不是凭空出现。返回 剩下的差 ÷ 不挪时的差
        k=s.wid(f)/s.wid(f-G); h,w=s.I[f].shape[:2]; e=max(.5-.5/k,0.); x0,y0=int(w*(e+.012))+1,int(h*e+w*.012)+1; x1,y1=w-x0,h-y0      # 前一帧里有的那一片，画外的不参加
        r=int(w*(.02 if G==1 else .045)); m=int(w*.01); x0,x1=max(x0,int(b[0]*w)-m-r),min(x1,int(b[2]*w)+m+r); y0,y1=max(y0,int(b[1]*h)-m-r),min(y1,int(b[3]*h)+m+r)
        if x1-x0<6 or y1-y0<6: return 1.
        q=lambda a:cv2.GaussianBlur(np.nan_to_num(a.mean(-1)).astype(np.float32),(0,0),.5*LV[l][0]*w/960); A,B,A0=q(warp(s.I[f-G],k,(x0,y0,x1,y1))),q(s.I[f][y0:y1,x0:x1]),q(s.I[f-G][y0:y1,x0:x1]); H,W=B.shape; c0,c1=[int(np.clip(b[i]*w-x0+d,0,W)) for i,d in ((0,-m),(2,m))]; d0,d1=[int(np.clip(b[i]*h-y0+d,0,H)) for i,d in ((1,-m),(3,m))]
        if c1-c0<6 or d1-d0<6: return 1.
        u,v=max(d0-r,0),max(c0-r,0); M,M0=[cv2.matchTemplate(a[u:min(d1+r,H),v:min(c1+r,W)],B[d0:d1,c0:c1],cv2.TM_SQDIFF) for a in (A,A0)]; return float(np.sqrt(max(min(M.min(),M0.min()),0.)/max(M[d0-u,c0-v],1e-9)))      # A0：不跟着变焦缩小的背景（太阳系里的星空、镜头柔光），按原样比
    def crop(s,o):
        f=o['f']; I=s.I[f]; h,w=I.shape[:2]; b=o['box']; c=max((b[2]-b[0])*w*1.5,(b[3]-b[1])*h*1.5,w/6); c=int(min(c,h)); x=int(np.clip((b[0]+b[2])/2*w-c/2,0,w-c)); y=int(np.clip((b[1]+b[3])/2*h-c/2,0,h-c)); q=lambda a:cv2.resize(np.nan_to_num(a[y:y+c,x:x+c]),(320,320),interpolation=cv2.INTER_LINEAR if c<320 else cv2.INTER_AREA)
        A=warp(s.I[f-o['gap']],s.wid(f)/s.wid(f-o['gap'])); D=np.clip(.5+(I-A)*min(4.,.35/max(o['amp']/255,.01)),0,1); v=[q(A),q(I),q(D)]
        for a in v[:2]: k=320/c; cv2.rectangle(a,(int((b[0]*w-x)*k),int((b[1]*h-y)*k)),(int((b[2]*w-x)*k),int((b[3]*h-y)*k)),(1.,.55,.1),1)
        o['img']=(np.clip(np.hstack(v),0,1)[...,::-1]*255).astype('uint8')
def exe():
    import shutil
    if shutil.which('ffmpeg'): return 'ffmpeg'
    import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
def video(p,W,H,f0=0,fps=0): # 顺序解码；缩小用面积平均。f0：从第几帧开始，按时间戳落在前后两帧正中间去找，原样逐帧送出，不补帧也不丢帧
    q=subprocess.Popen([exe(),'-v','error',*(['-ss',f'{(f0-.5)/fps:.6f}'] if f0 else []),'-i',str(p),'-an','-fps_mode','passthrough','-vf',f'scale={W}:{H}:flags=area','-f','rawvideo','-pix_fmt','rgb48le','-'],stdout=subprocess.PIPE,bufsize=W*H*6)
    while True:
        b=q.stdout.read(W*H*6)
        if len(b)<W*H*6: break
        yield np.frombuffer(b,'<u2').reshape(H,W,3).astype(np.float32)/65535
    q.wait()
def part(x): # 只查视频的一截，前后各多看几十帧，判断才和从头查到尾一样
    p,W,H,f0,a,b,fps,vf,keep,thr,cuts,rg=x; cv2.setNumThreads(1); F=Film(HERE); s=Scan(lambda f:F.width((f+.5)/fps),lambda f:'|'.join(k for k,_ in F.layers((f+.5)/fps)),keep,thr,cuts); c=max(a-LEAD,0)
    for i,v in enumerate(video(p,W,H,c,vf)):
        f=f0+c+i
        if c+i>=b+LEAD: break
        if not rg or rg[0]<=(f+.5)/fps<rg[1]: s.add(f,v)
    s.flush(); return [o for o in s.hits if f0+a<=o['f']<f0+b],i+1
def looks(F,key): # 该段的成像参数，与 render.py 的 look() 相同
    g={}
    for n in ast.parse(next((HERE/'shots').glob(f"*/{F.key[key]['module']}.py")).read_text(encoding='utf-8')).body:
        if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='LOOK': g=ast.literal_eval(n.value).get(key,{})
    b={'ev':0.,'contrast':1.12,'sat':1.}
    if isinstance(g,dict): return lambda t:{**b,**g}
    ts=[x[0] for x in g]; ks=set(k for x in g for k in x[1]); return lambda t:{**b,**{k:float(np.interp(F.clock(key,t),ts,[x[1].get(k,b.get(k,0.)) for x in g])) for k in ks}}
def layers(d,F,fps,W,rg): # 一段的层帧，各自成像
    from shortkit import grade
    L=looks(F,d.name) if d.name in F.key else lambda t:{}; t0=F.key[d.name]['t0'] if d.name in F.key else 0.
    for p in sorted(d.glob('[0-9]*.exr')):
        f=int(p.stem)
        if rg and not rg[0]<=(f+.5)/fps<rg[1]: continue
        v=grade.grade(np.nan_to_num(grade.load(str(p))),seed=f,**L((f+.5)/fps-t0)); h,w=v.shape[:2]; yield f,(v if w<=W else cv2.resize(v,(W,int(round(W*h/w))),interpolation=cv2.INTER_AREA))
def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,description=__doc__); ap.add_argument('src',nargs='+'); ap.add_argument('--jobs',type=int,help='同时开几个进程查视频，默认有几个核开几个'); ap.add_argument('--fps',type=float); ap.add_argument('--start',type=float,help='视频从全片第几秒开始；文件名里带区间的会自动认'); ap.add_argument('--range',help='只查全片的某一区间，单位秒，如 56-96'); ap.add_argument('--width',type=int,default=960,help='按多宽来查'); ap.add_argument('--top',type=int,default=40,help='列出并裁图的处数'); ap.add_argument('--thr',type=float,default=1.6,help='强度门槛，调低会列出更多'); ap.add_argument('--out',help='结果目录，默认在视频或层帧旁边'); a=ap.parse_args()
    F=Film(HERE); fps=a.fps or F.j['fps']; wid=lambda f:F.width((f+.5)/fps); nm=lambda f:'|'.join(k for k,_ in F.layers((f+.5)/fps)); rg=[float(x) for x in a.range.split('-')] if a.range else None; cuts=[int(round(q['t0']*fps)) for q in F.shots if q.get('cut')]; H=[]; n=0
    for p in map(Path,a.src):
        if p.is_dir():
            for d in ([p] if any(p.glob('[0-9]*.exr')) else sorted(x for x in p.iterdir() if x.is_dir() and any(x.glob('[0-9]*.exr')))):
                s=Scan(wid,lambda f,k=d.name:k,a.top,a.thr)
                for f,v in layers(d,F,fps,a.width,rg): s.add(f,v); n+=1
                s.flush(); H+=s.hits
            out=Path(a.out) if a.out else p.parent/(p.name+'_pops')
        else:
            m=re.search(r'_([\d.]+)-([\d.]+)s',p.stem); f0=int(round((a.start if a.start is not None else float(m[1]) if m else 0.)*fps)); s=Scan(wid,nm,a.top,a.thr,cuts); hh=int(round(a.width*F.j['height']/F.j['width']))//2*2
            q=cv2.VideoCapture(str(p)); N=int(q.get(cv2.CAP_PROP_FRAME_COUNT)); vf=q.get(cv2.CAP_PROP_FPS); q.release(); J=max(1,min(a.jobs or len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count(),N//200)); step=max(-(-N//(J*3)),200); X=[(p,a.width,hh,f0,x,min(x+step,N),fps,vf,a.top,a.thr,cuts,rg) for x in range(0,N,step)]; t0=time.time()
            with ProcessPoolExecutor(J) as ex:
                for i,(h,_) in enumerate(ex.map(part,X)): H+=h; n=X[i][5]; print(f'已查 {n} 帧  {time.time()-t0:.0f} 秒',flush=True)
            out=Path(a.out) if a.out else p.parent/(p.stem+'_pops')
    out.mkdir(parents=True,exist_ok=True); [x.unlink() for x in out.glob('[ab][0-9][0-9]_*.jpg')]; H=[o for o in H if o['z']>a.thr*.5]; H.sort(key=lambda o:(o['gap'],-o['z'])); Q=[[o for o in H if o['gap']==g] for g in GAPS]
    T='序,帧,与几帧前比,秒,镜头,左,上,宽,高,颗粒,类型,强度,幅度(0-255),为平时的倍数,留住的比例'; R=[]
    for i,o in enumerate(H): b=o['box']; R.append(f"{i+1},{o['f']},{o['gap']},{(o['f']+.5)/fps:.2f},{o['name']},{b[0]:.3f},{b[1]:.3f},{b[2]-b[0]:.3f},{b[3]-b[1]:.3f},{'细中粗'[o['lv']]},{o['kind']},{o['z']:.1f},{o['amp']:.1f},{o['ratio']:.1f},{o['hold']:.2f}")
    (out/'pops.csv').write_text(T+'\n'+'\n'.join(R),encoding='utf-8-sig'); sh=[]; print(f'查了 {n} 帧：一帧之内的突变 {len(Q[0])} 处，几帧之内的 {len(Q[1])} 处')
    for q,nm,m in ((Q[0],'一帧之内',a.top),(Q[1],'几帧之内（多半是动得快的东西，最后看）',max(a.top//3,1))):
        if q: print(nm)
        for i,o in enumerate(q[:m]):
            b=o['box']; t=(o['f']+.5)/fps; print(f"{i+1:3d}  第 {o['f']} 帧  {int(t//60)}:{t%60:05.2f}  {o['name']:<16} 中心({(b[0]+b[2])/2:.2f},{(b[1]+b[3])/2:.2f}) 大小 {b[2]-b[0]:.2f}×{b[3]-b[1]:.2f}  {o['kind']}  强度 {o['z']:.1f}  幅度 {o['amp']:.1f}  平时的 {o['ratio']:.1f} 倍  留住 {o['hold']:.2f}")
            if 'img' in o: nf=f"{'a' if o['gap']==1 else 'b'}{i+1:02d}_{o['f']:06d}_{t:.2f}s"; cv2.imwrite(str(out/(nf+'.jpg')),o['img'],[1,92]); v=o['img'].copy(); cv2.putText(v,nf,(6,18),0,.55,(255,255,255),1,cv2.LINE_AA); sh.append(v)
    if sh: sh+=[sh[0]*0]*(len(sh)%2); cv2.imwrite(str(out/'sheet.jpg'),np.vstack([np.hstack(sh[i:i+2]) for i in range(0,len(sh),2)]),[1,88])      # 全部小图拼成一张，先看它
    print('结果在',out)
if __name__=='__main__': main()
