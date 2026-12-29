#!/usr/bin/env python3
"""片尾：参考文献按尺度从小到大排成一长卷，在黑底上匀速向上走。
  python films/duishi/credits/credits.py --still 秒 输出.png       某一刻的画面（从片尾文字开始算）
  python films/duishi/credits/credits.py --video 输出.mp4          只有文字的一段，黑底
  python films/duishi/credits/credits.py --join 正片.mp4 输出.mp4   正片之后先回到开头再走几秒，同时淡到黑，再接文字
字体用 Noto Serif CJK SC（OFL），没有就用系统里找得到的中文字体。"""
import json,argparse,subprocess,sys; from pathlib import Path; import numpy as np; from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent; W,H=1920,1080; SPEED=90.; FPS=30; FADE=5.; HEAD=1.6      # 每秒走多少像素，正好每帧 3 个，字不会糊；淡出几秒；全黑后停多久文字才进来
def find(names):
    for n in names:
        o=subprocess.run(['fc-match','-f','%{file}|%{index}|%{family}',n],capture_output=True,text=True).stdout.split('|')
        if len(o)>2 and ('CJK' in o[2] or 'Han' in o[2] or 'Zen' in o[2]): return o[0],int(o[1] or 0)
    return '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',0
def fonts():
    r=find(['Noto Serif CJK SC:style=Regular','Source Han Serif SC','Noto Sans CJK SC','WenQuanYi Zen Hei']); l=find(['Noto Serif CJK SC:style=Light','Noto Serif CJK SC']); return lambda z,light=False:ImageFont.truetype((l if light else r)[0],z,index=(l if light else r)[1])
INK,SOFT,DIM=(226,222,214),(164,162,158),(134,133,131)      # 暖白、灰、更暗的灰
def scroll():
    """整卷：左边一栏是尺度和名称，右边是文献；一条极细的竖线把它们串起来，像一把从小到大的尺"""
    J=json.load(open(HERE/'refs.json',encoding='utf-8')); F=fonts(); f=dict(t=F(58,True),lead=F(28,True),n=F(33),s=F(23,True),r=F(23),q=F(21,True)); A=500; B=600; R=1780; im=Image.new('RGB',(W,16000),(0,0,0)); d=ImageDraw.Draw(im); y=0
    def text(x,y,s,k,c,right=False,mid=False): w=d.textlength(s,font=f[k]); d.text((x-w if right else x-w/2 if mid else x,y),s,font=f[k],fill=c); return w
    SUP=dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789−'))
    def scale(x,y,s,c): # 靠右排；指数升高、缩小
        P=[]; [P.append((SUP.get(q,q),q in SUP)) for q in s]; g=lambda u:sp if u else f['s']; w=sum(d.textlength(q,font=g(u)) for q,u in P); x-=w
        for q,u in P: d.text((x,y-(1 if u else 0)),q,font=g(u),fill=c); x+=d.textlength(q,font=g(u))
    sp=F(15,True)
    def wrap(s,k,m):
        o=[]
        for p in s.split('\n'):
            l=''
            for t in tok(p):
                if d.textlength((l+t).rstrip(),font=f[k])>m and l: o.append(l.rstrip()); l=t.lstrip()
                else: l+=t
            o.append(l.rstrip())
        return o
    def tok(p):
        import re; return re.findall(r'[A-Za-z0-9À-ž’\'().,:;/–\-+&%@“”]+[，。；：、）！？]*\s*|\s+|[^\sA-Za-z0-9][，。；：、）！？]*',p)      # 标点跟着前一个字走，不落到行首
    text(W/2,y,J.get('title','对 视'),'t',INK,mid=True); y+=112; text(W/2,y,J['lead'],'lead',SOFT,mid=True); y+=230; y0=y+22; dots=[]
    for L in J['levels']:
        text(A,y,L['name'],'n',INK,right=True); scale(A,y+52,L['scale'],SOFT); dots.append(y+24); z=y+4
        for r in L['refs']:
            for i,l in enumerate(wrap(r,'r',R-B-26)): text(B+(26 if i else 0),z,l,'r',INK if not i else SOFT); z+=35
            z+=9
        if L['note']:
            z+=5
            for l in wrap(L['note'],'q',R-B): text(B,z,l,'q',DIM); z+=33
        y=max(z,y+96)+62
    d.line([(550,y0),(550,dots[-1])],fill=(52,52,54),width=1); [d.ellipse([550-3,q-3,550+3,q+3],fill=(196,190,178)) for q in dots]; y+=70; text(W/2,y,'素 材','n',SOFT,mid=True); y+=96
    for n,s in J['assets']:
        text(A,y,n,'s',SOFT,right=True); z=y
        for i,l in enumerate(s.split('\n')):
            for l_ in wrap(l,'r',R-B): text(B,z,l_,'r',INK if not i else SOFT); z+=35
        y=max(z,y+35)+30
    y+=130; text(W/2,y,J['end'],'lead',SOFT,mid=True); y+=96; text(W/2,y,J['code'],'s',DIM,mid=True); y+=60; return np.asarray(im.crop((0,0,W,y)))
def frame(S,t):
    """文字开始后第 t 秒。位置落在整像素之间时插值，走起来才不抖；上下两端各有一段渐隐"""
    p=t*SPEED-H; i=int(np.floor(p)); u=p-i; o=np.zeros((H+1,W,3),np.float32); a,b=max(i,0),min(i+H+1,len(S))
    if b>a: o[a-i:b-i]=S[a:b]
    o=o[:-1]*(1-u)+o[1:]*u; e=np.clip(np.minimum(np.arange(H),H-1-np.arange(H))/150.,0,1); return o*(e*e*(3-2*e))[:,None,None]
def seconds(S): return (len(S)+H)/SPEED
ENC=['-c:v','libx265','-tag:v','hvc1','-pix_fmt','yuv420p10le','-crf','14','-preset','medium','-x265-params','log-level=error','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']      # 与 render.py 合成正片用的一样，才能不重压直接接上
def pipe(out,enc=ENC): return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-r',str(FPS),'-i','-',*enc,str(out)],stdin=subprocess.PIPE)
put=lambda p,o:p.stdin.write((np.clip(o,0,255)*257+.5).astype('<u2').tobytes())
def join(main,out,enc=ENC):
    """正片最后一帧接得上第一帧，所以片尾先接着正片开头再走 FADE 秒，一边走一边暗下去，全黑以后文字才进来。正片本身不重压"""
    out=Path(out); tail=out.with_name(out.stem+'_尾.mp4'); mv=out.with_name(out.stem+'_正片画面.mp4'); S=scroll(); n=int(FADE*FPS); run=lambda *c:subprocess.run(['ffmpeg','-y','-loglevel','error',*c],check=True)
    d=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(main),'-map','0:v','-frames:v',str(n),'-f','rawvideo','-pix_fmt','rgb48le','-'],stdout=subprocess.PIPE); p=pipe(tail,enc)
    for i in range(n):
        f=np.frombuffer(d.stdout.read(W*H*6),'<u2').reshape(H,W,3)/257.; u=np.clip(i/(n-1),0,1); put(p,f*(1-u*u*(3-2*u))**1.4)
    d.stdout.close(); d.wait(); z=np.zeros((H,W,3)); [put(p,z) for _ in range(int(HEAD*FPS))]; [put(p,frame(S,i/FPS)) for i in range(int(seconds(S)*FPS))]; p.stdin.close(); p.wait()
    run('-i',str(main),'-map','0:v','-c','copy',str(mv)); l=out.with_suffix('.txt'); l.write_text(f"file '{mv.resolve()}'\nfile '{tail.resolve()}'\n",encoding='utf-8'); a=subprocess.run(['ffprobe','-v','error','-select_streams','a','-show_entries','stream=index','-of','csv=p=0',str(main)],capture_output=True,text=True).stdout.strip()
    run('-f','concat','-safe','0','-i',str(l),*(['-i',str(main),'-map','0:v','-map','1:a'] if a else []),'-c','copy','-tag:v','hvc1','-movflags','+faststart',str(out)); [x.unlink() for x in (l,mv,tail)]; print('完成',out)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--still',nargs=2); ap.add_argument('--video'); ap.add_argument('--join',nargs=2); ap.add_argument('--sheet'); a=ap.parse_args(); S=scroll(); T=seconds(S); print(f'整卷高 {len(S)} 像素，文字走 {T:.1f} 秒；连同淡出 {T+FADE+HEAD:.1f} 秒')
    if a.sheet: Image.fromarray(S).save(a.sheet)
    if a.still: Image.fromarray(frame(S,float(a.still[0])).round().astype(np.uint8)).save(a.still[1])
    if a.video:
        p=pipe(a.video); [put(p,frame(S,i/FPS)) for i in range(int(T*FPS))]; p.stdin.close(); p.wait()
    if a.join: join(*a.join)
