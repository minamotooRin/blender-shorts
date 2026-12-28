#!/usr/bin/env python3
"""片尾：正片之后淡到全黑，再把参考文献和素材署名分成五页，逐页闪过。从正片最后一帧算起共 14.1 秒，没有音乐。
  python films/duishi/credits/credits.py --pages 文件夹            每页一张 PNG
  python films/duishi/credits/credits.py --video 输出.mp4          只有文字的几页，黑底
  python films/duishi/credits/credits.py --join 正片.mp4 输出.mp4   正片之后接着开头再走两秒，同时淡到黑，再翻页。正片画面不重压
每条文献一行：作者、年份、刊物。完整题名和每个尺度的说明都在 refs.json 里。
字体用 Noto Serif CJK SC（OFL），没有就用系统里找得到的中文字体。"""
import json,argparse,re,subprocess; from pathlib import Path; import numpy as np; from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent; W,H=1920,1080; FPS=30
FADE,HEAD,TAIL=60,9,12      # 以帧计：画面淡到黑；全黑后停一下；最后一页收掉以后
PAGES=[('视黄醛之前',7,66),('生命与地球',6,66),('太阳到银河',6,66),('星系团到全貌',5,66)]; LAST=78; DIP=3      # 每页几个尺度、停几帧；素材一页；换页时文字暗下去、亮起来各几帧
INK,SOFT,DIM=(232,228,220),(178,176,171),(140,138,135)      # 暖白、灰、更暗的灰
def find(names):
    for n in names:
        o=subprocess.run(['fc-match','-f','%{file}|%{index}|%{family}',n],capture_output=True,text=True).stdout.split('|')
        if len(o)>2 and ('CJK' in o[2] or 'Han' in o[2] or 'Zen' in o[2]): return o[0],int(o[1] or 0)
    return '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',0
def fonts():
    r=find(['Noto Serif CJK SC:style=Regular','Source Han Serif SC','Noto Sans CJK SC','WenQuanYi Zen Hei']); return lambda z:ImageFont.truetype(r[0],z,index=r[1])
SUP=dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789−'))
def short(r):
    """“作者.  题名.  刊物 (年份)” 拆成 作者、年份、刊物"""
    q=[x.strip() for x in r.split('  ') if x.strip()]; who=q[0]; rest=q[-1]; y=re.search(r'\((\d{4})\)\s*$',rest); assert y and len(q)==3,r
    return who if re.search(r'(al|Jr|[A-Z])\.$',who) else who.rstrip('.'),y[1],rest[:y.start()].strip().rstrip(',')
def pages():
    """每页 (文字, 竖线) 两层。左边是尺度，右边是文献，一条极细的竖线从第一页贯到第四页，像一把从小到大的尺；换页时线不动"""
    J=json.load(open(HERE/'refs.json',encoding='utf-8')); F=fonts(); f=dict(n=F(31),s=F(23),r=F(27),u=F(15),e=F(28)); X=430; R=486; B=540; Y=1252; P=1342; LH=40; GAP=25; out=[]; L=J['levels']; k=0
    def new(): a=Image.new('RGB',(W,H)); b=Image.new('RGB',(W,H)); return a,b,ImageDraw.Draw(a),ImageDraw.Draw(b)
    def right(d,x,y,s,g,c): # 靠右排；指数升高、缩小
        q=[(SUP.get(z,z),z in SUP) for z in s]; h=lambda u:f['u'] if u else f[g]; x-=sum(d.textlength(z,font=h(u)) for z,u in q)
        for z,u in q: d.text((x,y),z,font=h(u),fill=c); x+=d.textlength(z,font=h(u))
    assert sum(n for _,n,_ in PAGES)==len(L)
    for i,(_,n,_) in enumerate(PAGES):
        im,ln,d,e=new(); G=L[k:k+n]; k+=n; hs=[max(len(l['refs'])*LH,74) for l in G]; y=(H-sum(hs)-GAP*(n-1))//2; assert y>50,y; dots=[]
        for l,h in zip(G,hs):
            right(d,X,y-3,l['name'],'n',INK); right(d,X,y+39,l['scale'],'s',SOFT); dots.append(y+20)
            for j,r in enumerate(l['refs']):
                a,b,c=short(r); z=y+j*LH; assert B+d.textlength(a,font=f['r'])<Y-24,a; assert P+d.textlength(c,font=f['r'])<W-60,c
                d.text((B,z),a,font=f['r'],fill=INK); d.text((Y,z),b,font=f['r'],fill=SOFT); d.text((P,z),c,font=f['r'],fill=SOFT)
            y+=h+GAP
        e.line([(R,dots[0] if i==0 else 0),(R,dots[-1] if i==len(PAGES)-1 else H)],fill=(58,58,60),width=1); [d.ellipse([R-3,q-3,R+3,q+3],fill=(204,198,186)) for q in dots]; out.append((im,ln))
    im,ln,d,e=new(); T=[(n,s.split('\n')) for n,s in J['assets']]; hs=[len(s)*38 for _,s in T]; y=(H-sum(hs)-22*(len(T)-1)-150)//2; assert y>50,y
    for (n,s),h in zip(T,hs):
        right(d,X,y,n,'r',INK)
        for j,l in enumerate(s): assert B+d.textlength(l,font=f['s'])<W-60,l; d.text((B,y+3+j*38),l,font=f['s'],fill=INK if not j else SOFT)
        y+=h+22
    y+=46; d.text((B,y),J['end'],font=f['s'],fill=SOFT); d.text((B,y+42),J['code'],font=f['s'],fill=SOFT); right(d,X,y+16,J['title'],'n',INK); out.append((im,ln)); return [tuple(np.asarray(x,np.float32) for x in p) for p in out]
def frames():
    """翻页的每一帧。文字三帧暗下、三帧亮起，竖线一直在"""
    P=pages(); N=[n for *_,n in PAGES]+[LAST]
    for i,((t,l),n) in enumerate(zip(P,N)):
        for j in range(n):
            u=min((j+1)/(DIP+1),(n-j)/(DIP+1),1.); v=u if (i==0 and j<n/2) or (i==len(PAGES)-1 and j>n/2) or i==len(PAGES) else 1.; yield np.maximum(t*u,l*v)
    for _ in range(TAIL): yield np.zeros((H,W,3),np.float32)
LEN=FADE+HEAD+sum(n for *_,n in PAGES)+LAST+TAIL
ENC=['-c:v','libx265','-tag:v','hvc1','-pix_fmt','yuv420p10le','-crf','14','-preset','medium','-x265-params','log-level=error','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']      # 与 render.py 合成正片用的一样，才能不重压直接接上
def pipe(out,enc=ENC): return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-r',str(FPS),'-i','-',*enc,str(out)],stdin=subprocess.PIPE)
put=lambda p,o:p.stdin.write((np.clip(o,0,255)*257+.5).astype('<u2').tobytes())
def join(main,out,enc=ENC):
    """正片最后一帧接得上第一帧，最后一个采样也接得上第一个采样。所以画面和声音都接着开头再走 FADE 帧，一边走一边收掉：正片最后一声的余音自然散去，开场的第一声在 2.26 秒，还没到就已经静了"""
    main,out=Path(main),Path(out); tail=out.with_name(out.stem+'_尾.mp4'); mv=out.with_name(out.stem+'_正片画面.mp4'); lst=out.with_suffix('.txt'); run=lambda *c:subprocess.run(['ffmpeg','-y','-loglevel','error',*c],check=True); probe=lambda *c:subprocess.run(['ffprobe','-v','error',*c,'-of','csv=p=0',str(main)],capture_output=True,text=True,check=True).stdout.strip()
    d=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(main),'-map','0:v','-frames:v',str(FADE),'-f','rawvideo','-pix_fmt','rgb48le','-'],stdout=subprocess.PIPE); p=pipe(tail,enc)
    for i in range(FADE):
        f=np.frombuffer(d.stdout.read(W*H*6),'<u2').reshape(H,W,3)/257.; u=(i+1)/FADE; put(p,f*(1-u*u*(3-2*u))**1.4)
    d.stdout.close(); d.wait(); z=np.zeros((H,W,3),np.float32); [put(p,z) for _ in range(HEAD)]; [put(p,o) for o in frames()]; p.stdin.close(); assert p.wait()==0
    run('-i',str(main),'-map','0:v','-c','copy',str(mv)); lst.write_text(f"file '{mv.resolve()}'\nfile '{tail.resolve()}'\n",encoding='utf-8'); n=int(probe('-select_streams','v','-count_packets','-show_entries','stream=nb_read_packets').strip(','))/FPS; wav=main.with_name('score.wav'); src=wav if wav.exists() else main; c=['-f','concat','-safe','0','-i',str(lst)]
    if wav.exists() or probe('-select_streams','a','-show_entries','stream=index'):
        s=FADE/FPS; c+=['-i',str(src),'-filter_complex',f'[1:a]asplit[a][b];[a]atrim=0:{n},asetpts=PTS-STARTPTS[m];[b]atrim=0:{s},asetpts=PTS-STARTPTS,afade=t=out:st=0:d={s}:curve=hsin[t];[m][t]concat=n=2:v=0:a=1,apad=whole_dur={n+LEN/FPS}[o]','-map','0:v','-map','[o]','-c:a','aac','-b:a','320k']
    run(*c,'-c:v','copy','-tag:v','hvc1','-movflags','+faststart',str(out)); [x.unlink() for x in (lst,mv,tail)]; print('完成',out,f'正片 {n:.2f} 秒，片尾 {LEN/FPS:.2f} 秒')
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--pages'); ap.add_argument('--video'); ap.add_argument('--join',nargs=2); a=ap.parse_args(); print(f'片尾共 {LEN/FPS:.1f} 秒，{len(PAGES)+1} 页')
    if a.pages:
        Path(a.pages).mkdir(parents=True,exist_ok=True); [Image.fromarray(np.maximum(t,l).astype(np.uint8)).save(Path(a.pages)/f'片尾_第{i+1}页.png') for i,(t,l) in enumerate(pages())]
    if a.video:
        p=pipe(a.video); [put(p,o) for o in frames()]; p.stdin.close(); p.wait()
    if a.join: join(*a.join)
