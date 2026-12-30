#!/usr/bin/env python3
"""片尾：正片收在全黑里，接着是五页参考文献和素材署名，一页一页从下往上快速滑过，第一页也是滑进来的。从正片最后一帧算起共 13.6 秒，没有音乐。
  python films/duishi/credits/credits.py --pages 文件夹            每页一张 PNG
  python films/duishi/credits/credits.py --video 输出.mp4          只有文字的几页，黑底
  python films/duishi/credits/credits.py --join 正片.mp4 输出.mp4   正片之后接上片尾。正片画面不重压
英文片尾加 --lang en，版式、页数和快慢与中文的相同。别的画幅、帧率加 --res 3840x2160 --fps 120：版面按画幅放大，每页停多久、滑多久都按时间算。render.py --assemble --credits zh,en 会自动接好。
每条文献一行：作者、年份、刊物。完整题名和每个尺度的说明都在 refs.json 里。
字体用 Noto Serif CJK SC（OFL），没有就用系统里找得到的中文字体。"""
import json,argparse,re,subprocess; from pathlib import Path; import numpy as np; from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent; W,H=1920,1080; FPS=30; FF='ffmpeg'; LANG='zh'      # 片尾的文字：zh 中文，en 英文
HEAD,TAIL,RING=15,10,60      # 以三十分之一秒计，与帧率无关：第一页进来以前、最后一页出去以后的黑场；正片最后一声的余音留多久
PAGES=[('视黄醛之前',7,62),('生命与地球',6,62),('太阳到银河',6,62),('星系团到全貌',5,62)]; LAST=76; SLIDE=10      # 每页几个尺度、停几帧；素材一页；换页滑几帧
def setup(w,h,fps,ff='ffmpeg',lang='zh'): global W,H,FPS,FF,LANG; W,H,FPS,FF,LANG=w,h,fps,ff,lang
ticks=lambda n:int(round(n*FPS/30))
class Pen:
    """版面一律按 1920×1080 写，落笔时才乘上画幅的倍数"""
    def __init__(s,im): s.d=ImageDraw.Draw(im); s.k=W/1920
    def text(s,p,z,font,fill): s.d.text((p[0]*s.k,p[1]*s.k),z,font=font,fill=fill)
    def textlength(s,z,font): return s.d.textlength(z,font=font)/s.k
    def line(s,q,fill,width=1): s.d.line([(x*s.k,y*s.k) for x,y in q],fill=fill,width=max(round(width*s.k),1))
    def ellipse(s,q,fill): s.d.ellipse([v*s.k for v in q],fill=fill)
INK,SOFT,DIM=(232,228,220),(178,176,171),(140,138,135)      # 暖白、灰、更暗的灰
def find(names):
    for n in names:
        o=subprocess.run(['fc-match','-f','%{file}|%{index}|%{family}',n],capture_output=True,text=True).stdout.split('|')
        if len(o)>2 and ('CJK' in o[2] or 'Han' in o[2] or 'Zen' in o[2]): return o[0],int(o[1] or 0)
    return '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',0
def fonts():
    r=find(['Noto Serif CJK SC:style=Regular','Source Han Serif SC','Noto Sans CJK SC','WenQuanYi Zen Hei']); return lambda z:ImageFont.truetype(r[0],z*W/1920 if W!=1920 else z,index=r[1])
SUP=dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789−'))
def short(r):
    """“作者.  题名.  刊物 (年份)” 拆成 作者、年份、刊物"""
    q=[x.strip() for x in r.split('  ') if x.strip()]; who=q[0]; rest=q[-1]; y=re.search(r'\((\d{4})\)\s*$',rest); assert y and len(q)==3,r
    return who if re.search(r'(al|Jr|[A-Z])\.$',who) else who.rstrip('.'),y[1],rest[:y.start()].strip().rstrip(',')
def pages():
    """每页 (文字, 竖线) 两层。左边是尺度，右边是文献，一条极细的竖线从第一页贯到第四页，像一把从小到大的尺，几页连成一长条往上滑"""
    J=json.load(open(HERE/'refs.json',encoding='utf-8')); F=fonts(); en=LANG=='en'; f=dict(n=F(26 if en else 31),s=F(23),r=F(27),u=F(15),e=F(28)); X=430; R=486; B=540; Y=1252; P=1342; LH=40; GAP=25; out=[]; L=J['levels']; k=0
    w,h_=1920,1920*H/W      # 版面的宽和高
    def new(): a=Image.new('RGB',(W,H)); b=Image.new('RGB',(W,H)); return a,b,Pen(a),Pen(b)
    def right(d,x,y,s,g,c): # 靠右排；指数升高、缩小
        assert not en or not re.search('[\u3040-\u9fff]',s),s; q=[(SUP.get(z,z),z in SUP) for z in s]; h=lambda u:f['u'] if u else f[g]; x-=sum(d.textlength(z,font=h(u)) for z,u in q); assert x>24,s
        for z,u in q: d.text((x,y),z,font=h(u),fill=c); x+=d.textlength(z,font=h(u))
    assert sum(n for _,n,_ in PAGES)==len(L)
    for i,(_,n,_) in enumerate(PAGES):
        im,ln,d,e=new(); G=L[k:k+n]; k+=n; hs=[max(len(l['refs'])*LH,74) for l in G]; y=(h_-sum(hs)-GAP*(n-1))//2; assert y>50,y; dots=[]
        for l,h in zip(G,hs):
            name,sc=(l['name_en'],re.sub('^直径 (.*) 米$',r'\1 m across',l['scale']).replace(' 米',' m')) if en else (l['name'],l['scale']); right(d,X,y-3+3*en,name,'n',INK); right(d,X,y+39,sc,'s',SOFT); dots.append(y+20)
            for j,r in enumerate(l['refs']):
                a,b,c=short(r); z=y+j*LH; assert B+d.textlength(a,font=f['r'])<Y-24,a; assert P+d.textlength(c,font=f['r'])<w-60,c
                d.text((B,z),a,font=f['r'],fill=INK); d.text((Y,z),b,font=f['r'],fill=SOFT); d.text((P,z),c,font=f['r'],fill=SOFT)
            y+=h+GAP
        e.line([(R,dots[0] if i==0 else 0),(R,dots[-1] if i==len(PAGES)-1 else h_)],fill=(58,58,60),width=1); [d.ellipse([R-3,q-3,R+3,q+3],fill=(204,198,186)) for q in dots]; out.append((im,ln))
    im,ln,d,e=new(); T=[(n,s.split('\n')) for n,s in J['assets_en' if en else 'assets']]; hs=[len(s)*38 for _,s in T]; y=(h_-sum(hs)-22*(len(T)-1)-92)//2; assert y>50,y
    for (n,s),h in zip(T,hs):
        right(d,X,y,n,'r',INK)
        for j,l in enumerate(s): assert B+d.textlength(l,font=f['s'])<w-60,l; d.text((B,y+3+j*38),l,font=f['s'],fill=INK if not j else SOFT)
        y+=h+22
    y+=46; d.text((B,y),J['end_en' if en else 'end'],font=f['s'],fill=SOFT); out.append((im,ln)); return [tuple(np.asarray(x,np.float32) for x in p) for p in out]
def frames():
    """五页上下相接，连成一长条。停的时候一动不动，换页时整条往上滑一页：起步和停下都是平滑的，中间最快，带着快门打开那一段的竖向拖影"""
    P=[np.maximum(t,l) for t,l in pages()]; Z=np.zeros((H,W,3),np.float32); S=[Z,*P,Z]; N=[n for *_,n in PAGES]+[LAST]; e=lambda u:(lambda u:u**3*(10-15*u+6*u*u))(np.clip(u,0,1))
    def at(i,u): y=int(round(u*H)); return S[i] if y<=0 else S[i+1] if y>=H else np.concatenate([S[i][y:],S[i+1][:y]])
    for i in range(len(S)-1):
        M=ticks(SLIDE)
        for j in range(M): a,b=e((j+.5)/M),e((j+1.)/M); n=max(int(abs(b-a)*H/3),1); yield sum(at(i,a+(b-a)*(k+.5)/n) for k in range(n))/n
        for _ in range(ticks(N[i] if i<len(N) else TAIL)): yield S[i+1]
LEN=HEAD+SLIDE*(len(PAGES)+2)+sum(n for *_,n in PAGES)+LAST+TAIL
ENC=['-c:v','libx265','-tag:v','hvc1','-pix_fmt','yuv420p10le','-crf','14','-preset','medium','-x265-params','log-level=error','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']      # 与 render.py 合成正片用的一样，才能不重压直接接上
def pipe(out,enc=ENC): return subprocess.Popen([FF,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-r',f'{FPS:g}','-i','-',*enc,str(out)],stdin=subprocess.PIPE)
put=lambda p,o:p.stdin.write((np.clip(o,0,255)*257+.5).astype('<u2').tobytes())
def join(main,out,enc=ENC,secs=None):
    """正片的最后一帧是全黑，片尾就从黑里开始。正片旁边有 tail.wav（最后一声的余音）就接着放它；没有的话，声音的最后一个采样接得上第一个采样，所以接着开头再放两秒，一边放一边收掉。secs：正片多少秒，不写就去数"""
    main,out=Path(main),Path(out); tail=out.with_name(out.stem+'_尾.mp4'); mv=out.with_name(out.stem+'_正片画面.mp4'); lst=out.with_suffix('.txt'); run=lambda *c:subprocess.run([FF,'-y','-loglevel','error',*c],check=True); probe=lambda *c:subprocess.run(['ffprobe','-v','error',*c,'-of','csv=p=0',str(main)],capture_output=True,text=True,check=True).stdout.strip()
    p=pipe(tail,enc); z=np.zeros((H,W,3),np.float32); [put(p,z) for _ in range(ticks(HEAD))]; [put(p,o) for o in frames()]; p.stdin.close(); assert p.wait()==0
    run('-i',str(main),'-map','0:v','-c','copy',str(mv)); lst.write_text(f"file '{mv.resolve()}'\nfile '{tail.resolve()}'\n",encoding='utf-8'); n=secs or int(probe('-select_streams','v','-count_packets','-show_entries','stream=nb_read_packets').strip(','))/FPS; ring=main.with_name('tail.wav'); wav=main.with_name('score.wav'); src=wav if wav.exists() else main; c=['-f','concat','-safe','0','-i',str(lst)]
    if wav.exists() or probe('-select_streams','a','-show_entries','stream=index'):
        s=RING/30; q='[2:a]asetpts=PTS-STARTPTS[t]' if ring.exists() else f'[b]atrim=0:{s},asetpts=PTS-STARTPTS,afade=t=out:st=0:d={s}:curve=hsin[t]'; c+=['-i',str(src),*(['-i',str(ring)] if ring.exists() else []),'-filter_complex',('[1:a]' if ring.exists() else '[1:a]asplit[a][b];[a]')+f'atrim=0:{n},asetpts=PTS-STARTPTS[m];{q};[m][t]concat=n=2:v=0:a=1,apad=whole_dur={n+LEN/30}[o]','-map','0:v','-map','[o]','-c:a','aac','-b:a','320k']
    run(*c,'-c:v','copy','-tag:v','hvc1','-movflags','+faststart',str(out)); [x.unlink() for x in (lst,mv,tail)]; print('完成',out,f'正片 {n:.2f} 秒，片尾 {LEN/30:.2f} 秒')
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--pages'); ap.add_argument('--video'); ap.add_argument('--join',nargs=2); ap.add_argument('--res',default='1920x1080'); ap.add_argument('--fps',type=float,default=30); ap.add_argument('--lang',choices=('zh','en'),default='zh',help='中文或英文片尾'); a=ap.parse_args(); setup(*map(int,a.res.split('x')),a.fps,lang=a.lang); print(f'片尾共 {LEN/30:.1f} 秒，{len(PAGES)+1} 页')
    if a.pages:
        Path(a.pages).mkdir(parents=True,exist_ok=True); [Image.fromarray(np.maximum(t,l).astype(np.uint8)).save(Path(a.pages)/f'片尾{"英文" if LANG=="en" else ""}_第{i+1}页.png') for i,(t,l) in enumerate(pages())]
    if a.video:
        p=pipe(a.video); [put(p,o) for o in frames()]; p.stdin.close(); p.wait()
    if a.join: join(*a.join)
