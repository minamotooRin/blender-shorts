"""由 film.json 生成 docs/storyboard.md。改过时间表后运行一次。"""
import json; from pathlib import Path
D=Path(__file__).resolve().parents[1]; d=json.load(open(D/'film.json',encoding='utf-8')); m=lambda t:f'{int(round(t*10))//600}:{int(round(t*10))%600/10:04.1f}'
def e(x):
    a,b=f'{x:.1e}'.split('e'); a=a.rstrip('0').rstrip('.'); p=str(int(b)).translate(str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹')); return ('' if a=='1' else a+'×')+'10'+p
def clock(x): # 1e-43 秒 → 10⁻⁴³ 秒
    a,*b=x.split(' ')
    try: return ' '.join([e(float(a)) if 'e' in a else a]+b)
    except ValueError: return x
c=d['curve']; o=['# 分镜表','',f"全长 {d['seconds']} 秒，{d['height']}p，{d['fps']} 帧，共 {d['total_frames']} 帧，{len(d['shots'])} 段。本表由 `film.json` 生成，`film.json` 是画面、配乐和音效共用的唯一时间表。",'',
 f"先用 {c['forward']+c.get('linger',{}).get('seconds',0)} 秒一路拉远，画面宽度只增不减；宇宙全貌定格 {c['hold']} 秒；再用 {c['back']['seconds']} 秒放大，穿过前面的每一个尺度，最后和开头一样回到全黑。“银幕 1 秒”指放映 1 秒，画面里过去多久。",'']
for i,(a,x,y) in enumerate(d['acts']):
    o+=[f'## {a}（{m(x)}–{m(y)}）','','| 段 | 名称 | 起止 | 帧 | 画面宽度（米） | 画面里发生什么 | 银幕 1 秒 | 依据 |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    o+=[f"| {n} | {s['name']} | {m(s['start'])}–{m(s['end'])} | {s['frames'][0]}–{s['frames'][1]} | {e(s['width_m'][0])} → {e(s['width_m'][1])} | {s['shows']} | {clock(s['clock'])} | {s['basis']} |" for n,s in enumerate(d['shots'],1) if x-.02<=s['start']<y-.02]+['']
(D/'docs/storyboard.md').write_text('\n'.join(o).rstrip()+'\n',encoding='utf-8')
