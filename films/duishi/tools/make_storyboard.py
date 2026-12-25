"""由 film.json 生成 docs/storyboard.md。改过时间表后运行一次。"""
import json; from pathlib import Path
D=Path(__file__).resolve().parents[1]; d=json.load(open(D/'film.json',encoding='utf-8')); m=lambda t:f'{t//60}:{t%60:02d}'
def e(x): 
    a,b=f'{x:.1e}'.split('e'); a=a.rstrip('0').rstrip('.'); p=str(int(b)).translate(str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹')); return ('' if a=='1' else a+'×')+'10'+p
o=['# 分镜表','',f"全长 {d['seconds']} 秒（{m(d['seconds'])}），{d['height']}p，{d['fps']} 帧，共 {d['total_frames']} 帧，{len(d['shots'])} 段。本表由 `film.json` 生成，`film.json` 是画面、配乐和音效共用的唯一时间表。“银幕 1 秒”指放映 1 秒相当于现场过去多久。",'']
for a,x,y in d['acts']:
    o+=[f'## {a}（{m(x)}–{m(y)}）','','| 段 | 名称 | 起止 | 帧 | 画面宽度（米） | 现场演出 | 银幕 1 秒 | 依据 |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    o+=[f"| {s['no']} | {s['name']} | {m(s['start'])}–{m(s['end'])} | {s['frames'][0]}–{s['frames'][1]} | {e(s['width_m'][0])} → {'半个天空' if s['key']=='universe' else e(s['width_m'][1])} | {s['action']} | {s['clock']} | {s['basis']} |" for s in d['shots'] if x<=s['start']<y]+['']
o+=['尾声的后半段是全片唯一一次剪辑：从宇宙全貌回到 0.1 米宽的画面，幼鲸的眼睛。']
(D/'docs/storyboard.md').write_text('\n'.join(o)+'\n',encoding='utf-8')
