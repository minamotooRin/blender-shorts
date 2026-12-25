"""由 film.json 生成分镜表：python -m shortkit.storyboard films/duishi"""
import json,math,pathlib,sys
S=str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
def num(x): e=math.floor(math.log10(x)+1e-9); m=round(x/10**e,1); return ('' if m==1 else f'{m:g}×')+'10'+str(e).translate(S)
def tm(x): return f'{int(x)//60}:{int(x)%60:02d}'+(f'.{round(x%1*10)}' if x%1>.05 else '')
def main(d):
    d=pathlib.Path(d); J=json.loads((d/'film.json').read_text(encoding='utf-8')); q=J['shots']; H='| 段 | 名称 | 起止 | 帧 | 画面宽度（米） | 画面里发生什么 | 银幕 1 秒 | 依据 |\n'+'| --- '*8+'|'
    o=['# 分镜表',f"全长 {J['seconds']} 秒（{tm(J['seconds'])}），{J['height']}p，{J['fps']} 帧，共 {J['total_frames']} 帧，{len(q)} 段。本表由 `film.json` 生成，`film.json` 是画面、配乐和音效共用的唯一时间表。画面宽度只增不减。“银幕 1 秒”指放映 1 秒，画面里过去多久。"]
    for n,a,b in J['acts']: o.append(f'## {n}（{tm(a)}–{tm(b)}）\n\n'+H+''.join(f"\n| {i+1} | {x['name']} | {tm(x['start'])}–{tm(x['end'])} | {x['frames'][0]}–{x['frames'][1]} | {num(x['width_m'][0])} → {num(x['width_m'][1])} | {x['shows']} | {x['clock']} | {x['basis']} |" for i,x in enumerate(q) if a<=x['start']<b))
    o.append('尾声的后半段是全片唯一一次剪辑：从宇宙全貌回到 0.1 米宽的画面，幼鲸的眼睛。'); (d/'docs'/'storyboard.md').write_text('\n\n'.join(o)+'\n',encoding='utf-8')
if __name__=='__main__': main(sys.argv[1])
