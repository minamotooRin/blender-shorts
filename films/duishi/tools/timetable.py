#!/usr/bin/env python3
"""按 film.json 里的变焦曲线，把每一段的起止时刻、帧号和四幕的分界写回 film.json，供配乐和分镜表读取。渲染不看这几个字段，它自己算。
  python films/duishi/tools/timetable.py            刷新并打印"""
import json, sys; from pathlib import Path
HERE=Path(__file__).resolve().parent.parent; sys.path[:0]=[str(HERE.parent.parent)]
from shortkit.stage import Film
F=Film(HERE); p=HERE/'film.json'; J=json.load(open(p,encoding='utf-8')); fps=J['fps']
for q in J['shots']: k=F.key[q['key']]; q['start'],q['end'],q['frames']=round(k['t0'],3),round(k['t1'],3),[round(k['t0']*fps),round(k['t1']*fps)-1]; print(f"{k['no']:>2} {int(k['t0']//60)}:{k['t0']%60:05.2f}–{int(k['t1']//60)}:{k['t1']%60:05.2f} {q['name']}")
J['seconds'],J['total_frames']=F.seconds,round(F.seconds*fps); t=lambda k:round(F.key[k]['t0'],1)
J['acts']=[['第一幕 无色',0,t('colour')],['第二幕 有光',t('colour'),t('moon')],['第三幕 无垠',t('moon'),t('localgroup')],['第四幕 归一',t('localgroup'),F.turn],['回到开头',F.turn,F.seconds]]
s=json.dumps(J,ensure_ascii=False,indent=1); import re
s=re.sub(r'\[\s+(-?[\d.e+-]+),\s+(-?[\d.e+-]+)\s+\]',r'[\1, \2]',s); p.write_text(s+'\n',encoding='utf-8')
