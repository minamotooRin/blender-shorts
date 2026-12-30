#!/bin/bash
# 只重渲改过的段，其余层帧沿用，整片重新合成，出可循环和带片尾两份。原来的成片和层帧只读。断了重跑同一条命令
# 用法 bash patch_film.sh 原工作目录 旧成片目录 新目录 画幅 帧率 "整段重渲的镜头,…" "只重渲一截的镜头:起-止秒 …"
set -eu; SRC=$(realpath "$1"); OLD=$(realpath "$2"); mkdir -p "$3"; D=$(realpath "$3"); RES=$4; FPS=$5; FULL=$6; PART=${7:-}; T=$(cd "$(dirname "$0")" && pwd); PY="nice -n 5 $SRC/.venv/bin/python"; L=${RES}_${FPS}fps; O=$D/film; LOG=$D/log; mkdir -p "$O/$L" "$LOG"
say(){ echo "== $*（$(date '+%m-%d %H:%M:%S')）"; }
bash "$T/borrow.sh" "$SRC" "$D"; export TMPDIR=$D/tmp SHORTS_CACHE=$D/cache SHORTS_DATA=$SRC/films/duishi/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; unset NUMBA_CACHE_DIR; F=$(dirname "$OLD")/fontconfig/fonts.conf; [ -f "$F" ] && export FONTCONFIG_FILE=$F
R="$PY $T/../render.py --res $RES --fps $FPS --out $O"; $PY "$T/../render.py" --adopt whale_wake,earth_spin
for f in "$OLD"/*.wav; do ln -sfn "$f" "$O/$(basename "$f")"; done
$PY - "$OLD/$L" "$O/$L" "$FPS" "$FULL" "$PART" <<'P'
import sys,os; old,new,fps,full,part=sys.argv[1:]; fps=float(fps); full=full.split(','); part=dict(x.split(':') for x in part.split()); os.makedirs(new,exist_ok=True)
for k in sorted(os.listdir(old)):
    a,b=f'{old}/{k}',f'{new}/{k}'
    if not os.path.isdir(a) or k in full: continue
    if k not in part:
        if not os.path.lexists(b): os.symlink(a,b)
        continue
    u,v=[float(x) for x in part[k].split('-')]; os.makedirs(b,exist_ok=True)
    for f in os.listdir(a):
        if f.endswith('.exr') and not u<=(int(f[:-4])+.5)/fps<v and not os.path.lexists(f'{b}/{f}'): os.symlink(f'{a}/{f}',f'{b}/{f}')
P
K=$FULL; for x in $PART; do K=$K,${x%%:*}; done
for i in 1 2 3; do say "重渲 $K，第 $i 次"; $R --frames "$K" --gpu auto >> "$LOG/渲.log" 2>&1 && break; tail -4 "$LOG/渲.log"; [ $i = 3 ] && exit 1; sleep 30; done
say 合成; $R --assemble --credits > "$LOG/合.log" 2>&1 || { tail -5 "$LOG/合.log"; exit 1; }
if grep -q 注意 "$LOG/合.log"; then grep 注意 "$LOG/合.log" | head; echo 缺层帧，停; exit 1; fi
M=$O/duishi_$L; J=$(( $(nproc)*3/4 )); say 核对
$PY "$T/scan_flicker.py" "$M.mp4" --fps $FPS --jobs $J --top 40 --out "$LOG/闪烁_成片.txt" > /dev/null 2>&1 || echo 闪烁没扫成
$PY "$T/scan_noise.py" --layers "$O/$L" --film "$M.mp4" --fps $FPS --step 3 --jobs $J --out "$LOG/噪点.csv" > /dev/null 2>&1 || echo 噪点没量成
$PY "$T/check_film.py" "$OLD/duishi_$L.mp4" "$M.mp4" > "$LOG/与上一版.txt" 2>&1 || echo 没比成
$PY "$T/scan_pops.py" "$M.mp4" --fps $FPS > "$LOG/突变.txt" 2> "$LOG/突变_报错.txt" || echo 突变没扫成
say 完成; ls -l "$O"/*.mp4
