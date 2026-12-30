#!/bin/bash
# 出一版成片：可循环的一份，带片尾的一份。断了重跑同一条命令，接着渲、接着合。原工作目录只读。
# 用法 bash deliver.sh 原工作目录 新目录 画幅 帧率 [看过的 1080p30 成片]        新目录里要有 new/，是要用的那份代码；成片在 新目录/film/
# 步骤：先抽十几小段连着渲，查闪烁；再把每一段从第一帧到最后一帧密密地抽着渲一遍小图，查报错和坏点，新目录里有 old/（改之前的代码）就逐帧对画面；都没有问题再渲全片（画幅大于 1080p 时压好一段就清掉它的层帧）；最后和看过的那一版从头比到尾，再查一遍一帧之内的突变
set -u; SRC=$(realpath "$1"); D=$(realpath "$2"); RES=$3; FPS=$4; REF=${5:-}; PY="nice -n 5 $SRC/.venv/bin/python"; cd "$D" || exit 1; T=new/films/duishi/tools
bash $T/borrow.sh "$SRC" "$D"; O=$D/film; mkdir -p "$O"; L=$O/log_${RES}_$FPS; mkdir -p "$L"
export TMPDIR=$D/tmp SHORTS_CACHE=$D/cache SHORTS_DATA=$SRC/films/duishi/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; unset NUMBA_CACHE_DIR; [ -f "$D/fontconfig/fonts.conf" ] && export FONTCONFIG_FILE=$D/fontconfig/fonts.conf      # 机器上没有中文字体时，片尾用这份配置指到的字体
R="$PY new/films/duishi/render.py --res $RES --fps $FPS --out $O"; say(){ echo "== $* （$(date '+%m-%d %H:%M:%S')）　空着的磁盘 $(df -h "$D" | awk 'NR==2{print $4}')"; }
for f in score:duishi_score_v5:3288e017f237e1f4f78489399f2f7ac70e2c8852db1cb99138f7577fe034a5a7 tail:duishi_tail_v5:a09489b46a4abfeabbcd02ee045ca56de0051cada9c67291e1f91ac41403a7d5; do IFS=: read -r n s h <<< "$f"; [ -s "$O/$n.wav" ] || git -C new show "origin/duishi-score:$s.wav" > "$O/$n.wav"; echo "$h  $O/$n.wav" | sha256sum -c --quiet || { echo "$n.wav 校验不符，停"; exit 1; }; done
$PY new/films/duishi/render.py --adopt whale_wake,earth_spin      # 这两份的脚本改快了，算出来的东西没变
if [ ! -e "$L/试渲.ok" ]; then
    for r in 0-0.4 2.2-2.6 10.4-10.8 24-24.4 65.7-66.1 96.1-96.5 110.2-110.6 125.8-126.2 137-137.4 146-146.4 176-176.4 195-195.4 203-203.4 217-217.4 240-240.4 262-262.4 300-300.4 316.3-316.7 319.6-320; do
        say "试渲 $r 秒"; $R --frames all --range $r --gpu auto > "$L/试渲_$r.log" 2>&1 || { tail -5 "$L/试渲_$r.log"; exit 1; }
        $R --assemble --range $r >> "$L/试渲_$r.log" 2>&1 || { tail -5 "$L/试渲_$r.log"; exit 1; }; grep -E '^  第' "$L/试渲_$r.log" | head -5; $PY $T/scan_pops.py "$O/duishi_${RES}_${FPS}fps_${r}s.mp4" --fps $FPS --out "$L/突变_$r" 2>/dev/null | grep -vE '^已查|^结果' | head -6
    done; touch "$L/试渲.ok"
fi
if [ ! -e "$L/细扫.ok" ]; then
    n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l); G=$(python3 -c "print(','.join(str(i%$n) for i in range(min(16,max($n,$(nproc)*4//5)))))"); rm -rf "$D/sweep_new" "$D/sweep_old"
    say "细扫，每段从头到尾"; $PY $T/bench.py --sweep 40 --res 480x270 --fps $FPS --gpu $G --limit 1800 --keep "$D/sweep_new" 2>&1 | tee "$L/细扫.txt"
    grep -q '出错的帧 0，有坏点的帧 0；没扫成的段：没有' "$L/细扫.txt" || { echo '细扫有问题，停'; exit 1; }
    if [ -d old ]; then say "细扫，改之前的代码"; NUMBA_CACHE_DIR=$D/numba_old $PY $T/bench.py --sweep 40 --res 480x270 --fps $FPS --gpu $G --limit 3000 --keep "$D/sweep_old" --repo "$D/old" 2>&1 | tee "$L/细扫_改前.txt"; $PY $T/bench.py --diff "$D/sweep_old" "$D/sweep_new" > "$L/细扫_对比.txt"; grep -E '←|只有一边|超过一级' "$L/细扫_对比.txt" | tail -40; tail -1 "$L/细扫_对比.txt" | grep -q '： 0$' || { echo '有画面差过一级，停'; exit 1; }; fi
    touch "$L/细扫.ok"
fi
S=; [ "$RES" = 1920x1080 ] || S=--scrap
for i in 1 2 3; do say "全片，第 $i 次"; $R --frames all --gpu auto --assemble --stream $S --credits >> "$L/全片.log" 2>&1 && break; tail -4 "$L/全片.log"; [ $i = 3 ] && exit 1; sleep 60; done
M=$O/duishi_${RES}_${FPS}fps; say 核对; grep -E '注意|出错' "$L/全片.log" | tail -5
$PY - "$M.mp4" "${M}_credits.mp4" <<'P'
import cv2, sys, os
for p in sys.argv[1:]: q=cv2.VideoCapture(p); n,f=q.get(7),q.get(5); print(os.path.basename(p),f'{int(q.get(3))}x{int(q.get(4))} {f:g} 帧/秒 {int(n)} 帧 {n/f:.3f} 秒 {os.path.getsize(p)/1e9:.2f} GB'); a=q.read()[1]; q.set(1,n-1); b=q.read()[1]; print('  首帧最亮',a.max(),'末帧最亮',None if b is None else b.max())
P
[ -n "$REF" ] && $PY $T/check_film.py "$REF" "$M.mp4" | tee "$L/与看过的一版.txt"
$PY $T/scan_pops.py "$M.mp4" --fps $FPS > "$L/突变_全.txt" 2> "$L/突变_报错.txt" || tail -3 "$L/突变_报错.txt"; grep -v '^已查' "$L/突变_全.txt" | head -45 | tee "$L/突变.txt"; say 完成      # 先写进文件再截取：直接接 head，它读够就关，扫描会半路断掉
