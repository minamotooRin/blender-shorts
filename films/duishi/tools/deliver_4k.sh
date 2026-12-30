#!/bin/bash
# 出 4K 120 帧，只交带片尾的，中文、英文片尾各一份。断了重跑同一条命令，做过的步骤不重做。原工作目录、以前的成片和层帧都只读
# 用法 bash deliver_4k.sh 原工作目录 以前的成片目录 新目录 看过的1080p30成片 [只做到哪一步：试渲]
# 步骤：逐段和 1080p 比同一时刻的画面 → 试几种进程数 → 试渲十几小段，扫闪动、噪点、突变 → 全片 → 整片解码、扫闪动和噪点、和看过的一版比
# 海面、鲸、地球每个像素取四个点（--super）。层帧留着不清，约 540 GB
set -eu; SRC=$(realpath "$1"); OLD=$(realpath "$2"); mkdir -p "$3"; D=$(realpath "$3"); REF=$(realpath "$4"); UNTIL=${5:-}; T=$(cd "$(dirname "$0")" && pwd); PY="nice -n 5 $SRC/.venv/bin/python"; RES=3840x2160; FPS=120; O=$D/film; LOG=$D/log; L=${RES}_${FPS}fps_super; mkdir -p "$O" "$LOG"
say(){ echo "== $*（$(date '+%m-%d %H:%M:%S')）　空着的磁盘 $(df -h "$D" | awk 'NR==2{print $4}')"; }
bash "$T/borrow.sh" "$SRC" "$D"; export TMPDIR=$D/tmp SHORTS_CACHE=$D/cache SHORTS_DATA=$SRC/films/duishi/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; unset NUMBA_CACHE_DIR; F=$(dirname "$OLD")/fontconfig/fonts.conf; [ -f "$F" ] && export FONTCONFIG_FILE=$F
$PY "$T/../render.py" --adopt whale_wake,earth_spin; for f in score tail; do ln -sfn "$OLD/$f.wav" "$O/$f.wav"; done
R="$PY $T/../render.py --res $RES --fps $FPS --super --out $O"; g=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l); cyc(){ python3 -c "print(','.join(str(i%$g) for i in range($1)))"; }; C=$(( $(nproc)*3/4 ))
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
if [ ! -e "$LOG/规格.ok" ]; then
    say 片尾静帧; for v in zh en; do $PY "$T/../credits/credits.py" --pages "$D/片尾" --res $RES --lang $v; done
    say "同一时刻，1080p 对 4K"; SHORTS_SUPER=1 $PY "$T/check_specs.py" --gpu "$(cyc $((g*2)))" --fps 30,120 --at .15,.5,.85 --limit 1500 --shots "$D/specs" 2>&1 | tee "$LOG/规格.txt"
    grep -q '没查成的：没有' "$LOG/规格.txt" || { echo '有的段没查成，停'; exit 1; }
    awk '{for(i=2;i<=4;i++) if($i ~ /^[+-][0-9.]+%$/){v=$i; gsub(/[+%-]/,"",v); if(v+0>5){print "明暗差超过 5%："$0; b=1; break}}} END{exit b}' "$LOG/规格.txt" || { echo 停; exit 1; }; touch "$LOG/规格.ok"
fi
if [ ! -s "$LOG/进程数" ]; then
    say 进程数与总速度; SHORTS_SUPER=1 $PY "$T/bench.py" --res $RES --fps $FPS --curve $((g*2)),$((g*3)),$((g*4)) --secs 45 --limit 1500 2>&1 | tee "$LOG/进程数.txt"
    $PY - "$LOG/进程数.txt" > "$LOG/进程数" <<'P'
import re,sys
B=[(float(m[2]),int(m[1])) for l in open(sys.argv[1]) if '没起来' not in l and (m:=re.match(r'\s*(\d+) 个进程：全片约\s*([\d.]+) 分钟',l))]; print(min(B)[1] if B else 8)
P
fi
N=$(cat "$LOG/进程数"); G=$(cyc "$N"); say "用 $N 个进程"
if [ ! -e "$LOG/试渲.ok" ]; then
    for r in 2.4-3 10.6-11 28-28.7 54.4-55.8 78.8-80.2 92-92.4 97-97.4 110.2-110.6 123-123.4 130.4-130.8 148-148.4 157-157.6 176-176.6 191-191.4 214-214.4 240-240.4 268-268.4 290-290.4 308-308.4 318.4-318.8; do
        say "试渲 $r 秒"; w=--range; [ "${r%%.*}" -ge 307 ] && [ "${r%%.*}" -lt 317 ] && w=--need
        $R --frames all $w $r --gpu "$G" > "$LOG/试渲_$r.log" 2>&1 || { tail -5 "$LOG/试渲_$r.log"; exit 1; }
        $R --assemble --range $r >> "$LOG/试渲_$r.log" 2>&1 || { tail -5 "$LOG/试渲_$r.log"; exit 1; }; grep 注意 "$LOG/试渲_$r.log" && exit 1
        M=$O/duishi_${L}_${r}s.mp4; ls -l "$M" | awk '{print $5/1e6" MB"}'; $PY "$T/scan_pops.py" "$M" --fps $FPS --out "$LOG/突变_$r" 2>/dev/null | grep -vE '^已查|^结果' | head -4 || true
        case $r in 54.4-55.8|78.8-80.2) $PY "$T/scan_flicker.py" "$M" --fps $FPS --start "${r%-*}" --jobs $C --top 8 --out "$LOG/闪烁_$r.txt" > /dev/null; head -8 "$LOG/闪烁_$r.txt";; esac
    done
    awk '/cascade|neurons/{for(i=1;i<=NF;i++) if($i=="明暗差"){split($(i+1),a,"/"); if(a[1]+0>8){print "还在闪："$0; b=1}}} END{exit b}' "$LOG/闪烁_54.4-55.8.txt" "$LOG/闪烁_78.8-80.2.txt" || { echo 停; exit 1; }; touch "$LOG/试渲.ok"
fi
[ "$UNTIL" = 试渲 ] && { say 到试渲为止; exit 0; }
M=$O/duishi_$L
for i in 1 2 3; do say "全片，第 $i 次"; $R --frames all --gpu "$G" --assemble --stream --credits zh,en >> "$LOG/全片.log" 2>&1 && break; tail -4 "$LOG/全片.log"; [ $i = 3 ] && exit 1; sleep 60; done
if grep -q 注意 "$LOG/全片.log"; then grep 注意 "$LOG/全片.log" | head; echo 缺层帧，停; exit 1; fi
say 核对; K=${M}_credits_zh.mp4; FF=$($PY -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
$FF -hide_banner -nostdin -v error -i "$K" -f null - > "$LOG/解码.txt" 2>&1 || true; [ -s "$LOG/解码.txt" ] && { echo 解码有报错; head -5 "$LOG/解码.txt"; } || echo 整片解码没有报错
for f in "$K" "${M}_credits_en.mp4"; do $FF -hide_banner -i "$f" 2>&1 | grep -E "Duration|Stream" || true; done
for f in "$OLD"/duishi_1920x1080_60fps_credits.mp4 "$K" "${M}_credits_en.mp4"; do $FF -nostdin -v error -i "$f" -vn -f s16le -ar 48000 -ac 2 - | sha256sum | sed "s#-#声音 $(basename "$f")#"; done
$PY "$T/scan_flicker.py" "$O/$L" --fps $FPS --jobs $C --top 40 --out "$LOG/闪烁_层帧.txt" > /dev/null 2> "$LOG/闪烁_报错.txt" || echo 闪烁没扫成
$PY "$T/scan_noise.py" --layers "$O/$L" --film "$M.mp4" --fps $FPS --step 3 --jobs $((C/2)) --out "$LOG/噪点.csv" > /dev/null 2> "$LOG/噪点_报错.txt" || echo 噪点没量成
$PY "$T/check_film.py" "$REF" "$M.mp4" > "$LOG/与看过的一版.txt" 2>&1 || echo 没比成
$PY "$T/scan_pops.py" "$M.mp4" --fps $FPS > "$LOG/突变.txt" 2> "$LOG/突变_报错.txt" || echo 突变没扫成
say 完成; ls -l "$O"/*.mp4; du -sh "$O/$L"
