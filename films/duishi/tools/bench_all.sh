#!/bin/bash
# 改代码前后在同一台机器上测速、对画面，得出同机的提速比例。原来的工作目录只读：缓存用符号链接借来，画面、代码和临时文件都放在新目录里，层帧不清不改。
# 用法 bash bench_all.sh 原工作目录 新目录 [改之前的提交]        新目录里要有 new/，是要测的那份代码
# 机器是共用的：每一步开始前记下别人占了多少显卡和处理器，测的过程中每十秒记一次（others.csv）。哪一步别人占得多，那一步的用时就不准
set -u; SRC=$(realpath "$1"); D=$(realpath "$2"); OLD=${3:-origin/duishi-320s}; PY=$SRC/.venv/bin/python; T=films/duishi/tools/bench.py; cd "$D" || exit 1
[ -d old ] || git -C new worktree add -q --detach "$D/old" "$OLD"; git -C old checkout -q --detach "$OLD"
bash new/films/duishi/tools/borrow.sh "$SRC" "$D"
export TMPDIR=$D/tmp SHORTS_CACHE=$D/cache SHORTS_DATA=$SRC/films/duishi/data PYTHONDONTWRITEBYTECODE=1; unset NUMBA_CACHE_DIR
C=$(nproc); g=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l); cycle(){ python3 -c "print(','.join(str(i%$g) for i in range($1)))"; }
N=$((C*4/5)); [ $N -gt 16 ] && N=16; N=$((N/g*g)); [ $N -lt $g ] && N=$g; M=$((N*3/4/g*g)); [ $M -lt $g ] && M=$g; ALL=$(cycle $N); BIG=$(cycle $M); ONE=$(cycle $g)
others(){ local s=0 p; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do case "$(readlink /proc/$p/cwd 2>/dev/null)" in "$D"*) ;; *) s="$s,$p";; esac; done; echo "${s#0}" ; }      # 不在这个目录里的显卡进程都算别人的
load(){ local o; o=$(others); echo "$(date +%s),$(nvidia-smi pmon -c 1 -s u 2>/dev/null | awk -v o=",$o," '$2 ~ /^[0-9]+$/ && index(o,","$2",") && $4 ~ /^[0-9]+$/ {s+=$4} END{print s+0}'),$(echo "$o" | tr ',' '\n' | grep -c '[0-9]'),$(cut -d' ' -f1 /proc/loadavg)"; }
say(){ echo; echo "== $* （$(date +%H:%M:%S)）　别人的显卡进程、合计占用%、机器负载：$(load | cut -d, -f2-)　各卡占用 $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr '\n' ';')"; }
echo '时刻,别人的显卡占用合计%,别人的显卡进程数,一分钟负载' > others.csv; ( while :; do load >> others.csv; sleep 10; done ) & W=$!; trap 'kill $W 2>/dev/null' EXIT
smi(){ nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > "$1" & echo $!; }
use(){ kill "$1"; awk -F, '{a+=$1;n++} END{print "显卡平均利用率 " a/n "%"}' "$2"; }
say 机器; echo "$C 核，$g 块显卡，同时 $N 个进程（4K $M 个）"; free -g | sed -n 2p; df -h "$D" | tail -1; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version --format=csv,noheader; git -C old log -1 --format='改前 %h'; git -C new log -1 --format='改后 %h'
rm -rf keep_old keep_new
say 1080p30，改前; NUMBA_CACHE_DIR=$D/numba_old $PY new/$T --gpu $ALL --repo "$D/old" --keep "$D/keep_old" --limit 600 --out bench_1080_old.json
say 1080p30，改后; p=$(smi gpu_new.csv); $PY new/$T --gpu $ALL --repo "$D/new" --keep "$D/keep_new" --limit 600 --out bench_1080_new.json; use $p gpu_new.csv
say 画面对比; $PY new/$T --diff keep_old keep_new
say 4K120，改前; $PY new/$T --gpu $BIG --res 3840x2160 --fps 120 --n 1 --limit 900 --repo "$D/old" --out bench_4k_old.json
say 4K120，改后; p=$(smi gpu_4k.csv); $PY new/$T --gpu $BIG --res 3840x2160 --fps 120 --n 1 --limit 900 --repo "$D/new" --out bench_4k_new.json; use $p gpu_4k.csv
say 进程数与总速度，1080p; $PY new/$T --repo "$D/new" --curve $((N/2/g*g>0?N/2/g*g:g)),$M,$N --secs 20
say 进程数与总速度，4K; $PY new/$T --repo "$D/new" --res 3840x2160 --fps 120 --curve $((N/2/g*g>0?N/2/g*g:g)),$M --secs 20
say 一格的时间花在哪; for r in 1920x1080 3840x2160; do $PY new/$T --repo "$D/new" --prof --gpu $ONE --res $r --n 2 --limit 400 --keys foam_storm,landing,skin,migration,eye,island,localgroup,coma,arms,galaxy,universe,nursery; done
say 同一时刻，1080p30 对 4K120; $PY new/films/duishi/tools/check_specs.py --gpu $BIG --fps 30,120 --limit 900 --shots "$D/specs"
say 4K120 实渲一秒，再比两种压制; R="$PY new/films/duishi/render.py --res 3840x2160 --fps 120 --range 214-215 --out $D/enc"; FF=$($PY -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())'); rm -rf enc
time $R --frames all --gpu $BIG 2>&1 | tail -1
for e in "x265 4" "x265 16" "nvenc 16" "nvenc 20"; do set -- $e; t=$(date +%s%3N); $R --gpu 0 --assemble --encoder $1 --crf $2 > enc.log 2>&1 || { tail -3 enc.log; continue; }; f=$(ls enc/*.mp4 | grep -v _q | head -1); mv "$f" enc/$1_$2_q.mp4; echo "$1 $2：$(( ($(date +%s%3N)-t)/100 )) 个 0.1 秒，$(du -k enc/$1_$2_q.mp4 | cut -f1) KB"; done
for e in x265_16 nvenc_16 nvenc_20; do [ -e enc/${e}_q.mp4 ] || continue; $FF -hide_banner -i enc/${e}_q.mp4 -i enc/x265_4_q.mp4 -lavfi '[0][1]libvmaf=n_threads=8:n_subsample=4' -f null - 2>&1 | grep -i 'vmaf score' | sed "s/^.*VMAF/$e VMAF/"; $FF -hide_banner -i enc/${e}_q.mp4 -i enc/x265_4_q.mp4 -lavfi psnr -f null - 2>&1 | grep -o 'PSNR y.*'; done
L=$(ls -d "$SRC"/films/duishi/out/v*/1920x1080_30fps 2>/dev/null | sort -V | tail -1)
if [ -n "$L" ]; then say "用已有的层帧合成 60-65 秒和反向放大 310-315 秒，新旧两版比用时和画面（层帧只读）"; for r in 60-65 310-315; do for v in old new; do rm -rf asm_$v; mkdir -p asm_$v; ln -s "$L" asm_$v/1920x1080_30fps; t=$(date +%s%3N); NUMBA_CACHE_DIR=$D/numba_$v $PY $v/films/duishi/render.py --assemble --range $r --out "$D/asm_$v" > asm_$v.log 2>&1 || tail -3 asm_$v.log; echo "$r $v $(( ($(date +%s%3N)-t)/1000 )) 秒"; done; $FF -hide_banner -i asm_new/*.mp4 -i asm_old/*.mp4 -lavfi psnr -f null - 2>&1 | grep -o 'PSNR y.*'; done; fi
say 完; awk -F, 'NR>1{a+=$2;m=$2>m?$2:m;l+=$4;n++} END{print "测速期间别人的显卡占用：平均 " a/n "%（几块卡合计），最高 " m "%；机器平均负载 " l/n}' others.csv
