#!/bin/bash
# 改代码前后在同一台机器上测速、对画面。原来的工作目录只读：缓存用符号链接借来，画面、代码和临时文件都放在新目录里，层帧不清不改。
# 用法 bash bench_all.sh 原工作目录 新目录 [改之前的提交]        新目录里要有 new/，是要测的那份代码
set -u; SRC=$(realpath "$1"); D=$(realpath "$2"); OLD=${3:-origin/duishi-320s}; PY=$SRC/.venv/bin/python; T=films/duishi/tools/bench.py; cd "$D" || exit 1
[ -d old ] || git -C new worktree add -q --detach "$D/old" "$OLD"; git -C old checkout -q --detach "$OLD"
[ -d cache ] || cp -rs "$SRC/films/duishi/cache" cache
rm -rf cache/stamps cache/numba; cp -rL "$SRC/films/duishi/cache/stamps" cache/stamps      # 标记要真拷一份：符号链接会让写标记写回原处
mkdir -p tmp; export TMPDIR=$D/tmp      # 临时文件不占系统盘
export SHORTS_CACHE=$D/cache SHORTS_DATA=$SRC/films/duishi/data PYTHONDONTWRITEBYTECODE=1; unset NUMBA_CACHE_DIR; G16=0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3
say(){ echo; echo "== $* （$(date +%H:%M:%S)）"; }
smi(){ nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > "$1" & echo $!; }
use(){ kill "$1"; awk -F, '{a+=$1;n++} END{print "显卡平均利用率 " a/n "%"}' "$2"; }
say 机器; nproc; free -g | sed -n 2p; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; git -C old log -1 --format='改前 %h'; git -C new log -1 --format='改后 %h'
rm -rf keep_old keep_new
say 1080p30，改前; NUMBA_CACHE_DIR=$D/numba_old $PY new/$T --gpu $G16 --repo "$D/old" --keep "$D/keep_old" --limit 400 --out bench_1080_old.json
say 1080p30，改后; p=$(smi gpu_new.csv); $PY new/$T --gpu $G16 --repo "$D/new" --keep "$D/keep_new" --limit 400 --out bench_1080_new.json; use $p gpu_new.csv
say 画面对比; $PY new/$T --diff keep_old keep_new
say 进程数与总速度，1080p; $PY new/$T --repo "$D/new" --curve 8,12,16,20 --secs 20
say 进程数与总速度，4K; $PY new/$T --repo "$D/new" --res 3840x2160 --fps 120 --curve 8,12,16 --secs 20
say 一格的时间花在哪; for r in 1920x1080 3840x2160; do $PY new/$T --repo "$D/new" --prof --gpu 0,1,2,3 --res $r --n 2 --keys foam_storm,landing,skin,migration,eye,island,localgroup,coma,arms,galaxy,universe,wall_void; done
say 4K120，改后; p=$(smi gpu_4k.csv); $PY new/$T --gpu 0,1,2,3,0,1,2,3,0,1,2,3 --res 3840x2160 --fps 120 --n 2 --limit 420 --repo "$D/new" --out bench_4k_new.json; use $p gpu_4k.csv
say 4K 每像素四个点; SHORTS_SUPER=1 $PY new/$T --repo "$D/new" --gpu 0,1,2,3 --res 3840x2160 --fps 120 --n 2 --limit 420 --keys whales,skin,ocean,storm,airglow,moon,island,migration,earth
say 同一时刻，1080p 对 4K; $PY new/films/duishi/tools/check_specs.py --gpu $G16 --shots "$D/specs"
say 4K120 实渲两秒，再比两种压制; R="$PY new/films/duishi/render.py --res 3840x2160 --fps 120 --range 214-216 --out $D/enc"; FF=$($PY -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())'); rm -rf enc
time $R --frames all --gpu 0,1,2,3,0,1,2,3,0,1,2,3 2>&1 | tail -1
for e in "x265 4" "x265 16" "nvenc 16" "nvenc 20"; do set -- $e; t=$(date +%s%3N); $R --gpu 0 --assemble --encoder $1 --crf $2 > enc.log 2>&1 || tail -3 enc.log; f=$(ls enc/*.mp4 | grep -v _q | head -1); mv "$f" enc/$1_$2_q.mp4; echo "$1 $2：$(( ($(date +%s%3N)-t)/100 )) 个 0.1 秒，$(du -m enc/$1_$2_q.mp4 | cut -f1) MB"; done
for e in x265_16 nvenc_16 nvenc_20; do $FF -hide_banner -i enc/${e}_q.mp4 -i enc/x265_4_q.mp4 -lavfi '[0][1]libvmaf=n_threads=16:n_subsample=4:feature=name=psnr' -f null - 2>&1 | grep -i 'vmaf score' | sed "s/^.*VMAF/$e VMAF/"; $FF -hide_banner -i enc/${e}_q.mp4 -i enc/x265_4_q.mp4 -lavfi psnr -f null - 2>&1 | grep -o 'PSNR y.*'; done
L=$(ls -d "$SRC"/films/duishi/out/v*/1920x1080_30fps 2>/dev/null | sort -V | tail -1)
if [ -n "$L" ]; then say "用 $L 的层帧合成反向放大 310-315 秒，新旧两版比画面（层帧只读）"; for v in old new; do rm -rf asm_$v; mkdir -p asm_$v; ln -s "$L" asm_$v/1920x1080_30fps; e=; [ $v = old ] && e=$D/numba_old || e=$D/numba_new; t=$(date +%s%3N); NUMBA_CACHE_DIR=$e $PY $v/films/duishi/render.py --assemble --range 310-315 --out "$D/asm_$v" > asm_$v.log 2>&1 || tail -3 asm_$v.log; echo "$v $(( ($(date +%s%3N)-t)/1000 )) 秒"; done
$FF -hide_banner -i asm_new/*.mp4 -i asm_old/*.mp4 -lavfi psnr -f null - 2>&1 | grep -o 'PSNR y.*'; fi
say 完
