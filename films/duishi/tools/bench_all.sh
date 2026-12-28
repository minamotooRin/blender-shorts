#!/bin/bash
# 改代码前后在同一台机器上测速、对画面。原来的工作目录只读：缓存用符号链接借来，画面、代码和临时文件都放在新目录里，层帧不清不改。
# 用法 bash bench_all.sh 原工作目录 新目录 [改之前的提交]        新目录里要有 new/，是要测的那份代码
set -u; SRC=$(realpath "$1"); D=$(realpath "$2"); OLD=${3:-origin/duishi-320s}; PY=$SRC/.venv/bin/python; T=films/duishi/tools/bench.py; cd "$D" || exit 1
[ -d old ] || git -C new worktree add -q --detach "$D/old" "$OLD"; git -C old checkout -q --detach "$OLD"
[ -d cache ] || cp -rs "$SRC/films/duishi/cache" cache
export SHORTS_CACHE=$D/cache SHORTS_DATA=$SRC/films/duishi/data PYTHONDONTWRITEBYTECODE=1; unset NUMBA_CACHE_DIR; G16=0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3
say(){ echo; echo "== $* （$(date +%H:%M:%S)）"; }
smi(){ nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > "$1" & echo $!; }
use(){ kill "$1"; awk -F, '{a+=$1;n++} END{print "显卡平均利用率 " a/n "%"}' "$2"; }
say 机器; nproc; free -g | sed -n 2p; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; git -C old log -1 --format='改前 %h'; git -C new log -1 --format='改后 %h'
rm -rf keep_old keep_new
say 1080p30，改前; NUMBA_CACHE_DIR=$D/numba_old $PY new/$T --gpu $G16 --repo "$D/old" --keep "$D/keep_old" --limit 400 --out bench_1080_old.json
say 1080p30，改后; p=$(smi gpu_new.csv); $PY new/$T --gpu $G16 --repo "$D/new" --keep "$D/keep_new" --limit 400 --out bench_1080_new.json; use $p gpu_new.csv
say 画面对比; $PY new/$T --diff keep_old keep_new
say 进程数与总速度，1080p; $PY new/$T --repo "$D/new" --curve 8,12,16,20,24 --secs 20
say 进程数与总速度，4K; $PY new/$T --repo "$D/new" --res 3840x2160 --fps 120 --curve 8,12,16 --secs 30
say 一格的时间花在哪; for r in 1920x1080 3840x2160; do $PY new/$T --repo "$D/new" --prof --gpu 0,1,2,3 --res $r --n 2 --keys foam_storm,landing,skin,migration,eye,island,localgroup,coma,arms,galaxy,universe,wall_void; done
say 4K120，改后; p=$(smi gpu_4k.csv); $PY new/$T --gpu 0,1,2,3,0,1,2,3,0,1,2,3 --res 3840x2160 --fps 120 --n 2 --limit 420 --repo "$D/new" --out bench_4k_new.json; use $p gpu_4k.csv
say 完
