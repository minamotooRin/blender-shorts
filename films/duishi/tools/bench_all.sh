#!/bin/bash
# 改代码前后在同一台机器上测速、对画面。原来的工作目录只读：缓存用符号链接借来，画面、代码和临时文件都放在新目录里，层帧不清不改。
# 用法 bash bench_all.sh 原工作目录 新目录 [改之前的提交]        新目录里要有 new/，是要测的那份代码
set -u; SRC=$(realpath "$1"); D=$(realpath "$2"); OLD=${3:-origin/duishi-320s}; PY=$SRC/.venv/bin/python; T=films/duishi/tools/bench.py; cd "$D" || exit 1
[ -d old ] || git -C new worktree add -q --detach "$D/old" "$OLD"
[ -d cache ] || cp -rs "$SRC/films/duishi/cache" cache
export SHORTS_CACHE=$D/cache SHORTS_DATA=$SRC/films/duishi/data PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=$D/numba
say(){ echo; echo "== $* （$(date +%H:%M:%S)）"; }
say 机器; nproc; free -g | sed -n 2p; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; git -C old log -1 --format='改前 %h'; git -C new log -1 --format='改后 %h'
say 磁盘; dd if=/dev/zero of=t.bin bs=16M count=128 conv=fsync 2>&1 | tail -1; dd if=t.bin of=/dev/null bs=16M iflag=direct 2>&1 | tail -1; rm -f t.bin
[ -e cache/earth_spin.npz ] || { say 补算地球自转小图; (cd old/films/duishi && CUDA_VISIBLE_DEVICES=0 $PY shots/5_solar/solar.py "$D/cache/earth_spin.npz" 2>&1 | tail -2); }
smi(){ nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > "$1" & echo $!; }
for v in old new; do say "1080p30，$v"; p=$(smi gpu_$v.csv); $PY new/$T --gpu auto --repo "$D/$v" --keep "$D/keep_$v" --out bench_1080_$v.json; kill $p; awk -F, '{a+=$1;n++} END{print "显卡平均利用率 " a/n "%"}' gpu_$v.csv; done
say 画面对比; $PY new/$T --diff keep_old keep_new
say '4K120，new'; p=$(smi gpu_4k.csv); $PY new/$T --gpu auto --res 3840x2160 --fps 120 --n 2 --limit 420 --repo "$D/new" --out bench_4k_new.json; kill $p; awk -F, '{a+=$1;n++} END{print "显卡平均利用率 " a/n "%"}' gpu_4k.csv
L=$(ls -d "$SRC"/films/duishi/out/v*/1920x1080_30fps 2>/dev/null | tail -1)
if [ -n "$L" ]; then for v in old new; do mkdir -p asm_$v; ln -sfn "$L" asm_$v/1920x1080_30fps; r=60-110; [ $v = old ] && r=60-61; say "合成 $v，$r 秒"; time $PY $v/films/duishi/render.py --gpu cpu --assemble --range $r --out "$D/asm_$v" 2>&1 | grep -v '^ ' | tail -4; done; fi
say 完
