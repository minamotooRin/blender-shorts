#!/bin/bash
# 排查闪烁和噪点：扫一遍现有成片的层帧，用改过的代码只重渲出问题的两小段，并排出几段改前改后的小样。现有的成片和层帧只读。
# 用法 bash check_noise.sh 原工作目录 提速目录 输出目录 [30 帧成片] [30 帧层帧目录]
set -u; SRC=$(realpath "$1"); D=$(realpath "$2"); mkdir -p "$3"; N=$(realpath "$3"); REF=${4:-}; RL=${5:-}; T=$(cd "$(dirname "$0")" && pwd); R0=$T/../render.py; PY="nice -n 5 $SRC/.venv/bin/python"; O=$D/film; L=1920x1080_60fps; J=$(( $(nproc)*3/4 ))
export TMPDIR=$D/tmp SHORTS_CACHE=$N/cache SHORTS_DATA=$SRC/films/duishi/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; unset NUMBA_CACHE_DIR; say(){ echo "== $*（$(date '+%H:%M:%S')）"; }
if [ ! -d "$N/cache" ]; then cp -rs "$D/cache" "$N/cache"; rm -rf "$N/cache/numba" "$N/cache/stamps"; mkdir -p "$N/cache/stamps"; cp -L "$D"/cache/stamps/* "$N/cache/stamps/"; fi      # 缓存借来读：新编译、新算的都落在输出目录里，原来那份不动
FF=$($PY -c 'import shutil,importlib; print(shutil.which("ffmpeg") or importlib.import_module("imageio_ffmpeg").get_ffmpeg_exe())')
say 扫闪烁，60 帧层帧; $PY "$T/scan_flicker.py" "$O/$L" --fps 60 --jobs $J --top 30 --out "$N/闪烁_60.txt" 2>"$N/闪烁_报错.txt"
say 量噪点，60 帧; $PY "$T/scan_noise.py" --layers "$O/$L" --film "$O/duishi_$L.mp4" --fps 60 --step 3 --jobs $J --out "$N/噪点_60.csv" 2>/dev/null
if [ -n "$REF" ]; then say 量噪点，30 帧; $PY "$T/scan_noise.py" ${RL:+--layers "$RL"} --film "$REF" --fps 30 --step 3 --jobs $J --out "$N/噪点_30.csv" 2>/dev/null; fi
mkdir -p "$N/old" "$N/new"; ln -sfn "$O/$L" "$N/old/$L"      # 只借来读
for r in 52-57.4 78-80.6; do say "用改过的代码重渲 $r 秒"; $PY "$R0" --res 1920x1080 --fps 60 --out "$N/new" --frames retinal,cascade,rods,neurons --range $r --gpu auto > "$N/渲_$r.log" 2>&1 || tail -5 "$N/渲_$r.log"; done
say 再扫一遍改过的两段; $PY "$T/scan_flicker.py" "$N/new/$L" --fps 60 --jobs $J --top 12 --out "$N/闪烁_改后.txt" 2>/dev/null
asm(){ $PY "$R0" --res 1920x1080 --fps 60 --out "$N/$1" --assemble --range $2 --grain $3 --crf 12 >> "$N/合.log" 2>&1; mv "$N/$1/duishi_${L}_$2s.mp4" "$N/$4.mp4"; }
X="-c:v libx264 -pix_fmt yuv420p -preset slow -movflags +faststart"
say 闪烁小样; for v in "53.9-56 480 蛋白" "78.5-80 480 神经元"; do set -- $v; asm old $1 1 a; asm new $1 1 b; $FF -y -v error -i "$N/a.mp4" -i "$N/b.mp4" -filter_complex "[0]crop=960:1080:$2:0[p];[1]crop=960:1080:$2:0[q];[p][q]hstack" $X -crf 18 "$N/小样_闪烁_$3_左改前_右改后.mp4"; done
say 噪点小样; for t in 24-25.5 45-46.5 100-101.5 168-169.5 205-206.5 250-251.5; do for g in 1 0.35 0; do asm old $t $g g$g; done; $FF -y -v error -i "$N/g1.mp4" -i "$N/g0.35.mp4" -i "$N/g0.mp4" -filter_complex "[0]crop=640:720:640:180[p];[1]crop=640:720:640:180[q];[2]crop=640:720:640:180[r];[p][q][r]hstack=3" $X -crf 14 "$N/小样_噪点_${t}秒_现在_三成半_不加.mp4"; done
rm -f "$N"/[abg]*.mp4; say 完成; ls -l "$N"
