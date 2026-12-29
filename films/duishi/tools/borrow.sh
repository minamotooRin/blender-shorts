#!/bin/bash
# 在新目录里借用原工作目录的缓存：大文件用符号链接，只读；标记真拷一份，临时文件也放新目录里，原来那份一个字节都不会动。重复跑没有关系
# 用法 bash borrow.sh 原工作目录 新目录
set -eu; S=$(realpath "$1")/films/duishi/cache; D=$(realpath "$2"); cd "$D"
if [ -d cache ]; then ( cd "$S"; find . -path ./numba -prune -o -path ./stamps -prune -o -type f -print ) | while read -r f; do [ -e "cache/$f" ] || { mkdir -p "cache/$(dirname "$f")"; ln -sfn "$S/$f" "cache/$f"; }; done      # 后来添的
else cp -rs "$S" cache; rm -rf cache/numba; fi
[ -L cache/stamps ] && rm cache/stamps; [ -d cache/stamps ] && find cache/stamps -type l -delete; mkdir -p cache/stamps tmp; cp -L "$S"/stamps/* cache/stamps/
