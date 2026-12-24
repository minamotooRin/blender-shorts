"""缓存与输出目录。默认放在各短片自己的 cache/ 与 out/，可用环境变量 SHORTS_CACHE 改到大容量磁盘。"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
def cache(film):
    p = Path(os.environ.get('SHORTS_CACHE', ROOT / 'films' / film / 'cache')); p.mkdir(parents=True, exist_ok=True); return p
