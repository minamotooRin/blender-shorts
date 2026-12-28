"""缓存与输出目录。默认放在各短片自己的 cache/ 与 out/，可用环境变量 SHORTS_CACHE 改到大容量磁盘。"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
def cache(film):
    p = Path(os.environ.get('SHORTS_CACHE', ROOT / 'films' / film / 'cache')); p.mkdir(parents=True, exist_ok=True); return p
def shots(folder):
    """某部短片 shots/ 下按尺度分的各个子目录，加进 sys.path 以后，镜头脚本之间仍按文件名互相导入"""
    return [str(p) for p in sorted((Path(folder)/'shots').iterdir()) if p.is_dir() and p.name[0] not in '_.']
