"""下载父岛一带的真实地形（AWS 开放数据 Terrain Tiles，terrarium 编码；陆地主要来自 SRTM，海底来自 ETOPO1/GEBCO，出处见 docs/data.md）。
存成 cache/chichijima_dem.npz：z 高程（米），x、y 相对父岛鲸所在点的距离（米）。
用法 python tools/fetch_terrain.py"""
import sys; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import numpy as np, cv2, urllib.request
from shortkit.paths import cache
LAT,LON=27.05,142.15; B='https://s3.amazonaws.com/elevation-tiles-prod/terrarium/'
def tile(z,x,y):
    a=cv2.imdecode(np.frombuffer(urllib.request.urlopen(f'{B}{z}/{x}/{y}.png',timeout=60).read(),np.uint8),cv2.IMREAD_COLOR)[...,::-1].astype(np.float32); return a[...,0]*256+a[...,1]+a[...,2]/256-32768
def patch(z,R): # 以鲸为中心、半径 R 米的一块
    n=2**z; f=lambda la,lo:((lo+180)/360*n,(1-np.arcsinh(np.tan(np.radians(la)))/np.pi)/2*n); cx,cy=f(LAT,LON); m=40075016.7*np.cos(np.radians(LAT))/n; r=R/m; x0,x1,y0,y1=int(cx-r),int(cx+r),int(cy-r),int(cy+r)
    js=[(z,x,y) for y in range(y0,y1+1) for x in range(x0,x1+1)]
    with ThreadPoolExecutor(12) as ex: t=list(ex.map(lambda q:tile(*q),js))
    k=x1-x0+1; a=np.block([[t[i*k+j] for j in range(k)] for i in range(y1-y0+1)]); return a,(x0-cx)*m,(cy-y0)*m,m/256   # 左上角的 x、y（米）和像素大小
if __name__=='__main__':
    o={}
    for nm,z,R in (('near',14,16000),('far',10,330000)):
        a,x,y,p=patch(z,R); o[nm]=a.astype(np.float32); o[nm+'_g']=np.array([x,y,p]); print(nm,a.shape,'像素 %.1f 米'%p,'最高 %.0f 米'%a.max())
    np.savez_compressed(cache('duishi')/'chichijima_dem.npz',**o)
