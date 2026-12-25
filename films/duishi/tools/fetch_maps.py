"""下载并缩小各天体的真实全球影像和高程。全部来自美国地质调查局天体地质中心公开的存储桶（公有领域，出处见 docs/data.md）。
原文件大到数 GB，这里按行读取、逐块求平均，只留下成片用得到的分辨率，存成 cache/maps/*.npy（等距圆柱，左上角为 180°W 90°N）。
用法 python tools/fetch_maps.py [名字 …]，不写名字就下载全部；已有的会跳过。"""
import os,sys,time; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN','EMPTY_DIR'); os.environ.setdefault('CPL_VSIL_CURL_CHUNK_SIZE','4194304'); os.environ.setdefault('GDAL_HTTP_MAX_RETRY','6'); os.environ.setdefault('GDAL_HTTP_RETRY_DELAY','2'); os.environ.setdefault('VSI_CACHE','FALSE')
import numpy as np
from shortkit.paths import cache
B='https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/'
M={ # 名字: (文件, 缩小倍数)
 'mercury':('Mercury_MESSENGER_MDIS_Basemap_BDR_Mosaic_Global_166m.tif',4),'mercury_dem':('Mercury_Messenger_USGS_DEM_Global_665m_v2_32bit_clon0.tif',1),'mercury_color':('Mercury_MESSENGER_MDIS_Basemap_MD3Color_Mosaic_Global_665m.tif',4),
 'mars':('Mars_Viking_ClrMosaic_global_925m.tif',1),'mars_dem':('Mars_MGS_MOLA_DEM_mosaic_global_463m.tif',2),
 'moon':('Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif',6),'moon_dem':('Lunar_LRO_LOLA_Global_LDEM_118m_Mar2014.tif',4),
 'pluto':('Pluto_NewHorizons_Global_Mosaic_300m_Jul2017_8bit.tif',2),'pluto_dem':('Pluto_NewHorizons_Global_DEM_300m_Jul2017_16bit.tif',2),'charon':('Charon_NewHorizons_Global_Mosaic_300m_Jul2017_8bit.tif',2),
 'triton':('Triton_Voyager2_ClrMosaic_GlobalFill_600m.tif',4),'vesta':('Vesta_Dawn_FC_HAMO_Mosaic_Global_74ppd.tif',4),'vesta_dem':('Vesta_Dawn_HAMO_DTM_DLR_Global_48ppd.tif',4),'ceres':('Ceres_Dawn_FC_DLR_global_20ppd_Oct2015.tif',2),
 'io':('Io_GalileoSSI-Voyager_Global_Mosaic_ClrMerge_1km.tif',2),'europa':('Europa_Voyager_GalileoSSI_global_mosaic_500m.tif',4),'ganymede':('Ganymede_Voyager_GalileoSSI_Global_ClrMosaic_1435m.tif',3),'callisto':('Callisto_Voyager_GalileoSSI_global_mosaic_1km.tif',4),'enceladus':('Enceladus_Cassini_ISS_Global_Mosaic_100m_HPF.tif',4)}
def get(name,f,k,out,threads=8):
    import rasterio; from rasterio.windows import Window
    with rasterio.open('/vsicurl/'+B+f) as d: W,H,nb,dt,nod=d.width,d.height,d.count,d.dtypes[0],d.nodata
    w,h=W//k,H//k; t=np.uint8 if dt=='uint8' else np.float32; tmp=str(out)+'.part.npy'; a=np.lib.format.open_memmap(tmp,mode='w+',dtype=t,shape=(h,w) if nb==1 else (h,w,nb)); step=64
    def job(i0):
        i1=min(i0+step,h)
        for q in range(6):
            try:
                with rasterio.open('/vsicurl/'+B+f) as d: x=d.read(window=Window(0,i0*k,w*k,(i1-i0)*k)).astype(np.float32)
                break
            except Exception:
                if q==5: raise
                time.sleep(3)
        m=np.ones_like(x) if nod is None else (np.abs(x-nod)>.5 if abs(nod)<1e30 else x>-1e30).astype(np.float32); x=np.where(m>0,x,0); s=(nb,i1-i0,k,w,k); y=x.reshape(s).sum((2,4)); n=m.reshape(s).sum((2,4)); y=np.where(n>0,y/np.maximum(n,1),0); y=y[0] if nb==1 else y.transpose(1,2,0); a[i0:i1]=np.clip(y+.5,0,255) if t==np.uint8 else y
    t0=time.time()
    with ThreadPoolExecutor(threads) as ex: list(ex.map(job,range(0,h,step)))
    a.flush(); os.replace(tmp,out); print(f'{name} {w}x{h}x{nb} {time.time()-t0:.0f}s',flush=True)
if __name__=='__main__':
    D=cache('duishi')/'maps'; D.mkdir(exist_ok=True); names=sys.argv[1:] or list(M); bad=[]
    for n in names:
        o=D/(n+'.npy')
        if o.exists(): print('已有',n); continue
        try: get(n,*M[n],o)
        except Exception as e: print('失败',n,str(e)[:200],flush=True); bad.append(n)
    if bad: sys.exit('没有下载完整：'+'、'.join(bad)+'。重跑同一条命令会接着下载缺的几张')
    if all((D/(n+'.npy')).exists() for n in M): (D/'ok').write_text('ok')
