"""取父岛的精细数据，换到以鲸为原点的本地坐标（东、北，米），存成 cache/island_raw.npz。
国土地理院：1 米高程（航空激光测量）、10 米高程、空中写真、道路中心线、矢量地图里的水面与建筑。哥白尼 Sentinel-2：近三十个晴天的 10 米影像，叠起来得到去掉日照明暗的地表颜色、礁盘的水色，和哪里常年有碎浪。
两张网格：G0 父岛与南岛 2 米；G1 连兄岛、弟岛在内 8 米。来源与署名见 docs/data.md。瓦片存在缓存目录，断了可以接着取。
用法 python tools/fetch_island.py（先要有 fetch_terrain.py 的 chichijima_dem.npz）"""
import sys,os,json,re,time; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import numpy as np, cv2, requests
from shortkit.paths import cache
LAT,LON=27.05,142.15; KX=111319.49*np.cos(np.radians(LAT)); KY=110795.; D=cache('duishi')/'island_tiles'
G0=(1900.,7500.,2.,4800,4900); G1=(-4000.,18000.,8.,2304,2816)      # 左上角的 x、y（米），格距，宽，高
GSI='https://cyberjapandata.gsi.go.jp/xyz'; S2='https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/54/R/XR'
SCENES='''S2A_20220824 S2A_20230111 S2A_20230302 S2A_20230908 S2A_20230928 S2A_20240205 S2A_20240316 S2A_20240823 S2A_20241022 S2A_20241121 S2A_20241211 S2A_20241221 S2A_20241231 S2B_20220630 S2B_20220819 S2B_20220908 S2B_20220928 S2B_20221018 S2B_20221117 S2B_20230116 S2B_20230506 S2B_20230923 S2B_20231102 S2B_20231112 S2B_20240121 S2B_20240220 S2B_20240420 S2B_20250326 S2B_20250922 S2C_20250301 S2C_20250917 S2C_20250927 S2C_20251027'''.split()
S=requests.Session(); S.headers['User-Agent']='blender-shorts (terrain fetch)'
def ll(x,y): return LON+x/KX,LAT+y/KY
def tx(z,x,y): lo,la=ll(np.asarray(x,float),np.asarray(y,float)); n=2**z; return (lo+180)/360*n,(1-np.arcsinh(np.tan(np.radians(la)))/np.pi)/2*n      # 本地米 → 瓦片坐标
def loc(z,x,y): n=2**z; return (np.asarray(x)/n*360-180-LON)*KX,(np.degrees(np.arctan(np.sinh(np.pi*(1-2*np.asarray(y)/n))))-LAT)*KY
def xy(g): return np.meshgrid(g[0]+(np.arange(g[3])+.5)*g[2],g[1]-(np.arange(g[4])+.5)*g[2])
def get(layer,z,c,ext):
    f=D/layer/str(z)/f'{c[0]}_{c[1]}.{ext}'; n=f.with_suffix('.none')
    if f.exists(): return f
    if n.exists(): return None
    f.parent.mkdir(parents=True,exist_ok=True)
    for k in range(6):
        try:
            r=S.get(f'{GSI}/{layer}/{z}/{c[0]}/{c[1]}.{ext}',timeout=40)
            if r.status_code==200: t=f.with_suffix('.tmp'); t.write_bytes(r.content); t.rename(f); return f
            if r.status_code==404: n.touch(); return None
        except requests.RequestException: pass
        time.sleep(1.5*(k+1))
    raise RuntimeError(f'取不到 {layer}/{z}/{c}')
def many(layer,z,ext,C):
    t=time.time()
    with ThreadPoolExecutor(6) as e: r=dict(zip(C,e.map(lambda c:get(layer,z,c,ext),C)))
    r={k:v for k,v in r.items() if v}; print(f'{layer} {z} 级：{len(r)}/{len(C)} 块，{time.time()-t:.0f} 秒',flush=True); return r
def cells(z,g): # 有陆地的瓦片（粗地形高出海面一米的地方，外扩一圈），限在网格 g 里
    d=np.load(cache('duishi')/'chichijima_dem.npz'); a=d['near']; x0,y0,p=d['near_g']; i,j=np.nonzero(a>1.); x=x0+(j+.5)*p; y=y0-(i+.5)*p; k=(x>g[0]-300)&(x<g[0]+g[3]*g[2]+300)&(y<g[1]+300)&(y>g[1]-g[4]*g[2]-300); u,v=tx(z,x[k],y[k]); q=np.unique(np.stack([u.astype(int),v.astype(int)],1),axis=0); return sorted({(int(a)+i,int(b)+j) for a,b in q for i in (-1,0,1) for j in (-1,0,1)})
def lay(T,z,g,read,fill,ch): # 拼起来，再按面积平均换到网格上
    x0,y0=min(c[0] for c in T),min(c[1] for c in T); x1,y1=max(c[0] for c in T)+1,max(c[1] for c in T)+1; M=np.full(((y1-y0)*256,(x1-x0)*256)+((ch,) if ch>1 else ()),fill,np.float32)
    for (x,y),f in T.items(): M[(y-y0)*256:(y-y0+1)*256,(x-x0)*256:(x-x0+1)*256]=read(f)
    m=40075016.7*np.cos(np.radians(LAT))/2**z/256; s=.5*g[2]/m; W=np.isfinite(M).astype(np.float32); M=np.nan_to_num(M)
    if s>.6: q=np.sqrt(s*s-.25)*.8; w=W if ch==1 else W[...,0]; b=cv2.GaussianBlur(w,(0,0),q); M=cv2.GaussianBlur(M*W,(0,0),q)/np.maximum(b if ch==1 else b[...,None],1e-3); w=(b>.5).astype(np.float32)
    else: w=W if ch==1 else W[...,0]
    X,Y=xy(g); u,v=tx(z,X,Y); u=((u-x0)*256-.5).astype(np.float32); v=((v-y0)*256-.5).astype(np.float32); o=cv2.remap(M,u,v,cv2.INTER_CUBIC if s<.6 else cv2.INTER_LINEAR,borderValue=0); k=cv2.remap(w,u,v,cv2.INTER_LINEAR,borderValue=0); return o,k
def dem(f): a=cv2.imread(str(f),cv2.IMREAD_UNCHANGED)[...,:3].astype(np.int64); v=a[...,2]*65536+a[...,1]*256+a[...,0]; h=np.where(v<2**23,v,v-2**24)*.01; h[v==2**23]=np.nan; return h.astype(np.float32)
# ---------- 矢量瓦片：只解出要用的图层 ----------
def _v(b,i):
    r=s=0
    while True:
        c=b[i]; i+=1; r|=(c&127)<<s; s+=7
        if c<128: return r,i
def _f(b):
    i=0
    while i<len(b):
        k,i=_v(b,i); w=k&7
        if w==0: v,i=_v(b,i)
        elif w in (1,5): n=8 if w==1 else 4; v=b[i:i+n]; i+=n
        else: n,i=_v(b,i); v=b[i:i+n]; i+=n
        yield k>>3,v
def vec(b,want):
    """矢量瓦片里 want 这几层的 (图层, 类型, [环…])，坐标为瓦片的几分之几"""
    O=[]
    for k,l in _f(b):
        if k!=3: continue
        q=list(_f(l)); nm=next(v for a,v in q if a==1).decode(); ex=next((v for a,v in q if a==5),4096)
        for a,f in q:
            if a!=2 or nm not in want: continue
            e=dict(_f(f)); g=[]; i=0; s=e.get(4,b'')
            while i<len(s): v,i=_v(s,i); g.append(v)
            P=[]; x=y=i=0
            while i<len(g):
                op,n=g[i]&7,g[i]>>3; i+=1
                if op==7: P[-1].append(P[-1][0]); continue
                for _ in range(n):
                    x+=(g[i]>>1)^-(g[i]&1); y+=(g[i+1]>>1)^-(g[i+1]&1); i+=2
                    if op==1: P.append([])
                    P[-1].append((x/ex,y/ex))
            O.append((nm,e.get(3,0),P))
    return O
def paint(polys,g,ss=2): # 多边形 → 覆盖率
    a=np.zeros((g[4]*ss,g[3]*ss),np.uint8)
    for R in polys: b=[np.round(np.stack([(r[:,0]-g[0])/g[2]*ss*16-8,(g[1]-r[:,1])/g[2]*ss*16-8],-1)).astype(np.int32) for r in R]; cv2.fillPoly(a,b,255,cv2.LINE_8,4)
    return cv2.resize(a,(g[3],g[4]),interpolation=cv2.INTER_AREA)
# ---------- 卫星影像 ----------
def sentinel(h):
    """每个晴天的影像先对齐，再按 1 米地形算出当天的坡面明暗除掉；取各天的稳健平均。海面另算两样：干净的水色，和近红外里白浪出现的平均程度"""
    import rasterio; from rasterio.windows import from_bounds; from rasterio.warp import transform
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='5',GDAL_HTTP_RETRY_DELAY='2'); ca=os.path.expanduser('~/.ccr/ca-bundle.crt'); os.path.exists(ca) and os.environ.setdefault('CURL_CA_BUNDLE',ca)
    X,Y=xy(G1); lo,la=ll(X,Y); st=16; e,n=transform('EPSG:4326','EPSG:32654',lo[::st,::st].ravel(),la[::st,::st].ravel()); sh=lo[::st,::st].shape; up=lambda a:cv2.warpAffine(np.asarray(a).reshape(sh).astype(np.float64),np.float64([[1/st,0,0],[0,1/st,0]]),(G1[3],G1[4]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    x0,y1=np.floor((min(e)-100)/20)*20,np.ceil((max(n)+100)/20)*20; x1,y0=np.ceil((max(e)+300)/20)*20,max(np.floor((min(n)-100)/20)*20,2990240.); U=((up(e)-x0)/10-.5).astype(np.float32); V=((y1-up(n))/10-.5).astype(np.float32); W=D/'sentinel2'; W.mkdir(parents=True,exist_ok=True)
    def grab(q):
        f=W/f'{q}.npz'
        if not f.exists():
            a,d=q.split('_'); u=f'{S2}/{d[:4]}/{int(d[4:6])}/{a}_54RXR_{d}_0_L2A/'; o={}; j=requests.get(u+f'{a}_54RXR_{d}_0_L2A.json',timeout=60).json()['properties']; o['sun']=np.array([j['view:sun_azimuth'],j['view:sun_elevation']])
            for b in ('B02','B03','B04','B08','SCL'):
                with rasterio.open(u+b+'.tif') as t: o[b]=t.read(1,window=from_bounds(x0,y0,x1,y1,t.transform))
            np.savez_compressed(f,**o)
        return q
    with ThreadPoolExecutor(6) as ex: list(ex.map(grab,SCENES))
    land=h>2; gy,gx=np.gradient(cv2.GaussianBlur(h,(0,0),.8),-G1[2],G1[2]); nn=np.sqrt(1+gx*gx+gy*gy); H,Wd=h.shape; ref=None; I=[]; Q=[]
    for q in SCENES:
        z=np.load(W/f'{q}.npz'); b8=np.minimum(z['B08'].astype(np.float32),5000); hp=lambda a:cv2.GaussianBlur(a,(0,0),1)-cv2.GaussianBlur(a,(0,0),12); c=np.isin(cv2.resize(z['SCL'],b8.shape[::-1],interpolation=cv2.INTER_NEAREST),(0,3,8,9,10)).astype(np.uint8); c=cv2.dilate(c,np.ones((7,7),np.uint8)); d=(0.,0.)
        if ref is None: ref=hp(b8)
        else: d=cv2.phaseCorrelate(ref,hp(b8),cv2.createHanningWindow(b8.shape[::-1],cv2.CV_32F))[0]
        d=d if np.hypot(*d)<2.5 else (0.,0.); r=lambda a:cv2.remap(a.astype(np.float32),U+d[0],V+d[1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); az,el=np.radians(z['sun']); s=np.clip((-(gx*np.sin(az)+gy*np.cos(az))*np.cos(el)+np.sin(el))/nn,.02,1); s=(s*.86+.14)/(np.sin(el)*.86+.14)
        B=np.stack([r(z[b]) for b in ('B02','B03','B04','B08')],-1); w=1-r(c).clip(0,1); k=land&(w>.9)&(h>15); t=np.log(s[k][::7]); be=float(np.clip(np.polyfit(t,np.log(np.maximum(B[...,3][k][::7],50)),1)[0],0,1)); gain=2700/np.median(B[...,3][k][::7]/s[k][::7]**be); print(q,'平移 %.2f %.2f 明暗指数 %.2f 增益 %.2f'%(*d,be,gain),flush=True)
        f=np.where(land,s**-be*gain,1.)[...,None]; I.append((B*f).astype(np.float16)); Q.append(w.astype(np.float16))
    I=np.stack(I); Q=np.stack(Q); O=np.zeros((H,Wd,4),np.float32); F=np.zeros((H,Wd),np.float32)
    for i in range(0,H,64): # 稳健平均：以中位数为准，偏得远的不算
        a=I[:,i:i+64].astype(np.float32); w=Q[:,i:i+64].astype(np.float32)[...,None]; a_=np.where(w>.5,a,np.nan); m=np.nan_to_num(np.nanmedian(a_,0)); e=np.nan_to_num(np.nanmedian(np.abs(a_-m),0))*2.2+60; w=w*np.exp(-((a-m)/e)**2); O[i:i+64]=(a*w).sum(0)/np.maximum(w.sum(0),1e-3); w=Q[:,i:i+64].astype(np.float32); F[i:i+64]=(np.clip((a[...,3]-420)/2600,0,1)*w).sum(0)/np.maximum(w.sum(0),1e-3)
    return O,F
def main():
    o={'G0':np.array(G0),'G1':np.array(G1)}; C0,C1=cells(17,G0),cells(15,G1)
    h,k=lay(many('dem1a_png',17,'png',C0),17,G0,dem,np.nan,1); a,ka=lay(many('dem_png',14,'png',cells(14,G1)),14,G0,dem,np.nan,1); o['h0']=np.where(k>.98,h,np.where(k>.02,h*k+a*ka*(1-k),a*ka)).astype(np.float32); o['fine0']=(k>.5)
    h1,k1=lay(many('dem_png',14,'png',cells(14,G1)),14,G1,dem,np.nan,1); X,Y=xy(G1); u=((X-G0[0])/G0[2]-.5).astype(np.float32); v=((G0[1]-Y)/G0[2]-.5).astype(np.float32); b=cv2.remap(cv2.GaussianBlur(o['h0'],(0,0),1.6),u,v,cv2.INTER_LINEAR,borderValue=-9); o['h1']=np.where(b>-5,b,h1*k1).astype(np.float32)
    T=many('experimental_bvmap',16,'pbf',cells(16,G1)); wa,bl=[],[]
    for (x,y),f in T.items():
        for nm,ty,P in vec(f.read_bytes(),('waterarea','building')):
            R=[np.stack(loc(16,x+np.array(p)[:,0],y+np.array(p)[:,1]),-1) for p in P if len(p)>2]
            if ty==3: (wa if nm=='waterarea' else bl).append(R)
    q=np.zeros((0,2)); box=[np.stack(loc(16,np.array([x,x+1,x+1,x]),np.array([y,y,y+1,y+1])),-1) for x,y in T]
    for n,g in (('0',G0),('1',G1)): cov=paint([[b] for b in box],g,1); w=paint(wa,g); o['water'+n]=np.where(cov>127,w,255).astype(np.uint8)
    o['roof0']=paint(bl,G0); o['bxy']=np.array([[r[0].mean(0)[0],r[0].mean(0)[1],cv2.contourArea(r[0].astype(np.float32))] for r in bl if r],np.float32)
    L=[]
    for f in many('experimental_rdcl',16,'geojson',cells(16,G1)).values():
        for t in json.loads(f.read_text())['features']:
            p=t['properties']; c=np.array(t['geometry']['coordinates'],float)[:,:2]; w={'3m未満':0,'3m-5.5m未満':1,'5.5m-13m未満':2}.get(p['rnkWidth'],3); L.append(np.c_[(c[:,0]-LON)*KX,(c[:,1]-LAT)*KY,np.full(len(c),w+(4 if '都道府県' in p['rdCtg'] else 0)+(8 if p['type']!='通常部' else 0))])
    o['road']=np.concatenate(L).astype(np.float32); o['roadn']=np.array([len(l) for l in L])
    rd=lambda f:cv2.imread(str(f)).astype(np.float32); p,k=lay(many('seamlessphoto',17,'jpg',C0),17,G0,rd,0.,3); o['photo0']=p.clip(0,255).astype(np.uint8); p,k=lay(many('seamlessphoto',15,'jpg',C1),15,G1,rd,0.,3); o['photo1']=p.clip(0,255).astype(np.uint8)
    o['s2'],o['foam']=sentinel(o['h1']); o['s2']=o['s2'].clip(0,65535).astype(np.uint16); o['foam']=o['foam'].astype(np.float16); f=cache('duishi')/'island_raw.npz'; np.savez(f,**o); print(f,{k:v.shape for k,v in o.items()})
if __name__=='__main__': main()
