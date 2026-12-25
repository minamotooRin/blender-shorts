"""把 tools/fetch_maps.py 取回的影像和高程整理成渲染直接用的小文件：高程转 16 位整数，补上探测器没拍到的南半球，火星影像转线性光并减去过量的蓝。
用法 python solar_maps.py 缓存目录"""
import sys,os; import numpy as np, cv2
C=sys.argv[1]; M=C+'/maps/'; O=C+'/solar_maps/'; os.makedirs(O,exist_ok=True)
def L(n):
    f=M+n+'.npy'
    if not os.path.exists(f): sys.exit('缺少 '+f+'，请先运行 tools/fetch_maps.py')
    return np.load(f,mmap_mode='r')
def half(a): h,w=a.shape[0]//2*2,a.shape[1]//2*2; return (a[:h:2,:w:2].astype(np.float32)+a[1:h:2,:w:2]+a[:h:2,1:w:2]+a[1:h:2,1:w:2])/4
def dem(n,k=1.,down=1): 
    a=np.asarray(L(n),np.float32)
    for _ in range(down): a=half(a)
    np.save(O+n+'.npy',np.clip(np.rint(a*k),-32760,32760).astype(np.int16)); print(n,a.shape,flush=True)
def fill(a,void,shift): # 没拍到的地方：用北半球同样质地的地形补，接缝处柔和过渡
    b=np.roll(a[::-1],int(a.shape[1]*shift),1); w=cv2.GaussianBlur(void.astype(np.float32),(0,0),a.shape[1]/700); w=np.clip(w*2,0,1); m=void; ok=~m; g=a[ok].mean() if ok.any() else 0; r=~(b!=0); b=np.where(r,g,b); return a*(1-w)+b*w
which=sys.argv[2:] or ['moon','mercury','mars','pluto','vesta','small']
if 'moon' in which: dem('moon_dem',1.,1); np.save(O+'moon.npy',np.asarray(L('moon')))
if 'mercury' in which:
    dem('mercury_dem',1.,1); a=half(np.asarray(L('mercury'))); np.save(O+'mercury.npy',np.clip(a,0,255).astype(np.uint8)); np.save(O+'mercury_color.npy',np.asarray(L('mercury_color')))
if 'mars' in which:
    dem('mars_dem',1.,1); a=np.asarray(L('mars'))[:,::1]; h,w=a.shape[0]//2*2,a.shape[1]//2*2; b=np.zeros((h//2,w//2,3),np.uint8)
    for i in range(0,h//2,512):
        x=np.stack([half(a[i*2:min(i*2+1024,h),:,c]) for c in range(3)],-1)/255.; x=x**1.9; l=x@np.array([.3,.55,.15],np.float32); x[...,2]=np.minimum(x[...,2],x[...,1]*.62+.01); x[...,1]=np.minimum(x[...,1],x[...,0]*.80+.02); l2=np.clip(l,.03,1)[...,None]; x=x*.62+l2*np.array([1.25,.80,.50],np.float32)*.38; b[i:i+x.shape[0]]=np.clip(np.sqrt(np.clip(x,0,1))*255,0,255)
    np.save(O+'mars.npy',b); print('mars',b.shape)
if 'pluto' in which:
    a=np.asarray(L('pluto'),np.float32); v=a<3; v=cv2.morphologyEx(v.astype(np.uint8),cv2.MORPH_OPEN,np.ones((25,25)))>0; a=fill(a,v,.31); np.save(O+'pluto.npy',np.clip(a,0,255).astype(np.uint8)); d=np.asarray(L('pluto_dem'),np.float32); v=d==0; v=cv2.morphologyEx(v.astype(np.uint8),cv2.MORPH_OPEN,np.ones((25,25)))>0; d=fill(d,v,.31); np.save(O+'pluto_dem.npy',np.rint(d).astype(np.int16)); print('pluto',a.shape)
    a=np.asarray(L('charon'),np.float32); v=a<3; v=cv2.morphologyEx(v.astype(np.uint8),cv2.MORPH_OPEN,np.ones((15,15)))>0; np.save(O+'charon.npy',np.clip(fill(a,v,.27),0,255).astype(np.uint8))
if 'vesta' in which: a=np.asarray(L('vesta_dem'),np.float32); la=np.radians(90-(np.arange(a.shape[0])+.5)*180/a.shape[0])[:,None]; r0=282000*229000/np.sqrt((229000*np.cos(la))**2+(282000*np.sin(la))**2); np.save(O+'vesta_dem.npy',np.rint(np.clip(a-r0,-32000,32000)).astype(np.int16))   # 减去参考椭球 282×229 千米; np.save(O+'vesta.npy',np.asarray(L('vesta'))); np.save(O+'ceres.npy',np.asarray(L('ceres')))
if 'small' in which:
    for n in ('io','europa','ganymede','callisto','enceladus','triton','vesta','ceres'): np.save(O+n+'.npy',np.asarray(L(n)))
if len(sys.argv)<3: open(O+'ok','w').write('1')
