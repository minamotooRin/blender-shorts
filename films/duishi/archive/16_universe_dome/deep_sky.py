"""宇宙篇天体的视场核对：离视线中心的角度、横向距离、从镜头看过去的位置，以及画面多宽时入画。
镜头在北银极方向约 453 亿光年处；画面宽度按地球所在平面计（与全片一致）。"""
import numpy as np, warnings; warnings.filterwarnings('ignore')
from astropy.utils import iers; iers.conf.auto_download=False
from astropy.cosmology import Planck18 as P; from astropy.coordinates import SkyCoord; import astropy.units as u
PC=3.0857e16; RC=P.comoving_distance(1089.8).to(u.pc).value; NGP=SkyCoord(0*u.deg,90*u.deg,frame='galactic').icrs
OBJ=[ # 名称, 赤经, 赤纬, 距离(pc) 或 红移, 自身尺度(pc)
('猎户座星云','05h35m17.3s','-05d23m28s',412,7),('船帆座脉冲星','08h35m20.6s','-45d10m35s',287,40),('PSR B1237+25','12h39m40.36s','+24d53m50.0s',850,0),('船底座星云','10h45m03.6s','-59d41m04s',2300,140),
('蟹状星云','05h34m31.9s','+22d00m52s',1900,3.4),('仙后座 A','23h23m24s','+58d48m54s',3400,5),('磁星 SGR 1935+2154','19h34m55.6s','+21d53m48s',9000,30),('人马座 A*','17h45m40.04s','-29d00m28.1s',8277,0),('大麦哲伦云','05h23m34s','-69d45m22s',49600,9900),('仙女座星系','00h42m44.3s','+41d16m09s',765000,46000),
('M87','12h30m49.42s','+12d23m28.0s',16.8e6,80e3),('后发座星系团','12h59m48.7s','+27d58m50s','z0.0231',3e6),('3C 284','13h11m04.7s','+27d28m07s','z0.2394',680e3),('宇宙马蹄铁','11h48m33.14s','+19d30m03.1s','z0.444',60e3),('TON 618','12h28m24.97s','+31d28m37.6s','z2.219',100e3),('牧夫座空洞','14h50m00s','+46d00m00s','z0.05',124e6),
('阿贝尔 2744','00h14m21.2s','-30d23m50s','z0.308',2e6),('MACS J1149','11h49m35.7s','+22d23m55s','z0.544',2e6),('半人马座 A','13h25m27.6s','-43d01m09s',3.8e6,600e3),('3C 273','12h29m06.7s','+02d03m09s','z0.158',60e3)]
if __name__=='__main__':
    print('镜头到地球 %.2f Gpc = %.1f 亿光年'%(RC/1e9,RC*3.26156/1e8)); xa=NGP.directional_offset_by(0*u.deg,1*u.deg)
    for n,ra,de,d,size in OBJ:
        c=SkyCoord(ra,de); D=P.comoving_distance(float(d[1:])).to(u.pc).value if isinstance(d,str) else d; th=c.separation(NGP).rad; pa=NGP.position_angle(c).rad
        s=D*np.sin(th); z=RC-D*np.cos(th); ang=np.arctan2(s,z); eff=ang*RC*PC    # eff：换算到地球平面的横向偏移（米）
        x,y=-np.sin(pa),np.cos(pa); need=2*max(abs(eff*x),abs(eff*y)*16/9); app=size*PC*RC/z if size else 0; g=c.galactic
        print(f"{n:16s} 银经 {g.l.deg:6.1f} 银纬 {g.b.deg:6.1f} 离北银极 {np.degrees(th):6.2f}° 离轴（含背面）{min(np.degrees(th),180-np.degrees(th)):5.1f}° 距离 {D/1e6 if D>1e5 else D/1e3:9.3f} {'Mpc' if D>1e5 else 'kpc'} = {D*3.26156:.3g} 光年 横向 {s*3.26156:.3g} 光年 在地球{'前' if np.cos(th)>0 else '后'}方 入画宽度 {need:.2e} 米 自身在入画时占宽 {app/need*1920 if app else 0:.1f} 像素 放大 {RC/z:.2f} 镜头视角 {np.degrees(ang):.3g}°")
