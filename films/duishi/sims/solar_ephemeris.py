"""太阳系区间的星历：从镜头方向（2027-04-14 22:54 父岛天顶）看过去，各天体的投影位置、相位、受光方向、自转轴朝向。"""
import numpy as np, warnings, sys; warnings.filterwarnings('ignore')
from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.iers_degraded_accuracy='ignore'
from astropy.time import Time
from astropy.coordinates import get_body_barycentric, EarthLocation, AltAz, SkyCoord
import astropy.units as u
AU=1.495978707e11; T0=Time('2027-04-14 13:54:00'); LOC=EarthLocation(lat=27.05*u.deg,lon=142.15*u.deg)
def unit(ra,dec): ra,dec=np.radians(ra),np.radians(dec); return np.array([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
def axis(alt,az): s=SkyCoord(alt=alt*u.deg,az=az*u.deg,frame=AltAz(obstime=T0,location=LOC)).icrs; return unit(s.ra.deg,s.dec.deg),s
c0,zs=axis(90,0); n0,_=axis(0,0); n0-=c0*(n0@c0); n0/=np.linalg.norm(n0); e0=np.cross(n0,c0)   # 右、上、朝镜头
# IAU 自转轴（J2000 赤经、赤纬）与半径（千米）
POLE={'mercury':(281.01,61.41,2440),'venus':(272.76,67.16,6052),'earth':(0,90,6371),'mars':(317.68,52.89,3390),'jupiter':(268.06,64.50,69911),'saturn':(40.59,83.54,58232),'uranus':(257.31,-15.18,25362),'neptune':(299.36,43.46,24622)}
def state(name,day):
    t=T0+day*u.day; p=get_body_barycentric(name,t).xyz.to(u.m).value; s=get_body_barycentric('sun',t).xyz.to(u.m).value; e=get_body_barycentric('earth',t).xyz.to(u.m).value; return p,s,e
if __name__=='__main__':
    eclN=unit(270,66.5607); print('镜头方向 赤经 %.2f 赤纬 %.2f 黄纬 %.1f'%(zs.ra.deg,zs.dec.deg,90-np.degrees(np.arccos(c0@eclN))))
    k=np.cross(eclN,c0); k/=np.linalg.norm(k); print('黄道投影椭圆：长轴方位角（从右逆时针）%.1f°，短长轴比 %.2f'%(np.degrees(np.arctan2(k@n0,k@e0))%180,abs(c0@eclN)))
    for day in (0,2.5,10.5,17.5,60,120,400,1500,5000):
        print('\n第',day,'天'); 
        for n in ['sun']+list(POLE):
            p,s,e=state(n,day); q=(p-e)/AU; h=(p-s)/AU; r=np.linalg.norm(h); o=f"{n:8s} 以地球为心 x {q@e0:7.2f} y {q@n0:7.2f} 日心投影 x {h@e0:7.2f} y {h@n0:7.2f} AU"
            if n!='sun':
                l=-h/r; ph=np.degrees(np.arccos(np.clip(l@c0,-1,1))); pa=np.degrees(np.arctan2(l@n0,l@e0))%360; pl=unit(*POLE[n][:2]); o+=f" 日距 {r:5.2f} 相位角 {ph:5.1f} 受光比 {(1+np.cos(np.radians(ph)))/2:.2f} 受光方位 {pa:5.0f}° 轴倾向镜头 {np.degrees(np.arcsin(pl@c0)):5.1f}° 轴方位 {np.degrees(np.arctan2(pl@n0,pl@e0))%360:4.0f}° 太阳纬度 {np.degrees(np.arcsin(pl@l)):5.1f}°"
            print(o)
