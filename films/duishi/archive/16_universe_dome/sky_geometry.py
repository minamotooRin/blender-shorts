"""视界距离、尺度中点，以及 2027 年 4 月小笠原父岛上空北银极、月亮和太阳的位置。"""
import numpy as np, warnings; warnings.filterwarnings('ignore')
from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.iers_degraded_accuracy='ignore'
from astropy.cosmology import Planck18 as P
import astropy.units as u, astropy.constants as c
from astropy.coordinates import *
from astropy.time import Time
from scipy.integrate import quad
Or=P.Ogamma0+P.Onu0; 
H0=P.H0.value; ck=299792.458
E=lambda z:P.efunc(z)
ph=quad(lambda a:1/(a*a*E(1/a-1)),1e-9,1,limit=500)[0]*ck/H0
eh=quad(lambda a:1/(a*a*E(1/a-1)),1,1e6,limit=2000,points=[2,5,10,100])[0]*ck/H0
ls=P.comoving_distance(1089.8).value
Mly=3.26156
print('particle horizon Gly',ph*Mly/1e3,'m',ph*3.0857e22,'event horizon',eh*Mly/1e3,'last scat',ls*Mly/1e3,'age',P.age(0))
R=ph*3.0857e22; lp=c.si.hbar*c.G/c.c**3; lp=np.sqrt(lp).si.value
print('lp',lp,'2R',2*R,'log span lp->2R',np.log10(2*R/lp),'geo mid',np.sqrt(lp*2*R),'tp span',np.log10(P.age(0).to('s').value/(lp/3e8)))
print('FOV at lp', lp/R)
loc=EarthLocation(lat=27.05*u.deg,lon=142.15*u.deg)
ngp=SkyCoord(0*u.deg,90*u.deg,frame='galactic').icrs
coma=SkyCoord('12h59m48.7s','+27d58m50s'); virgo=SkyCoord('12h30m49.4s','+12d23m28s')
print('NGP',ngp.ra.hms,ngp.dec, 'Coma gal',coma.galactic,'sep',coma.separation(ngp),'Virgo sep',virgo.separation(ngp))
ec=ngp.transform_to(GeocentricTrueEcliptic(equinox='J2000')); print('NGP ecl',ec.lon,ec.lat)
for d in range(1,31):
    t0=Time(f'2027-04-{d:02d} 10:00:00') # UTC; JST+9
    ts=t0+np.linspace(0,9,541)*u.hour
    aa=ngp.transform_to(AltAz(obstime=ts,location=loc)); i=np.argmax(aa.alt)
    t=ts[i]; f=AltAz(obstime=t,location=loc)
    m=get_body('moon',t,loc); s=get_body('sun',t,loc); ma=m.transform_to(f); sa=s.transform_to(f)
    el=m.separation(s).deg; ill=(1-np.cos(np.radians(el)))/2
    camsun=180-ngp.separation(SkyCoord(s.ra,s.dec)).deg
    print((t+9*u.hour).iso[:16],'NGPalt %.2f'%aa.alt[i].deg,'moon alt %.0f az %.0f ill %.2f'%(ma.alt.deg,ma.az.deg,ill),'sun alt %.0f'%sa.alt.deg,'cam-Sun sep %.0f'%ngp.separation(SkyCoord(s.ra,s.dec)).deg)
