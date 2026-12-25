"""太阳系区间的星历表：按全片时间表的主时钟，把太阳、行星、月球的投影位置（镜头坐标：右、上、朝镜头，单位米，以太阳为原点）和自转轴存成小表，渲染时不再调用星历库。
用法 python solar_table.py 输出.npz"""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from solar_ephemeris import *
M=np.stack([e0,n0,c0]); days=np.concatenate([np.arange(-3,60,.25),np.arange(60,700,2.),np.arange(700,6000,20.)])
t=T0+days*u.day; s=get_body_barycentric('sun',t).xyz.to(u.m).value; o={'day':days}
for n in ['earth','moon']+[k for k in POLE if k!='earth']: o[n]=(M@(get_body_barycentric(n,t).xyz.to(u.m).value-s)).T
for n,(ra,dec,r) in POLE.items(): o['pole_'+n]=M@unit(ra,dec)
for n,ra,dec in (('sun',286.13,63.87),('moon',266.86,65.64),('pluto',132.99,-6.16),('ecl',270,66.5607),('gal',192.8595,27.1283),('nose',255.4,-22.),('triton',299.36,41.17),('ceres',291.42,66.76),('vesta',309.03,42.23)): o['pole_'+n]=M@unit(ra,dec)
np.savez(sys.argv[1],**o)
AU_=AU
for d in (0,2.5,6,12,20,30,50,80,120,200,300):
    i=np.argmin(abs(days-d)); print(d,{n:(o[n][i]/AU_).round(3).tolist() for n in ('earth','venus','mercury','mars','jupiter','saturn','uranus','neptune')},'月-地 1e8m',((o['moon'][i]-o['earth'][i])/1e8).round(2))
