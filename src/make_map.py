"""One sample day: Chennai 1 km satellite-AOD PM2.5 estimate (ridge AOD_dry+season trained on 2024 only; day is in 2025 = unseen) vs station PM2.5."""
import numpy as np, pandas as pd, requests, math, tempfile, os, datetime as dt, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pyhdf.SD import SD
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from pull_maiac_coords import ST
DAY=dt.date(2025,2,15)
# train on 2024
cols=['station','date','pm25_day','pm25_win','n','pm10_day','no2_win','at','rh','ws','bp','sr']
d=pd.read_csv('chennai_daily.psv',sep='|',names=cols); d['station']=d.station.str.split(',').str[0]; d['nw']=d.n.str.split(',').str[1].astype(float); d['date']=pd.to_datetime(d.date)
a=pd.read_csv('aod_daily.csv',names=['date','station','aod','n_aod','aod_any','n_any']); a['date']=pd.to_datetime(a.date)
e=pd.read_csv('era5_daily.csv'); e['date']=pd.to_datetime(e.date)
d=d[['station','date','pm25_win','nw']].merge(a,on=['date','station']).merge(e[['date','station','relative_humidity_2m']],on=['date','station'])
d=d[(d.nw>=6)&d.aod.notna()&(d.n_aod>=3)&(d.pm25_win>0)&(d.pm25_win<400)]
def feats(aod,rh,doy): 
    ad=aod*((1-np.clip(rh,5,95)/100)**0.5); return np.c_[ad,np.sin(2*np.pi*doy/365.25)*np.ones_like(ad),np.cos(2*np.pi*doy/365.25)*np.ones_like(ad)]
tr=d[d.date<'2025-01-01']; m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-1,3,15))).fit(feats(tr.aod.values,tr.relative_humidity_2m.values,tr.date.dt.dayofyear.values),tr.pm25_win)
# grid
doy=DAY.timetuple().tm_yday; base=f'https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/61/MCD19A2/{DAY.year}/{doy:03d}'
H={'Authorization':'Bearer '+(os.environ.get('EDL_TOKEN') or open('/tmp/edl_token').read().strip())}
fn=[l.split(',')[0] for l in requests.get(base+'.csv',headers=H).text.splitlines() if 'h25v07' in l][0]
p=tempfile.mktemp(); open(p,'wb').write(requests.get(base+'/'+fn,headers=H).content); f=SD(p)
A=f.select('Optical_Depth_055')[:].astype(float); Q=f.select('AOD_QA')[:].astype(np.int64); os.remove(p)
ok=(A!=-28672)&((Q&7)==1)&(((Q>>8)&15)==0); A=np.where(ok,A*0.001,np.nan); aod=np.nanmean(A,axis=0)
R=6371007.181; T=1111950.5196666666; px=T/1200; x0=-20015109.354+25*T; y0=10007554.677-7*T
rr,cc=np.mgrid[0:1200,0:1200]; y=y0-(rr+0.5)*px; x=x0+(cc+0.5)*px; lat=np.degrees(y/R); lon=np.degrees(x/(R*np.cos(np.radians(lat))))
box=(lat>12.85)&(lat<13.30)&(lon>80.05)&(lon<80.40)
rh=e[(e.date==pd.Timestamp(DAY))].relative_humidity_2m.mean()
pm=np.full(aod.shape,np.nan); sel=box&~np.isnan(aod); pm[sel]=m.predict(feats(aod[sel],np.full(sel.sum(),rh),doy))
print('valid pixels in box',int(sel.sum()),'of',int(box.sum()),'RH',round(rh,1),'AOD range',np.nanmin(aod[box]),np.nanmax(aod[box]),'PM range',np.nanmin(pm[box]),np.nanmax(pm[box]))
obs=pd.read_csv('chennai_daily.psv',sep='|',names=cols); obs['station']=obs.station.str.split(',').str[0]; obs=obs[obs.date==DAY.isoformat()]
fig,ax=plt.subplots(figsize=(7.5,7.5)); r,c=np.where(box); rs,re_,cs,ce=r.min(),r.max(),c.min(),c.max()
ext=[lon[rs:re_+1,cs:ce+1].min(),lon[rs:re_+1,cs:ce+1].max(),lat[rs:re_+1,cs:ce+1].min(),lat[rs:re_+1,cs:ce+1].max()]
im=ax.imshow(np.where(box,pm,np.nan)[rs:re_+1,cs:ce+1],extent=ext,cmap='YlOrRd',vmin=10,vmax=45,origin='upper',aspect=1/np.cos(np.radians(13.1)))
for _,s in obs.iterrows():
    la,lo=ST[s.station]; ax.scatter(lo,la,c=[s.pm25_win] if pd.notna(s.pm25_win) else 'none',cmap='YlOrRd',vmin=10,vmax=45,edgecolor='black',s=110,linewidth=1.2)
    ax.annotate(f"{s.station.split()[0]} {s.pm25_win:.0f}" if pd.notna(s.pm25_win) else s.station.split()[0],(lo,la),textcoords='offset points',xytext=(6,4),fontsize=7)
plt.colorbar(im,label='PM2.5 (ug/m3), model estimate from satellite AOD'); ax.set_title('Chennai, 15 Feb 2025, MAIAC AOD-based PM2.5 estimate\nmodel trained on 2024 only; circles = CPCB/TNPCB station readings (10-14h IST)',fontsize=9)
ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude'); ax.set_facecolor('#dddddd'); plt.figtext(0.5,0.01,'Grey = no clear-sky AOD. Preliminary, 1-km, no validation claim for a single day.',ha='center',fontsize=7)
plt.savefig('chennai_pm25_sample_2025-02-15.png',dpi=130,bbox_inches='tight')
# station comparison on that day
for _,s in obs.iterrows():
    la,lo=ST[s.station]; i=np.unravel_index(np.nanargmin(np.where(np.isnan(pm),1e9,(lat-la)**2+(lon-lo)**2)),pm.shape); print(s.station, 'obs',s.pm25_win,'model',round(float(pm[i]),1))
