"""ERA5 hourly weather at each station via Open-Meteo historical archive (no login). Predictor only. Window 10:00-14:00 IST means + daily precip."""
import requests, pandas as pd, io
from pull_maiac_coords import ST
rows=[]
V='temperature_2m,relative_humidity_2m,wind_speed_10m,boundary_layer_height,surface_pressure,shortwave_radiation,precipitation,dew_point_2m'
for k,(la,lo) in ST.items():
    j=requests.get('https://archive-api.open-meteo.com/v1/archive',params=dict(latitude=la,longitude=lo,start_date='2023-12-31',end_date='2025-12-31',hourly=V,timezone='Asia/Kolkata'),timeout=120).json()
    h=pd.DataFrame(j['hourly']); h['t']=pd.to_datetime(h.time); h['date']=h.t.dt.normalize(); h['hr']=h.t.dt.hour
    w=h[(h.hr>=10)&(h.hr<14)].groupby('date')[['temperature_2m','relative_humidity_2m','wind_speed_10m','boundary_layer_height','surface_pressure','shortwave_radiation','dew_point_2m']].mean()
    w['precip_day']=h.groupby('date').precipitation.sum(); w['precip_prev']=w.precip_day.shift(1)
    w['station']=k; rows.append(w.reset_index())
pd.concat(rows).to_csv('era5_daily.csv',index=False); print('ok',sum(len(r) for r in rows))
