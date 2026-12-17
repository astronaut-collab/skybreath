"""SkyBreath v2 Phase 0: non-satellite baseline for Chennai daily PM2.5 (CPCB/TNPCB, 2024-2025).
Target: PM2.5 mean 10:00-14:00 IST (satellite overpass window). Features: station weather + season only.
This is the floor the satellite model must beat. Validation: leave-one-station-out and temporal hold-out."""
import numpy as np, pandas as pd, json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import lightgbm as lgb
cols=['station','date','pm25_day','pm25_win','n','pm10_day','no2_win','at','rh','ws','bp','sr']
d=pd.read_csv('chennai_daily.psv',sep='|',names=cols)
d['nw']=d['n'].str.split(',').str[1].astype(float)
d['date']=pd.to_datetime(d['date']); d['station']=d['station'].str.split(',').str[0]
d=d[(d.nw>=6)&d.pm25_win.notna()&(d.pm25_win>0)&(d.pm25_win<400)].copy()
d['doy']=d.date.dt.dayofyear; d['s']=np.sin(2*np.pi*d.doy/365.25); d['c']=np.cos(2*np.pi*d.doy/365.25)
F=['rh','ws','sr','s','c']  # AT and BP are missing at most stations, so they are not used
print('rows',len(d),'stations',d.station.nunique(),d.date.min().date(),d.date.max().date())
def sc(y,p): return dict(R2=round(r2_score(y,p),3),RMSE=round(mean_squared_error(y,p)**.5,1),MAE=round(mean_absolute_error(y,p),1))
def models(tr,te):
    out={}
    out['mean']=np.full(len(te),tr.pm25_win.mean())
    m=tr.groupby(tr.date.dt.month).pm25_win.mean(); out['monthly_clim']=te.date.dt.month.map(m).values
    med=tr[F].median(); out['linear_met']=LinearRegression().fit(tr[F].fillna(med),tr.pm25_win).predict(te[F].fillna(med))
    g=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1).fit(tr[F],tr.pm25_win)
    out['lgbm_met']=g.predict(te[F]); return out
res={}
# 1 leave-one-station-out
P={}; 
for st in d.station.unique():
    tr,te=d[d.station!=st],d[d.station==st]
    for k,v in models(tr,te).items(): P.setdefault(k,[]).append(pd.Series(v,index=te.index))
res['LOSO']={k:sc(d.loc[pd.concat(v).index,'pm25_win'],pd.concat(v)) for k,v in P.items()}
# 2 temporal: train 2024, test 2025 (all stations seen)
tr,te=d[d.date<'2025-01-01'],d[d.date>='2025-01-01']
res['TEMPORAL_2024to2025']={k:sc(te.pm25_win,v) for k,v in models(tr,te).items()}
# 3 combined: train 2024 on other stations, test 2025 on held-out station
P={}
for st in d.station.unique():
    tr,te=d[(d.station!=st)&(d.date<'2025-01-01')],d[(d.station==st)&(d.date>='2025-01-01')]
    for k,v in models(tr,te).items(): P.setdefault(k,[]).append(pd.Series(v,index=te.index))
res['LOSO_plus_TEMPORAL']={k:sc(d.loc[pd.concat(v).index,'pm25_win'],pd.concat(v)) for k,v in P.items()}
# 4 leaky random split, for contrast only
rs=d.sample(frac=.2,random_state=0); tr=d.drop(rs.index)
res['RANDOM_SPLIT_leaky']={k:sc(rs.pm25_win,v) for k,v in models(tr,rs).items()}
print(json.dumps(res,indent=1)); json.dump(res,open('baseline_results.json','w'),indent=1)
print(d.groupby('station').pm25_win.agg(['count','mean','std']).round(1))
