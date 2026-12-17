"""SkyBreath v2 model, round 2: ERA5 covariates (Open-Meteo archive, predictor only), AOD humidity correction, conformal 90% intervals.
Same-rows comparison, leave-one-station-out (LOSO), temporal (train 2024 -> test 2025), and both. Gamma=0.5 for RH correction is FIXED a priori, not tuned."""
import numpy as np, pandas as pd, json, lightgbm as lgb
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
cols=['station','date','pm25_day','pm25_win','n','pm10_day','no2_win','at','rh','ws','bp','sr']
d=pd.read_csv('chennai_daily.psv',sep='|',names=cols); d['station']=d.station.str.split(',').str[0]
d['nw']=d.n.str.split(',').str[1].astype(float); d['date']=pd.to_datetime(d.date)
a=pd.read_csv('aod_daily.csv',names=['date','station','aod','n_aod','aod_any','n_any']); a['date']=pd.to_datetime(a.date)
e=pd.read_csv('era5_daily.csv'); e['date']=pd.to_datetime(e.date)
d=d.drop(columns=['rh','ws','sr','at','bp']).merge(a,on=['date','station'],how='left').merge(e,on=['date','station'],how='left')
d=d[(d.nw>=6)&(d.pm25_win>0)&(d.pm25_win<400)].copy()
d=d[d.aod.notna()&(d.n_aod>=3)].copy()
d['rh']=d.relative_humidity_2m.clip(5,95); d['aod_dry']=d.aod*((1-d.rh/100)**0.5)
d['blh']=d.boundary_layer_height; d['aod_blh']=d.aod/(d.blh.clip(100,3000)/1000)
d['ws']=d.wind_speed_10m; d['logp']=np.log1p(d.precip_prev.fillna(0))
d['doy']=d.date.dt.dayofyear; d['s']=np.sin(2*np.pi*d.doy/365.25); d['c']=np.cos(2*np.pi*d.doy/365.25)
print('rows',len(d),'stations',d.station.nunique(),'corr raw AOD %.3f | dry AOD %.3f | AOD/BLH %.3f'%(d.pm25_win.corr(d.aod),d.pm25_win.corr(d.aod_dry),d.pm25_win.corr(d.aod_blh)))
SETS={'floor_ERA5(met+season)':['rh','ws','temperature_2m','surface_pressure','shortwave_radiation','blh','logp','s','c'],
 'AOD+season':['aod','s','c'],'AODdry+season':['aod_dry','s','c'],
 'AODdry+ERA5':['aod_dry','rh','ws','temperature_2m','blh','logp','s','c'],'AOD/BLH+season':['aod_blh','s','c']}
def sc(y,p): return dict(R2=round(r2_score(y,p),3),RMSE=round(mean_squared_error(y,p)**.5,1),MAE=round(mean_absolute_error(y,p),1))
def fit(tr,F,kind='ridge'):
    X=tr[F]; med=X.median()
    if kind=='ridge': m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-1,3,15))).fit(X.fillna(med),tr.pm25_win)
    else: m=lgb.LGBMRegressor(n_estimators=200,learning_rate=0.03,num_leaves=5,min_child_samples=30,subsample=0.8,subsample_freq=1,verbose=-1).fit(X,tr.pm25_win)
    return lambda te: m.predict(te[F].fillna(med) if kind=='ridge' else te[F])
def models(tr,te):
    o={'mean':np.full(len(te),tr.pm25_win.mean())}
    mm=tr.groupby(tr.date.dt.month).pm25_win.mean(); o['monthly_clim']=te.date.dt.month.map(mm).fillna(tr.pm25_win.mean()).values
    for n,F in SETS.items(): o['ridge '+n]=fit(tr,F)(te)
    o['lgbm AODdry+ERA5']=fit(tr,SETS['AODdry+ERA5'],'lgbm')(te)
    return o
res={}
def run(split):
    P={}
    for st in d.station.unique():
        tr,te=split(st)
        if len(te)<5 or len(tr)<50: continue
        for k,v in models(tr,te).items(): P.setdefault(k,[]).append(pd.Series(v,index=te.index))
    idx=pd.concat(next(iter(P.values()))).index
    return {k:sc(d.loc[idx,'pm25_win'],pd.concat(v)) for k,v in P.items()},len(idx)
res['LOSO'],n1=run(lambda st:(d[d.station!=st],d[d.station==st]))
tr,te=d[d.date<'2025-01-01'],d[d.date>='2025-01-01']
res['TEMPORAL_2024to2025']={k:sc(te.pm25_win,v) for k,v in models(tr,te).items()}
res['LOSO_plus_TEMPORAL'],n3=run(lambda st:(d[(d.station!=st)&(d.date<'2025-01-01')],d[(d.station==st)&(d.date>='2025-01-01')]))
res['n_test_rows']={'LOSO':n1,'TEMPORAL':len(te),'BOTH':n3}
# split-conformal 90% intervals for best simple model (ridge AODdry+season), train on early 2024, calibrate on late 2024, test 2025
F=SETS['AODdry+season']; fit_tr=tr[tr.date<'2024-09-01']; cal=tr[tr.date>='2024-09-01']
pred=fit(fit_tr,F); r=np.abs(cal.pm25_win-pred(cal)); k=int(np.ceil((len(r)+1)*0.9)); q=np.sort(r)[min(k,len(r))-1]
p=pred(te); cover=float(((te.pm25_win>=p-q)&(te.pm25_win<=p+q)).mean())
res['CONFORMAL_90_ridge_AODdry+season']={'half_width_ug_m3':round(float(q),1),'test_coverage':round(cover,3),'n_cal':len(cal),'n_test':len(te),'R2_this_fit':sc(te.pm25_win,p)}
print(json.dumps(res,indent=1)); json.dump(res,open('model_v2_results.json','w'),indent=1)
