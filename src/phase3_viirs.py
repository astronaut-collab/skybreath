"""Phase 3 (3): VIIRS (VNP19A2 v002, SNPP) vs MODIS MAIAC (MCD19A2 v061) at the 9 Chennai stations, 2024-25."""
import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
cols=['station','date','pm25_day','pm25_win','n','pm10_day','no2_win','at','rh','ws','bp','sr']
d=pd.read_csv('chennai_daily.psv',sep='|',names=cols); d['station']=d.station.str.split(',').str[0]; d['nw']=d.n.str.split(',').str[1].astype(float); d['date']=pd.to_datetime(d.date)
m=pd.read_csv('aod_daily.csv',names=['date','station','aod','n_aod','a','b']); m['date']=pd.to_datetime(m.date)
v=pd.read_csv('aod_viirs_daily.csv',names=['date','station','aod_v','n_v','a','b']); v['date']=pd.to_datetime(v.date); v=v.drop_duplicates(['date','station'])
x=m[['date','station','aod','n_aod']].merge(v[['date','station','aod_v','n_v']],on=['date','station'],how='inner')
x['mok']=(x.n_aod>=3)&x.aod.notna(); x['vok']=(x.n_v>=6)&x.aod_v.notna()   # >=12% of window pixels in both
out={'station_days_with_both_files':len(x),'coverage_MODIS':round(x.mok.mean(),3),'coverage_VIIRS':round(x.vok.mean(),3),'coverage_either':round((x.mok|x.vok).mean(),3),'coverage_both':round((x.mok&x.vok).mean(),3)}
b=x[x.mok&x.vok]; out['paired']={'n':len(b),'r_MODIS_vs_VIIRS':round(b.aod.corr(b.aod_v),3),'mean_MODIS':round(b.aod.mean(),3),'mean_VIIRS':round(b.aod_v.mean(),3),'bias_VIIRS_minus_MODIS':round((b.aod_v-b.aod).mean(),3),'RMSD':round(((b.aod_v-b.aod)**2).mean()**.5,3),'slope':round(np.polyfit(b.aod,b.aod_v,1)[0],3)}
y=x.merge(d[['station','date','pm25_win','nw']],on=['station','date']); y=y[(y.nw>=6)&(y.pm25_win>0)&(y.pm25_win<400)]
y['s']=np.sin(2*np.pi*y.date.dt.dayofyear/365.25); y['c']=np.cos(2*np.pi*y.date.dt.dayofyear/365.25)
# harmonised VIIRS (fit on paired days, train-only would be cleaner; slope near 1 so simple regression to MODIS scale)
sl,ic=np.polyfit(b.aod_v,b.aod,1); y['aod_vh']=sl*y.aod_v+ic
y['aod_comb']=np.where(y.mok&y.vok,(y.aod+y.aod_vh)/2,np.where(y.mok,y.aod,np.where(y.vok,y.aod_vh,np.nan)))
out['corr_with_PM25']={'MODIS':round(y[y.mok].pm25_win.corr(y[y.mok].aod),3),'VIIRS':round(y[y.vok].pm25_win.corr(y[y.vok].aod_v),3),'combined (either)':round(y.dropna(subset=['aod_comb']).pm25_win.corr(y.dropna(subset=['aod_comb']).aod_comb),3)}
def fitp(tr,F):
    X=tr[F]; mm=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-1,3,15))).fit(X,tr.pm25_win); return lambda te: mm.predict(te[F])
def evalset(df,F):
    P=[];Y=[]
    for st in df.station.unique():
        tr,te=df[df.station!=st],df[df.station==st]
        if len(te)>=5: P.append(pd.Series(fitp(tr,F)(te),index=te.index));Y.append(te.pm25_win)
    loso=r2_score(pd.concat(Y),pd.concat(P).loc[pd.concat(Y).index])
    tr,te=df[df.date<'2025-01-01'],df[df.date>='2025-01-01']; tmp=r2_score(te.pm25_win,fitp(tr,F)(te))
    return dict(n=len(df),LOSO_R2=round(loso,3),TEMPORAL_R2=round(tmp,3))
F=['aod_x','s','c']
r={}
for name,col,mask in [('MODIS only (its own valid days)','aod',y.mok),('VIIRS only (its own valid days)','aod_v',y.vok),('MODIS on days both valid','aod',y.mok&y.vok),('VIIRS on days both valid','aod_v',y.mok&y.vok),('Combined MODIS+VIIRS (either valid)','aod_comb',y.aod_comb.notna())]:
    z=y[mask].copy(); z['aod_x']=z[col]; r[name]=evalset(z,F)
out['ridge_AOD+season']=r
# latest availability (measured)
json.dump(out,open('phase3_viirs_results.json','w'),indent=1); print(json.dumps(out,indent=1))
