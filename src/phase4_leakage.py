"""Phase 4 (literature positioning): how much do evaluation choices change R2 on OUR data? Random 10-fold vs station-grouped vs temporal, plus 'within' R2 (station + month means removed, as in Kawano et al. 2025)."""
import numpy as np, pandas as pd, json, os, warnings; warnings.filterwarnings('ignore')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'model_v2.py')).read().split("SETS=")[0].split("print('rows'")[0])
import lightgbm as lgb
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
d=d.reset_index(drop=True); d['month']=d.date.dt.month
F=['aod','rh','ws','temperature_2m','blh','logp','s','c']
def mk(kind):
    if kind=='ridge': return make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-1,3,15)))
    return lgb.LGBMRegressor(n_estimators=200,learning_rate=0.03,num_leaves=5,min_child_samples=30,subsample=0.8,subsample_freq=1,verbose=-1)
def cv(splits,kind):
    p=pd.Series(np.nan,index=d.index)
    for a,b in splits:
        X=d[F]; med=X.iloc[a].median(); m=mk(kind).fit(X.iloc[a].fillna(med),d.pm25_win.iloc[a]); p.iloc[b]=m.predict(X.iloc[b].fillna(med))
    return p
def within(y,p,idx):
    t=pd.DataFrame({'y':y[idx],'p':p[idx],'st':d.station[idx],'mo':d.month[idx]})
    for c in ['y','p']:
        for _ in range(3):
            t[c]=t[c]-t.groupby('st')[c].transform('mean'); t[c]=t[c]-t.groupby('mo')[c].transform('mean')
    return r2_score(t.y,t.p)
y=d.pm25_win; out={'n':len(d),'target_SD_ug_m3':round(float(y.std()),1),'target_mean':round(float(y.mean()),1)}
# also between-station share of variance
out['share_of_variance_between_stations']=round(float(d.groupby('station').pm25_win.transform('mean').var()/y.var()),3)
sch={'random 10-fold (rows)':list(KFold(10,shuffle=True,random_state=0).split(d)),
     'station-grouped (LOSO)':list(GroupKFold(d.station.nunique()).split(d,groups=d.station)),
     'temporal (2024->2025)':[(np.where(d.date<'2025-01-01')[0],np.where(d.date>='2025-01-01')[0])]}
out['R2']={}
for k,sp in sch.items():
    for kind in ['ridge','lgbm']:
        p=cv(sp,kind); idx=p.dropna().index
        out['R2'][f'{k} | {kind}']={'R2':round(r2_score(y[idx],p[idx]),3),'within_R2':round(within(y,p,idx),3),'RMSE':round(float(np.sqrt(((y[idx]-p[idx])**2).mean())),1),'n':len(idx)}
json.dump(out,open('phase4_leakage_results.json','w'),indent=1); print(json.dumps(out,indent=1))
# sensitivity: LightGBM temporal R2 vs trivial implementation choices (BLH is NaN for ~40% of rows in the ERA5 pull)
tr=np.where(d.date<'2025-01-01')[0]; te=np.where(d.date>='2025-01-01')[0]; sens={}
d['aod_dry']=d.aod*((1-d.rh/100)**0.5)
for nm,cols in {'raw AOD':F,'dry AOD':['aod_dry']+F[1:]}.items():
    X=d[cols]; 
    for fl in (False,True):
        Xa=X.fillna(X.iloc[tr].median()) if fl else X
        m=mk('lgbm').fit(Xa.iloc[tr],y.iloc[tr]); sens[f'{nm} | NaN {"median-filled" if fl else "left to LightGBM"}']=round(r2_score(y.iloc[te],m.predict(Xa.iloc[te])),3)
out['lgbm_temporal_sensitivity']=sens; out['blh_missing_fraction']=round(float(d.blh.isna().mean()),3)
json.dump(out,open('phase4_leakage_results.json','w'),indent=1); print(sens, out['blh_missing_fraction'])
