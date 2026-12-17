"""Phase 3 (1)+(2): per-station bias correction and gamma tuning, evaluated honestly. Base model: ridge dry-AOD + ERA5 + season (same 1,608 rows)."""
import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'model_v2.py')).read().split("SETS=")[0].split("print('rows'")[0])  # data prep only
d=d.sort_values(['station','date']).reset_index(drop=True)
BASE=['rh','ws','temperature_2m','blh','logp','s','c']
def dry(df,g): return df.aod*((1-df.rh/100)**g)
def X(df,g): x=df[BASE].copy(); x['aod_dry']=dry(df,g); return x
def fit(tr,g):
    x=X(tr,g); med=x.median(); m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-1,3,15))).fit(x.fillna(med),tr.pm25_win)
    return lambda te: m.predict(X(te,g).fillna(med))
GR=[0,0.25,0.5,0.75,1.0,1.5,2.0]
def tune(tr):
    best=None
    for g in GR:
        err=[]
        for a,b in GroupKFold(5).split(tr,groups=tr.station):
            p=fit(tr.iloc[a],g)(tr.iloc[b]); err.append(((tr.iloc[b].pm25_win-p)**2).mean())
        s=np.mean(err)
        if best is None or s<best[0]: best=(s,g)
    return best[1]
def sc(y,p): return dict(R2=round(r2_score(y,p),3),RMSE=round(mean_squared_error(y,p)**.5,1))
out={}
# ---- gamma tuning
def evalg(split):
    P={'g=0 (raw AOD)':[],'g=0.5 fixed':[],'g tuned (inner CV)':[]}; Y=[]; gs=[]
    for st in d.station.unique():
        tr,te=split(st)
        if len(te)<5 or len(tr)<50: continue
        g=tune(tr); gs.append(g); Y.append(te.pm25_win)
        P['g=0 (raw AOD)'].append(pd.Series(fit(tr,0)(te),index=te.index)); P['g=0.5 fixed'].append(pd.Series(fit(tr,0.5)(te),index=te.index)); P['g tuned (inner CV)'].append(pd.Series(fit(tr,g)(te),index=te.index))
    y=pd.concat(Y); return {k:sc(y,pd.concat(v).loc[y.index]) for k,v in P.items()}, gs
r,g1=evalg(lambda st:(d[d.station!=st],d[d.station==st])); out['gamma_LOSO']=r; out['gamma_LOSO_selected']=g1
tr,te=d[d.date<'2025-01-01'],d[d.date>='2025-01-01']; g=tune(tr)
out['gamma_TEMPORAL']={'selected':g,**{k:sc(te.pm25_win,fit(tr,v)(te)) for k,v in {'g=0':0,'g=0.5 fixed':0.5,'g tuned':g}.items()}}
out['gamma_TEMPORAL']['all_gamma']={str(gg):sc(te.pm25_win,fit(tr,gg)(te))['R2'] for gg in GR}
G=0.5
# ---- per-station bias
# A) temporal: station offsets learned from 2024 residuals (shrunk), applied to 2025
f=fit(tr,G); res=tr.pm25_win-f(tr); 
def offsets(res,st,lam):
    o=res.groupby(st).agg(['sum','count']); return (o['sum']/(o['count']+lam))
p0=f(te); rows={}
rows['no correction']=sc(te.pm25_win,p0)
for lam in [0,10,30]:
    o=offsets(res,tr.station,lam); rows[f'station offset (shrink {lam})']=sc(te.pm25_win,p0+te.station.map(o).fillna(0).values)
# in-sample check: ridge residual is ~0-mean overall, so offsets capture station level; also station dummies
out['bias_TEMPORAL_2024to2025']=rows
# B) LOSO is impossible without target-station data -> calibration with first K days of the held-out station (chronological), evaluated on the rest
out['bias_LOSO_with_K_local_days']={}
for K in [0,10,20,40]:
    Y=[];P=[]
    for st in d.station.unique():
        trn,t=d[d.station!=st],d[d.station==st].sort_values('date')
        if len(t)<K+20: continue
        f2=fit(trn,G); cal,ev=t.iloc[:K],t.iloc[K:]
        p=f2(ev); 
        if K>0: p=p+(cal.pm25_win-f2(cal)).sum()/(K+10)
        Y.append(ev.pm25_win);P.append(pd.Series(p,index=ev.index))
    # evaluate on a common set of rows: rows beyond the max K per station
    out['bias_LOSO_with_K_local_days'][K]=(pd.concat(Y),pd.concat(P))
# common eval set: drop first 40 per station in every K
common=set(); 
for st in d.station.unique():
    t=d[d.station==st].sort_values('date')
    if len(t)>=60: common|=set(t.iloc[40:].index)
res2={}
for K,(y,p) in out['bias_LOSO_with_K_local_days'].items():
    idx=[i for i in y.index if i in common]; res2[f'K={K} local days used to calibrate']=sc(y.loc[idx],p.loc[idx])
res2['n_rows']=len(idx); out['bias_LOSO_with_K_local_days']=res2
json.dump(out,open('phase3_tune_results.json','w'),indent=1,default=float); print(json.dumps(out,indent=1,default=float))
