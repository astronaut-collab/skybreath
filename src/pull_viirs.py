"""VIIRS version: VNP19A2 v002 (Suomi-NPP, collection 5200), 750 m grid, 7x7 window (~5.2 km). Original MODIS docstring: Pull MAIAC AOD (MCD19A2 v061, tile h25v07) for each day and extract a 5x5 km-pixel-window mean AOD at each CPCB station.
Station coordinates from CPCB CAAQMS list (Gandhi Nagar_Ennore approximate).
Needs EDL bearer token in /tmp/edl_token. Resumable: appends to aod_daily.csv."""
import os, os, sys, math, csv, datetime as dt, requests, numpy as np, tempfile
from concurrent.futures import ThreadPoolExecutor
import h5py
ST={'Alandur Bus Depot':(12.9099,80.1077),'Arumbakkam':(13.0664,80.2112),'Gandhi Nagar_Ennore':(13.2127,80.3217),
'Kodungaiyur':(13.1278,80.2642),'Manali':(13.1645,80.2629),'Manali Village':(13.1662,80.2584),
'Perungudi':(12.9533,80.2357),'Royapuram':(13.1036,80.2909),'Velachery Res. Area':(13.0052,80.2398)}
# Coordinates: CPCB CAAQMS list https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf for 8 stations; Gandhi Nagar_Ennore is NOT in that list, its position is approximate
R=6371007.181; T=1111950.5196666666; px=T/1500; h,v=25,7; x0=-20015109.354+h*T; y0=10007554.677-v*T
PIX={k:(int((y0-R*math.radians(la))/px), int((R*math.radians(lo)*math.cos(math.radians(la))-x0)/px)) for k,(la,lo) in ST.items()}
tok=(os.environ.get('EDL_TOKEN') or open('/tmp/edl_token').read().strip()); H={'Authorization':'Bearer '+tok}
out='aod_viirs_daily.csv'
done=set()
if os.path.exists(out): done={l.split(',')[0] for l in open(out)}
def job(day):
    ds=day.isoformat()
    if ds in done: return []
    base=f'https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/5200/VNP19A2/{day.year}/{day.timetuple().tm_yday:03d}'
    try:
        r=requests.get(base+'.csv',headers=H,timeout=60); fn=[l.split(',')[0] for l in r.text.splitlines() if 'h25v07' in l][0]
        r=requests.get(base+'/'+fn,headers=H,timeout=180); assert r.content[:4]==b'\x89HDF', 'not hdf'
        p=tempfile.mktemp(suffix='.h5'); open(p,'wb').write(r.content)
        f=h5py.File(p); g=f['HDFEOS/GRIDS/grid750m/Data Fields']; a=g['Optical_Depth_055'][:].astype(float); q=g['AOD_QA'][:].astype(np.int64); f.close(); os.remove(p)
        rows=[]
        for k,(ro,co) in PIX.items():
            w=a[:,ro-3:ro+4,co-3:co+4]; qq=q[:,ro-3:ro+4,co-3:co+4]
            ok=(w!=-28672)&(((qq>>0)&7)==1)&(((qq>>5)&7)==0)&(((qq>>8)&15)!=7)   # clear cloud mask, adjacency normal (no neighbour cloud), not climatology-filled. NB: VNP19A2 v002 valid pixels carry QA-AOD codes 5/7 contrary to the documented bit table, so the QA-AOD==best test used for MODIS is not usable here
            ok_any=(w!=-28672)
            rows.append(f'{ds},{k},{(w[ok].mean()*0.001 if ok.any() else "")},{int(ok.sum())},{(w[ok_any].mean()*0.001 if ok_any.any() else "")},{int(ok_any.sum())}')
        return rows
    except Exception as e:
        sys.stderr.write(f'{ds} ERR {e}\n'); return []
days=[dt.date(2024,1,1)+dt.timedelta(i) for i in range(731)]
with ThreadPoolExecutor(20) as ex, open(out,'a') as fo:
    for rows in ex.map(job,days):
        for r in rows: fo.write(r+'\n')
        fo.flush()
