# SkyBreath v2: satellite PM2.5 estimation for Chennai

Bharathi Senthilkumar, Department of Aerospace Engineering, Madras Institute of Technology, Anna University, Chennai.

Core idea: estimate ground-level PM2.5 from satellite aerosol optical depth (AOD, MODIS MAIAC MCD19A2). Weather (ERA5) is an input and CPCB/TNPCB stations are ground truth. Nothing here is a forecast model.
Status: first-pass results on 2 years and 9 stations. Skill is real but modest. Not validated for any operational use.

## Run it
    pip install -r requirements.txt
    ./run.sh              # ~10 s: re-runs baselines, models, validation, tuning, VIIRS comparison from cached data/
    ./run.sh --refresh    # re-downloads MODIS/VIIRS AOD + ERA5 first (needs a NASA Earthdata bearer token in $EDL_TOKEN; ~30 min)
    cd data && python ../src/make_map.py   # sample-day map (needs the token; writes a PNG into data/)

## Layout
    src/    pull_maiac.py (MODIS AOD) pull_viirs.py (VIIRS AOD) pull_era5.py (Open-Meteo ERA5) baseline.py model_v2.py (models + conformal)
            phase3_tune.py (bias correction, gamma tuning) phase3_viirs.py (VIIRS vs MODIS) make_map.py
    data/   chennai_daily.psv   daily PM2.5 + station weather, 9 stations, 2024-25 (OpenCity 15-min files, aggregated to 10:00-14:00 IST means)
            aod_daily.csv       MODIS AOD per station-day (5x5 px window, clear-sky best-quality pixels, official CPCB coordinates)
            aod_viirs_daily.csv VIIRS AOD per station-day (7x7 px window)
            era5_daily.csv      ERA5 10-14h IST means (T, RH, wind, BLH, pressure, radiation, rain)
    results/ JSON + logs from the last run
    figures/ sample map, pipeline flowchart      docs/ editable draw.io flowchart

## Data and caveats
- Raw PM2.5 ground truth exists for 2024-25 only (OpenCity's earlier files are AQI tables). Building chennai_daily.psv from the OpenCity files was done in a browser session; that aggregation script is not in this repo.
- Station coordinates: CPCB list https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf. Gandhi Nagar/Ennore is not in it; its position is approximate.
- Only ~32-36% of station-days have clear-sky AOD (monsoon months 9-30%). 1,608 matched station-days are used.
- MODIS MCD19A2 lag is about 1 day (measured from LAADS listings).

## Results (R2, same rows, 9 stations; LOSO = leave-one-station-out; temporal = train 2024, test 2025)
| model | LOSO | temporal |
|---|---|---|
| ERA5 weather + season (no satellite) | 0.17 | 0.14 |
| ridge: AOD + season | 0.19 | 0.21 |
| ridge: AOD + ERA5 + season (raw AOD, gamma 0) | 0.23 | 0.26 |
| LightGBM: dry AOD + ERA5 | 0.29 | 0.22 |
Split-conformal 90% intervals: about +/-36 ug/m3, 96% coverage on 2025 (wide; small calibration set).

Phase 3 findings (results/phase3_*.json):
- Per-station bias correction does NOT help. Offsets learned on 2024 lower temporal R2 from 0.25 to 0.19-0.20. LOSO cannot use station offsets at all (an unseen station has no history); calibrating on the first 10-40 days of the held-out station was also worse than no correction.
- Humidity correction gamma tuned on training folds (inner station-grouped CV) always selects 0, i.e. raw AOD. Dry-AOD adds nothing here.
- Evaluation-choice audit (src/phase4_leakage.py, results/phase4_leakage_results.json): random 10-fold vs LOSO vs temporal on our data, plus 'within' R2. Leakage inflates our R2 by only ~0.04-0.06. LightGBM temporal R2 is unstable (-0.00 to 0.22) and ERA5 BLH is missing for 40% of rows. See docs/SkyBreath_Research_Position_Note.pdf.
- VIIRS VNP19A2 v002 is not a drop-in replacement for MODIS as pulled: see results/phase3_viirs_results.json.

Data: NASA LAADS DAAC MCD19A2 v061 and VNP19A2 v002; ERA5 via Open-Meteo archive API; PM2.5 from CPCB/TNPCB via OpenCity (https://data.opencity.in/dataset/chennai-hourly-air-quality-reports).

## Two ways to run it

- In a Colab session, open `SkyBreath_v2_Colab.ipynb`. It runs the same analysis on the cached data in `data/`, needs no account, and is the quickest way to see the whole thing work.
- Locally, `./run.sh` as described above.

## Author and provenance

Written in November 2026 as the second version of an earlier land-use-regression study of PM2.5 over India, which reported an R2 of 0.116 and is the reason this version is built around satellite AOD rather than station interpolation. Every number in the table above is read from the JSON files in `results/`, not estimated. Where the method failed (per-station bias correction, humidity correction, VIIRS as a MODIS substitute) the failure is reported rather than dropped.
