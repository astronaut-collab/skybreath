#!/usr/bin/env bash
# One-command reproduction.  ./run.sh            -> re-runs all models/validation from the cached data in data/ (about 1 min, no login needed)
#                           ./run.sh --refresh  -> first re-downloads MODIS/VIIRS AOD and ERA5 (needs NASA Earthdata token in $EDL_TOKEN or /tmp/edl_token, takes ~30 min)
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p results; cd data
if [ "${1:-}" = "--refresh" ]; then
  python ../src/pull_maiac.py; python ../src/pull_viirs.py; python ../src/pull_era5.py
fi
for s in baseline model_v2 phase3_tune phase3_viirs phase4_leakage; do
  echo "== $s"; python ../src/$s.py > ../results/$s.log
done
mv -f *_results.json ../results/
echo "done. Results in results/ (JSON + logs)."
