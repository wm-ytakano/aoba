#!/usr/bin/env bash
# Budgets, every observation score (in parallel) and the CAMS AOD comparison of one finished run year.
#   scripts/tracer_eval/score_all.sh /mnt/ssd/aoba_outputs/tracer_eval/<name>/<year> <year>
# Scores go to <run>/analysis/score_*.json; the printed tables to <run>/analysis/*.txt.
set -euo pipefail
run=$1; year=$2
source "$(dirname "$0")/../../config/tracer_eval/env.sh"
mkdir -p "$run/analysis"
python scripts/tracer_eval/budget_summary.py "$run" > "$run/analysis/budget.txt" 2>&1 &
for s in rad precip o3 iso aeronet rnpb; do
    python scripts/tracer_eval/score_obs.py "$run" "$year" "$s" > "$run/analysis/score_$s.txt" 2>&1 &
done
cams=/mnt/ssd/aoba_outputs/obs_tracers/cams_eac4/eac4_aod550_$year.nc
if [ -f "$cams" ]; then python scripts/tracer_eval/compare_cams_aod.py "$run" "$cams" > "$run/analysis/cams.txt" 2>&1 & fi
wait
cat "$run/analysis/budget.txt"
