#!/usr/bin/env bash
# Two-month spin-up from the common G4 initial state, then one calendar year from its final restart.
#   scripts/tracer_eval/run_experiment.sh <name> <spinup.toml> <year.toml>
#   e.g. scripts/tracer_eval/run_experiment.sh fluxwash \
#          config/tracer_eval/g6_spinup_200911-200912_fluxwash.toml config/tracer_eval/g6_2010_fluxwash.toml
# Outputs go to /mnt/ssd/aoba_outputs/tracer_eval/<name>/{spinup,<year>}; about 80 min at G6 on an RTX 5090.
set -euo pipefail
name=$1; spin_cfg=$2; year_cfg=$3
source "$(dirname "$0")/../../config/tracer_eval/env.sh"
init=/mnt/ssd/aoba_outputs/tracer_eval/g4_init_200611-200910/year_0003/restart.pt
year=$(sed -n 's/^end_date = "\([0-9]\{4\}\)-.*/\1/p' "$year_cfg" | head -1); year=$((year - 1))
B=/mnt/ssd/aoba_outputs/tracer_eval/$name; mkdir -p "$B/spinup" "$B/$year"
for d in spinup "$year"; do git rev-parse HEAD > "$B/$d/code_commit.txt"; done
cp "$spin_cfg" "$B/spinup/config_input.toml"; cp "$year_cfg" "$B/$year/config_input.toml"
python -u scripts/run_aoba.py --config "$spin_cfg" --out-dir "$B/spinup" --no-resume \
    --init-from-restart "$init" --reset-clock > "$B/spinup/run.log" 2>&1
echo "spinup done: $(grep -E '^\[[0-9]{4}-' "$B/spinup/run.log" | tail -1 | cut -c1-120)"
python -u scripts/run_aoba.py --config "$year_cfg" --out-dir "$B/$year" --no-resume \
    --init-from-restart "$B/spinup/year_0001/restart.pt" --reset-clock > "$B/$year/run.log" 2>&1
echo "$year done: $(grep -E '^\[[0-9]{4}-' "$B/$year/run.log" | tail -1 | cut -c1-120)"
