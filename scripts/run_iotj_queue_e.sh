#!/usr/bin/env bash
# IoTJ, queue E: score QMF and PDF (docs/plan_iotj_amend9_2026-12-03.md, section 6). No training.
#   1. cert_dynfusion.py on every dataset and bench (lies, xswap, adapt, faults, faults2), plus the papers'-settings
#      runs on UTD-MHAD (lies only: the version choice needs nothing else)
#   2. iotj_dynfusion_score.py: version choice, checks, tables, predictions Q1-Q5
#
#   SMOKE=1 bash scripts/run_iotj_queue_e.sh    code check (about a minute): fold 0, seed 0 of three benches; the
#                                               clean outputs must reproduce the stored runs. No scoring.
#   bash scripts/run_iotj_queue_e.sh            full run (well under an hour, GPU)
#
# Skips any output that already exists. Log: logs/iotj_queue_e.log ; scorer output: logs/iotj_dynfusion_score.log
set -u
cd "$(dirname "$0")/.."
mkdir -p logs runs
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "uncommitted changes: commit first, so the results belong to one git version"; exit 1
fi
source trustmi-env/bin/activate
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then FOLDS=0; SEEDS=0; else FOLDS=all; SEEDS=0,1,2; fi
CE=results/certificate
if [ "$FOLDS" = all ]; then S="all_s${SEEDS//,/-}"; else S="f${FOLDS//,/-}_s${SEEDS//,/-}"; fi

step () {      # output-file script args... : run unless the output exists
  local out=$1; shift
  if [ -f "$out" ]; then echo "skip (exists): $out"; return; fi
  echo; echo "=== $(date -Is) RUN $* -> $out"
  local t0=$(date +%s)
  python "$@" --folds "$FOLDS" --seeds "$SEEDS" \
    || echo "$(date -Is) FAILED iotj queue E: $* (folds $FOLDS seeds $SEEDS)" >> runs/failures.txt
  echo "=== took $(( $(date +%s) - t0 )) s"
}

sfx () { case $1 in lies) echo "" ;; *) echo "_$1" ;; esac; }

{
echo "START iotj E $(date -Is) at $(git rev-parse --short HEAD) | smoke $SMOKE | folds $FOLDS | seeds $SEEDS"
if [ "$SMOKE" = 1 ]; then
  step $CE/dynfusion_d1v2_${S}.parquet scripts/cert_dynfusion.py --dataset d1v2 --conditions lies
  step $CE/dynfusion_d2v_${S}_adapt.parquet scripts/cert_dynfusion.py --dataset d2v --conditions adapt
  step $CE/dynfusion_d3_${S}_faults2.parquet scripts/cert_dynfusion.py --dataset d3 --conditions faults2
  echo "SMOKE E DONE $(date -Is)"
else
  step $CE/dynfusion_d1v2_${S}_paper.parquet scripts/cert_dynfusion.py --dataset d1v2 --conditions lies --paper-settings
  for D in d1v2 d2v d3; do
    for B in lies xswap adapt faults faults2; do
      step $CE/dynfusion_${D}_${S}$(sfx $B).parquet scripts/cert_dynfusion.py --dataset $D --conditions $B
    done
  done
  echo "STEP 1 DONE (QMF / PDF outputs on every bench) $(date -Is)"
  python scripts/iotj_dynfusion_score.py 2>&1 | tee logs/iotj_dynfusion_score.log
  echo "ALL DONE iotj E $(date -Is)"
fi
} 2>&1 | tee -a logs/iotj_queue_e.log
