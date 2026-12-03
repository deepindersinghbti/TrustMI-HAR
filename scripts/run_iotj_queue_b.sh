#!/usr/bin/env bash
# IoTJ, queue B: Part A.4 of docs/plan_iotj_2026-12-03.md (adaptive attacker, --conditions adapt: K = 10 candidates per clip and sensor). NO training.
# Every model of the lie bench runs on the new bench (test part only): witnesses + main model + backups (experts),
# the own MI matcher, TMC and ECML; UTD-MHAD, MMAct and WearGait-PD.
#
#   SMOKE=1 bash scripts/run_iotj_queue_b.sh    smoke run: fold 0 seed 0, timed
#   bash scripts/run_iotj_queue_b.sh            full run (all folds, seeds 0,1,2)
#
# Steps run ONE AT A TIME. A step whose output exists is skipped, so the script can be started again after any stop.
# Log: logs/iotj_queue_b.log ; failures: runs/failures.txt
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
    || echo "$(date -Is) FAILED iotj queue B: $* (folds $FOLDS seeds $SEEDS)" >> runs/failures.txt
  echo "=== took $(( $(date +%s) - t0 )) s"
}

{
echo "START iotj B $(date -Is) at $(git rev-parse --short HEAD) | smoke $SMOKE | folds $FOLDS | seeds $SEEDS"
for D in d1v2 d2v d3; do
  case $D in
    d1v2) X=b4_noimu,b4_noskel,b4_novideo ;;
    d2v)  X=b4s_nowatch,b4s_nophone,b4s ;;
    d3)   X=b4w_noarms,b4w_notrunk,b4w_nolegs ;;
  esac
  step $CE/experts_${D}_${S}_adapt.parquet scripts/cert_experts.py --dataset $D --conditions adapt --extra-models $X
  step $CE/mi_${D}_own_${S}_adapt.parquet scripts/cert_mi.py --dataset $D --version own --conditions adapt
  step $CE/evidential_${D}_${S}_adapt.parquet scripts/cert_evidential.py --dataset $D --conditions adapt
done
echo "ALL DONE iotj B $(date -Is)"
} 2>&1 | tee -a logs/iotj_queue_b.log
