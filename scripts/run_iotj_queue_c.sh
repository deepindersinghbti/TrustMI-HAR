#!/usr/bin/env bash
# IoTJ, queue C: plan amendment 2 (docs/plan_iotj_amend2_2026-12-03.md). The witnesses judge TMC's answers on the
# adaptive bench (--main <tmc> --conditions adapt). NO training. MI and evidential outputs of the adapt bench are
# reused (they do not depend on the main model).
#
#   SMOKE=1 bash scripts/run_iotj_queue_c.sh    smoke run: fold 0 seed 0, timed
#   bash scripts/run_iotj_queue_c.sh            full run (all folds, seeds 0,1,2)
#
# Log: logs/iotj_queue_c.log ; failures: runs/failures.txt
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

step () {
  local out=$1; shift
  if [ -f "$out" ]; then echo "skip (exists): $out"; return; fi
  echo; echo "=== $(date -Is) RUN $* -> $out"
  local t0=$(date +%s)
  python "$@" --folds "$FOLDS" --seeds "$SEEDS" \
    || echo "$(date -Is) FAILED iotj queue C: $* (folds $FOLDS seeds $SEEDS)" >> runs/failures.txt
  echo "=== took $(( $(date +%s) - t0 )) s"
}

{
echo "START iotj C $(date -Is) at $(git rev-parse --short HEAD) | smoke $SMOKE | folds $FOLDS | seeds $SEEDS"
for D in d1v2 d2v d3; do
  case $D in d1v2) M=tmc ;; d2v) M=tmc_s3 ;; d3) M=tmc_w ;; esac
  step $CE/experts_${D}_${S}_main-${M}_adapt.parquet scripts/cert_experts.py --dataset $D --conditions adapt --main $M
done
echo "ALL DONE iotj C $(date -Is)"
} 2>&1 | tee -a logs/iotj_queue_c.log
