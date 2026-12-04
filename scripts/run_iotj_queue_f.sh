#!/usr/bin/env bash
# IoTJ, queue F: the certificate on top of QMF and PDF (docs/plan_iotj_amend10_2026-12-04.md). No training.
#   1. witnesses judge QMF's / PDF's answers: cert_experts_dyn.py --main <run> on the lie bench and the adaptive bench
#   2. iotj_on_dynfusion_score.py: checks, tables, predictions O1-O6
#
#   SMOKE=1 bash scripts/run_iotj_queue_f.sh    code check (about a minute): fold 0, seed 0 of two runs; the clean
#                                               outputs must reproduce the stored runs. No scoring.
#   bash scripts/run_iotj_queue_f.sh            full run (about 20-30 min, GPU)
#
# Skips any output that already exists. Log: logs/iotj_queue_f.log ; scorer output: logs/iotj_on_dynfusion_score.log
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
    || echo "$(date -Is) FAILED iotj queue F: $* (folds $FOLDS seeds $SEEDS)" >> runs/failures.txt
  echo "=== took $(( $(date +%s) - t0 )) s"
}

{
echo "START iotj F $(date -Is) at $(git rev-parse --short HEAD) | smoke $SMOKE | folds $FOLDS | seeds $SEEDS"
if [ "$SMOKE" = 1 ]; then
  step $CE/experts_d1v2_${S}_main-qmf.parquet scripts/cert_experts_dyn.py --dataset d1v2 --main qmf
  step $CE/experts_d2v_${S}_main-pdf_s3_adapt.parquet scripts/cert_experts_dyn.py --dataset d2v --conditions adapt --main pdf_s3
  echo "SMOKE F DONE $(date -Is)"
else
  for D in d1v2 d2v d3; do
    case $D in d1v2) MS="qmf pdf" ;; d2v) MS="qmf_s3 pdf_s3" ;; d3) MS="qmf_w pdf_w" ;; esac
    for M in $MS; do
      step $CE/experts_${D}_${S}_main-${M}.parquet scripts/cert_experts_dyn.py --dataset $D --main $M
      step $CE/experts_${D}_${S}_main-${M}_adapt.parquet scripts/cert_experts_dyn.py --dataset $D --conditions adapt --main $M
    done
  done
  echo "STEP 1 DONE (witnesses judging QMF / PDF) $(date -Is)"
  python scripts/iotj_on_dynfusion_score.py 2>&1 | tee logs/iotj_on_dynfusion_score.log
  echo "ALL DONE iotj F $(date -Is)"
fi
} 2>&1 | tee -a logs/iotj_queue_f.log
