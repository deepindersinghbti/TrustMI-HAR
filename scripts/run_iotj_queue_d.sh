#!/usr/bin/env bash
# IoTJ, queue D: training runs for the dynamic-fusion baselines QMF and PDF (docs/plan_iotj_amend9_2026-12-03.md).
#   D1  UTD-MHAD (d1v2), 8 folds x 3 seeds: qmf, pdf (our protocol) and qmf_p, pdf_p (papers' lr / weight decay)
#   D3  WearGait-PD (d3), 10 folds x 3 seeds: qmf_w, pdf_w
#   D2  MMAct (d2v), 20 folds x 3 seeds: qmf_s3, pdf_s3
#
#   SMOKE=1 bash scripts/run_iotj_queue_d.sh    code check (about 15 min): every new model overfits 8 clips, then ONE
#                                               real run (fold 0, seed 0) of each main model, timed, and check 5
#                                               (fused accuracy not below the worst single-sensor witness)
#   bash scripts/run_iotj_queue_d.sh            full run (about 9-10 h)
#
# Skips finished runs (results/raw/<id>.parquet), so it can simply be started again after any stop.
# Log: logs/iotj_queue_d.log (via tee) ; failed runs: runs/failures.txt
set -u
cd "$(dirname "$0")/.."
mkdir -p logs runs
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "uncommitted changes: commit first, so every run records a clean git version"; exit 1
fi
source trustmi-env/bin/activate

nfolds () { case $1 in d1v2) echo 8 ;; d2v) echo 20 ;; d3) echo 10 ;; esac; }

extra () {     # papers' learning rate and weight decay for the _p fairness runs (plan section 2, D3)
  case $1 in qmf_p) echo "--lr 1e-4 --wd 1e-5" ;; pdf_p) echo "--lr 1e-4 --wd 0.01" ;; *) echo "" ;; esac
}

run () {       # dataset model : 3 seeds x all folds (seed-major)
  local D=$1 m=$2 NF
  NF=$(nfolds "$D")
  for s in 0 1 2; do
    for f in $(seq 0 $((NF - 1))); do
      id=$(printf "BASE_%s_%s_loso_f%02d_s%d" "$D" "$m" "$f" "$s")
      [ -f "results/raw/$id.parquet" ] && continue
      python scripts/train.py --dataset "$D" --model "$m" --fold "$f" --seed "$s" $(extra "$m") \
        || echo "$(date -Is) FAILED $id" >> runs/failures.txt
    done
  done
}

{
if [ "${SMOKE:-0}" = 1 ]; then
  echo "SMOKE D $(date -Is) at $(git rev-parse --short HEAD)"
  for pair in d1v2:qmf d1v2:pdf d3:qmf_w d3:pdf_w d2v:qmf_s3 d2v:pdf_s3; do
    D=${pair%%:*}; m=${pair#*:}
    python scripts/train.py --dataset "$D" --model "$m" --fold 0 --smoke || echo "SMOKE FAILED $m"
  done
  for pair in d1v2:qmf d1v2:pdf d3:qmf_w d3:pdf_w d2v:qmf_s3 d2v:pdf_s3; do
    D=${pair%%:*}; m=${pair#*:}
    t0=$(date +%s)
    python scripts/train.py --dataset "$D" --model "$m" --fold 0 --seed 0 || echo "SMOKE FAILED $m full run"
    echo "timing: $D $m fold 0 seed 0 took $(( $(date +%s) - t0 )) s"
  done
  python - <<'EOF'
# check 5: on fold 0 seed 0 the fused test accuracy is not below the worst single-sensor witness
import pandas as pd
from pathlib import Path
R = Path("results/raw")
W = dict(d1v2=["b1_video", "b1_skel", "b1_imu"], d2v=["b1_watch", "b1_phone", "b1_video"],
         d3=["b1_arms", "b1_trunk", "b1_legs"])
NEW = dict(d1v2=["qmf", "pdf"], d2v=["qmf_s3", "pdf_s3"], d3=["qmf_w", "pdf_w"])
def acc(ds, m):
    f = R / f"BASE_{ds}_{m}_loso_f00_s0.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    return float(d[(d.part == "test") & (d.metric == "acc")].value.iloc[0])
bad = 0
for ds in W:
    wit = {m: acc(ds, m) for m in W[ds]}
    known = [v for v in wit.values() if v is not None]
    worst = min(known) if known else None
    for m in NEW[ds]:
        a = acc(ds, m)
        if a is None or worst is None:
            print(f"check 5 {ds} {m}: SKIPPED (missing {'model' if a is None else 'witness'} result)")
            continue
        ok = a >= worst
        bad += not ok
        print(f"check 5 {ds} {m}: test acc {a:.3f} vs worst witness {worst:.3f} -> {'ok' if ok else 'FAIL'}")
print("check 5 PASSED" if bad == 0 else "check 5 FAILED")
EOF
  echo "SMOKE D DONE $(date -Is)"
  exit 0
fi

echo "START D $(date -Is) at $(git rev-parse --short HEAD)"
for m in qmf pdf qmf_p pdf_p; do run d1v2 "$m"; done
echo "STEP D1 DONE (UTD-MHAD, incl. papers' settings) $(date -Is)"
for m in qmf_w pdf_w; do run d3 "$m"; done
echo "STEP D3 DONE (WearGait-PD) $(date -Is)"
for m in qmf_s3 pdf_s3; do run d2v "$m"; done
echo "ALL DONE D $(date -Is)"
} 2>&1 | tee -a logs/iotj_queue_d.log
