#!/usr/bin/env bash
# Freeze plan F5 (docs/plan_iotj_freeze_2026-12-04.md): the IoTJ results re-made from a fresh clone.
#   bash scripts/check_reproducible_iotj.sh            (about 1-2 h; run inside tmux)
# Same procedure as scripts/check_reproducible.sh (journal, 14 Nov):
# 1. Clones this repository (committed state) to $CLONE and checks that its scorer code, src, configs and splits are
#    exactly those of the tag iotj-results-frozen (only docs, paper and the freeze tools may be newer).
# 2. Copies the stored model outputs (results/certificate/*.parquet) into the clone, checks every one against
#    results/FROZEN_MANIFEST_IOTJ.sha256, and DELETES in the clone every file the IoTJ scorers write, so each must be
#    re-made. The deployment-cost files (iotj_cost*.csv and their logs) are kept: they measure the machine, so a
#    re-run gives other milliseconds by nature (plan F5); they are inputs to table T12 and are fingerprinted.
# 3. Re-runs every IoTJ scorer in dependency order, writing fresh logs under the same names, then the table script.
# 4. Compares every re-made result file and every table with the frozen one (scripts/compare_outputs.py: PASS if
#    byte-identical or every number within 1e-12), and lists any log line that differs (notes only).
# Reads the project; writes only inside $CLONE. Log: $CLONE/repro_iotj.log
set -u
P="$(cd "$(dirname "$0")/.." && pwd)"
CLONE=${CLONE:-$HOME/trustmi_repro_iotj}
TAG=iotj-results-frozen
if [ -e "$CLONE" ]; then echo "$CLONE exists: remove it first (rm -rf $CLONE)"; exit 1; fi
if [ -n "$(git -C "$P" status --porcelain --untracked-files=no)" ]; then echo "uncommitted changes: commit first"; exit 1; fi
if [ ! -f "$P/results/FROZEN_MANIFEST_IOTJ.sha256" ]; then echo "no results/FROZEN_MANIFEST_IOTJ.sha256: run freeze step F3 first"; exit 1; fi
git clone -q "$P" "$CLONE" || exit 1
exec > >(tee "$CLONE/repro_iotj.log") 2>&1
cd "$CLONE"
echo "START $(date -Is) | clone of $P at $(git rev-parse --short HEAD) | tag $TAG = commit $(git rev-parse --short "$TAG^{commit}")"

echo; echo "== 1. code at the tag"
CHANGED=$(git diff --name-only "$TAG" HEAD -- . ':!docs' ':!paper' ':!scripts/make_iotj_tables.py' \
          ':!scripts/check_reproducible_iotj.sh' ':!scripts/freeze_iotj.py' ':!results/FROZEN_MANIFEST_IOTJ.sha256')
if [ -n "$CHANGED" ]; then echo "STOP: files changed since the tag:"; echo "$CHANGED"; exit 1; fi
echo "scorer code, src, configs, splits and result tables identical to the tag"

echo; echo "== 2. inputs"
ln -s "$P/trustmi-env" trustmi-env
ln -s "$P/runs" runs
source trustmi-env/bin/activate
# data/ is partly tracked by git: link every untracked file and folder of the project's data/ into the clone one by
# one (as scripts/check_reproducible.sh); norm_stats is not linked, the clone keeps its own.
python - "$P" <<'PY' || exit 1
import sys
from pathlib import Path
def link(src, dst):
    for e in src.iterdir():
        d = dst / e.name
        if e.name == "norm_stats" or d.is_symlink():
            continue
        if d.exists():
            if e.is_dir() and d.is_dir():
                link(e, d)
            continue
        d.symlink_to(e)
link(Path(sys.argv[1]) / "data", Path("data"))
if not Path("data/processed/weargait_v1_clips.parquet").exists():
    sys.exit("data link check: data/processed/weargait_v1_clips.parquet missing in the clone (monitoring needs it)")
print("data linked into the clone (norm_stats kept separate)")
PY
ln -s "$P/results/raw" results/raw
mkdir -p logs
cp "$P"/logs/iotj_cost.log "$P"/logs/iotj_cost_dynfusion.log logs/     # not re-run (see above); T12 checks against them
cp --reflink=auto "$P"/results/certificate/*.parquet results/certificate/ || exit 1
OUT_CSV="iotj_replay_per_unit.csv iotj_replay_per_sensor.csv iotj_replay_posthoc_signal.csv iotj_replay_posthoc_class.csv
 iotj_xswap_per_unit.csv iotj_xswap_per_sensor.csv iotj_adapt_per_unit.csv iotj_adapt_per_sensor.csv
 iotj_conformal_rates.csv iotj_conformal_fa_person.csv iotj_on_tmc_rates.csv iotj_on_tmc_acc.csv
 iotj_naming_rates.csv iotj_naming_rates_unadj.csv iotj_ltt_per_unit.csv iotj_setup_summary.csv iotj_monitor_summary.csv
 iotj_dynfusion_journal_per_unit.csv iotj_dynfusion_benches_per_unit.csv iotj_dynfusion_conformal_rates.csv
 iotj_on_dynfusion_per_unit.csv iotj_on_dynfusion_rates.csv iotj_on_dynfusion_acc.csv iotj_monitor_spacing_summary.csv"
OUT_PQ="iotj_ltt_draws.parquet iotj_setup_draws.parquet iotj_monitor_streams.parquet"
# every copied parquet file (model outputs and the three IoTJ parquet outputs) must be the fingerprinted one
python - "$P" <<'PY' || { echo "STOP: copied files differ from the manifest"; exit 1; }
import hashlib, sys
from pathlib import Path
ref = {}
for l in (Path(sys.argv[1]) / "results/FROZEN_MANIFEST_IOTJ.sha256").read_text().splitlines():
    if not l.startswith("#") and l.strip():
        h, n, rel = l.split("  ", 2); ref[rel] = h
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()
pq = sorted(Path("results/certificate").glob("*.parquet"))
bad = [p.as_posix() for p in pq if sha(p) != ref.get(p.as_posix())]
print(f"copied model outputs: {len(pq)} parquet files, {len(pq) - len(bad)} match the manifest")
for b in bad:
    print(f"  NOT IN MANIFEST OR DIFFERENT: {b}")
sys.exit(1 if bad else 0)
PY
for f in $OUT_CSV $OUT_PQ; do rm -f "results/certificate/$f"; done
rm -rf paper/iotj
echo "removed $(echo $OUT_CSV $OUT_PQ | wc -w) IoTJ scorer outputs and paper/iotj in the clone (they must be re-made)"

echo; echo "== 3. re-run every IoTJ scorer (dependency order), fresh logs under the frozen names"
run () { local log=$1; shift; echo "--- $(date +%T) $*"; python "$@" > "logs/$log" 2>&1 || { echo "FAILED: $* (see logs/$log)"; exit 1; }; }
run iotj_replay_score.log scripts/iotj_replay_score.py
run iotj_replay_posthoc.log scripts/iotj_replay_posthoc.py
run iotj_xswap_score.log scripts/iotj_xswap_score.py
run iotj_adapt_score.log scripts/iotj_adapt_score.py
run iotj_conformal.log scripts/iotj_conformal.py
run iotj_adapt_on_tmc.log scripts/iotj_adapt_on_tmc.py
run iotj_naming.log scripts/iotj_naming.py
run iotj_naming_unadj.log scripts/iotj_naming.py --rule unadjusted
run iotj_ltt.log scripts/iotj_ltt.py
run iotj_setup.log scripts/iotj_setup_size.py
run iotj_monitor.log scripts/iotj_monitor.py
run iotj_dynfusion_score.log scripts/iotj_dynfusion_score.py
run iotj_on_dynfusion_score.log scripts/iotj_on_dynfusion_score.py
run iotj_monitor_spacing.log scripts/iotj_monitor_spacing.py
run make_iotj_tables.log scripts/make_iotj_tables.py --out "$CLONE/paper/iotj"
tail -n 3 logs/make_iotj_tables.log

echo; echo "== 4. compare with the frozen outputs"
FILES=""; for f in $OUT_CSV $OUT_PQ; do FILES="$FILES results/certificate/$f"; done
for f in "$P"/paper/iotj/tables/*.csv; do FILES="$FILES paper/iotj/tables/$(basename "$f")"; done
LOGS=""
for l in iotj_replay_score iotj_replay_posthoc iotj_xswap_score iotj_adapt_score iotj_conformal iotj_adapt_on_tmc \
         iotj_naming iotj_naming_unadj iotj_ltt iotj_setup iotj_monitor iotj_dynfusion_score iotj_on_dynfusion_score \
         iotj_monitor_spacing; do LOGS="$LOGS logs/$l.log:logs/$l.log"; done
python scripts/compare_outputs.py --frozen "$P" --rerun "$CLONE" --files $FILES --logs $LOGS
RC=$?
echo; echo "END $(date -Is) | $([ $RC -eq 0 ] && echo 'REPRODUCED: every IoTJ output identical (or within 1e-12)' || echo 'DIFFERENCES FOUND: see above')"
exit $RC
