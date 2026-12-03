#!/usr/bin/env bash
# IoTJ amendment 9, check 3: the train.py changes leave every existing model unchanged.
# Trains b4 and tmc on UTD-MHAD (d1v2), fold 0, seed 0, in two temporary clones of this repo: one at the commit
# BEFORE amendment 9's code, one at the current commit. Their stored predictions (val and test: answers,
# confidences, logits) must be bit-identical. Same machine, same environment, so any difference is the code.
#
#   bash scripts/check_unchanged_amend9.sh <commit before amendment 9 code>
#
# Output: logs/check_unchanged_amend9.log. Temporary clones in ~/trustmi_check_amend9 (deletable afterwards).
set -u
P=$(cd "$(dirname "$0")/.." && pwd)
BASE=${1:?usage: bash scripts/check_unchanged_amend9.sh <commit before amendment 9 code>}
T=$HOME/trustmi_check_amend9
mkdir -p "$P/logs"
{
echo "check 3 (amendment 9) $(date -Is): base $BASE vs head $(git -C "$P" rev-parse --short HEAD)"
rm -rf "$T"; mkdir -p "$T"
for tag in base head; do
  git clone -q "$P" "$T/$tag"
  if [ "$tag" = base ]; then git -C "$T/$tag" checkout -q "$BASE"; fi
  rm -rf "$T/$tag/data"; ln -s "$P/data" "$T/$tag/data"          # data is not in git: share it read-only
done
source "$P/trustmi-env/bin/activate"
for tag in base head; do
  for m in b4 tmc; do
    (cd "$T/$tag" && python scripts/train.py --dataset d1v2 --model "$m" --fold 0 --seed 0)
  done
done
python - "$T" <<'EOF'
import sys
import numpy as np
import pandas as pd
from pathlib import Path
T = Path(sys.argv[1])
bad = 0
for m in ("b4", "tmc"):
    for part in ("val", "test"):
        f = f"runs/BASE_d1v2_{m}_loso_f00_s0/preds_{part}.parquet"
        a, b = pd.read_parquet(T / "base" / f), pd.read_parquet(T / "head" / f)
        cols = ["trial", "true", "pred", "msp", "entropy", "energy"]
        same = a[cols].equals(b[cols]) and np.array_equal(np.stack(a.logits), np.stack(b.logits))
        bad += not same
        print(f"{m:4s} {part:4s}: {len(a)} clips, {'bit-identical' if same else 'DIFFERENT'}")
print("check 3 PASSED" if bad == 0 else "check 3 FAILED")
EOF
} 2>&1 | tee "$P/logs/check_unchanged_amend9.log"
