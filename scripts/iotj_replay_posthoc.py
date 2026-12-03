"""POST HOC (designed after seeing iotj_replay_score.py's results; descriptive only, labelled in the paper).

Why did REV3 detect SAME-activity same-person replays on WearGait-PD (AUROC 0.744, prediction R1 failed)
but not on UTD-MHAD (0.501) or MMAct (0.518)? Two candidate explanations:
  (1) timing: the body groups move in a locked rhythm, so a same-activity clip from another moment is out of
      step; the MI matcher (s4) should then carry the detection;
  (2) labels: the merged Standing class holds six balance stances, so a "same activity" donor may be a
      different stance; detection should then sit mostly in Standing.
Splits the same-activity replay AUROC (vs clean, test part) by signal (each of s1..s4 alone, and REV3) and,
for REV3, by activity class. No fitting beyond REV3's own (identical to iotj_replay_score.py), no model run.
Writes results/certificate/iotj_replay_posthoc_signal.csv and iotj_replay_posthoc_class.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cert_policy as CP
import cert_mi_score as MS
from cert_evidential_score import fit_apply, is_lie
from cert_score import auroc, unit

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
REV3 = MS.SYSTEMS[MS.MAIN][0]
SIG = {"s1": "fused model doubt (1 - msp)", "s2": "witness disagreement (JS)",
       "s3": "weakest witness support", "s4": "MI matcher (lowest pair)"}


def main():
    pd.set_option("display.width", 220)
    srows, crows = [], []
    for ds, dname in DATASETS.items():
        MS.journal_files(ds)
        df = MS.add_mi(CP.load(ds), ds)
        for fold, g in df[df.available].groupby("fold"):
            va, te = g[g.part == "val"], g[g.part == "test"]
            D = fit_apply(MS.signals(REV3)(va, ds), is_lie(va), MS.signals(REV3)(te, ds))[1]
            k = (te.condition == "clean") | te.condition.str.startswith("c_swap_same:")
            sub, Ds = te[k], D[k.to_numpy()]
            lab = sub.condition.str.startswith("c_swap_same:").to_numpy()
            u = str(unit(te))
            r = dict(dataset=ds, fold=fold, unit=u, REV3=auroc(Ds, lab))
            for s in SIG:                                    # every signal is "higher = more suspicious"
                r[s] = auroc(MS.signals([s])(sub, ds)[:, 0], lab)
            srows.append(r)
            y = sub.y.to_numpy()
            for c in np.unique(y):
                m = y == c
                crows.append(dict(dataset=ds, fold=fold, unit=u, cls=int(c), n_replay=int((lab & m).sum()),
                                  share_clean=float(m[~lab].mean()), REV3=auroc(Ds[m], lab[m])))
    sig, cls = pd.DataFrame(srows), pd.DataFrame(crows)
    print("POST HOC. Same-activity same-person replay vs clean, test part: AUROC of each signal alone "
          "(mean over units)")
    for ds, p in sig.groupby("dataset", sort=False):
        print(f"\n{DATASETS[ds]}:  REV3 {p.REV3.mean():.3f}")
        for s, lab in SIG.items():
            print(f"  {s} {lab:30s} {p[s].mean():.3f}   (units above 0.6: {int((p[s] > 0.6).sum())}/{len(p)})")
    print("\nREV3 by activity class (class index as in the dataset's loader; mean over units)")
    for ds, p in cls.groupby("dataset", sort=False):
        print(f"\n{DATASETS[ds]}:")
        q = p.groupby("cls").agg(REV3=("REV3", "mean"), share=("share_clean", "mean"), n=("n_replay", "sum"))
        for c, row in q.iterrows():
            print(f"  class {c:2d}  share of clean clips {100 * row.share:5.1f}%   replays {int(row.n):7d}   "
                  f"REV3 AUROC {row.REV3:.3f}")
    sig.to_csv(MS.RES / "iotj_replay_posthoc_signal.csv", index=False)
    cls.to_csv(MS.RES / "iotj_replay_posthoc_class.csv", index=False)
    print("\nsaved: results/certificate/iotj_replay_posthoc_signal.csv, iotj_replay_posthoc_class.csv")


if __name__ == "__main__":
    main()
