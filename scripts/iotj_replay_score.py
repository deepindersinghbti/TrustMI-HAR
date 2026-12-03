"""IoTJ plan (docs/plan_iotj_2026-12-03.md), Part A.2: the existing swaps under their threat-model names.

  s_swap:<sensor>       -> same-person replay, DIFFERENT activity   (the stored lie; unchanged)
  c_swap_same:<sensor>  -> same-person replay, SAME activity         (stored as a control)

No model is run. Reads the stored journal files exactly as scripts/cert_mi_score.py does and recomputes REV3
(the main certificate) with the same functions: logistic score on s1..s4, fitted on each fold's validation
people (positives s_swap, negatives clean / c_swap_same / h_all), applied unchanged to the test people.

CHECK FIRST: the recomputed REV3 lie AUROC per unit must equal the stored mi_<ds>_per_subject.csv
(revision 1) to 1e-9, or the script stops.

Measures, per unit (UTD-MHAD / MMAct: test person; WearGait-PD: fold), test rows only:
  auroc_diff   REV3 score, s_swap rows vs clean rows            (replay, different activity)
  auroc_same   REV3 score, c_swap_same rows vs clean rows       (replay, same activity)
  *_msp        the same with confidence alone (1 - msp), as a reference
  changed_*    share of replay rows whose main-model answer differs from the same clip's clean answer
               (same fold, part, seed, clip)
  wrong_*      share of replay rows whose main-model answer is wrong
Predictions (plan A.6), verdict on the mean over units:
  R1  auroc_same < 0.65 on every dataset
  R2  changed_same < 10% on every dataset
Writes results/certificate/iotj_replay_per_unit.csv and iotj_replay_per_sensor.csv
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
from cert_score import auroc, fmt, unit

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
REV3 = MS.SYSTEMS[MS.MAIN][0]                    # ["s1", "s2", "s3", "s4"]
OUT = MS.RES


def changed_and_wrong(te, kind):
    """For the test rows of one replay kind: answer changed vs the clean answer of the same clip, and wrong."""
    key = ["fold", "part", "seed", "clip"]
    clean = te[te.condition == "clean"][key + ["pred"]].rename(columns={"pred": "pred_clean"})
    r = te[te.condition.str.startswith(kind + ":")].merge(clean, on=key, how="left", validate="many_to_one")
    if r.pred_clean.isna().any():
        raise SystemExit(f"{kind}: {int(r.pred_clean.isna().sum())} rows have no clean twin: stop and paste this")
    return r, (r.pred != r.pred_clean).to_numpy(), (r.pred != r.y).to_numpy()


def score_dataset(ds):
    MS.journal_files(ds)
    df = MS.add_mi(CP.load(ds), ds)
    feats = MS.signals(REV3)
    rows, srows = [], []
    for fold, g in df[df.available].groupby("fold"):
        va, te = g[g.part == "val"], g[g.part == "test"]
        Dt = fit_apply(feats(va, ds), is_lie(va), feats(te, ds))[1]       # exactly as per_subject
        te = te.assign(D=Dt, conf=1 - te.msp.to_numpy())
        u = unit(te)
        r = dict(dataset=ds, fold=fold, unit=str(u), lie_auroc_check=auroc(Dt, is_lie(te)))
        clean = te.condition == "clean"
        for kind, tag in (("s_swap", "diff"), ("c_swap_same", "same")):
            k = te.condition.str.startswith(kind + ":")
            sub = te[clean | k]
            lab = sub.condition.str.startswith(kind + ":").to_numpy()
            r[f"auroc_{tag}"] = auroc(sub.D, lab)
            r[f"auroc_{tag}_msp"] = auroc(sub.conf, lab)
            rr, ch, wr = changed_and_wrong(te, kind)
            r[f"n_{tag}"], r[f"changed_{tag}"], r[f"wrong_{tag}"] = len(rr), ch.mean(), wr.mean()
            for sen in CP.EXP[ds]:                                           # per sensor
                ks = (te.condition == f"{kind}:{sen}").to_numpy()
                subs = te[clean.to_numpy() | ks]
                labs = (subs.condition == f"{kind}:{sen}").to_numpy()
                m = (rr.attacked == sen).to_numpy()
                srows.append(dict(dataset=ds, fold=fold, unit=str(u), kind=tag, sensor=sen, n=int(m.sum()),
                                  auroc=auroc(subs.D, labs), auroc_msp=auroc(subs.conf, labs),
                                  changed=ch[m].mean() if m.any() else np.nan,
                                  wrong=wr[m].mean() if m.any() else np.nan))
        r["clean_wrong"] = float((te[clean].pred != te[clean].y).mean())
        rows.append(r)
    per = pd.DataFrame(rows)

    # CHECK: REV3 lie AUROC must equal the stored paper numbers (revision 1)
    stored = pd.read_csv(OUT / f"mi_{ds}_per_subject.csv")
    stored = stored[(stored.system == MS.MAIN) & (stored.revision == 1)]
    stored = stored.assign(unit=stored.subject.astype(str)).set_index("unit").lie_auroc
    dev = float(np.max(np.abs(per.set_index("unit").lie_auroc_check - stored.loc[per.unit].to_numpy())))
    if len(stored) != len(per) or dev > 1e-9:
        raise SystemExit(f"{ds}: REV3 lie AUROC differs from the stored file by {dev:.2e}: stop and paste this")
    print(f"check ({DATASETS[ds]}): REV3 lie AUROC reproduces the stored numbers exactly "
          f"(largest difference {dev:.1e}, {len(per)} units)")
    return per, pd.DataFrame(srows)


def report(per, sen):
    print("\n=== Same-person replay (test part, mean [95% CI] over units; REV3 = main certificate, revision-1 fit)")
    for ds, p in per.groupby("dataset", sort=False):
        print(f"\n{DATASETS[ds]} ({len(p)} units; main model wrong on {100 * p.clean_wrong.mean():.1f}% of clean clips)")
        for tag, label in (("diff", "different activity (stored lie)"), ("same", "same activity")):
            print(f"  replay, {label}:  n = {int(p[f'n_{tag}'].sum())} rows")
            print(f"    detection AUROC vs clean   REV3 {fmt(p[f'auroc_{tag}'])}   confidence {fmt(p[f'auroc_{tag}_msp'])}")
            print(f"    answer changed  {fmt(p[f'changed_{tag}'], 100, 1)}   answer wrong {fmt(p[f'wrong_{tag}'], 100, 1)}")
        s = sen[sen.dataset == ds]
        print("  by sensor (REV3 AUROC / answer changed %):")
        for (tag, sn), q in s.groupby(["kind", "sensor"], sort=False):
            print(f"    {tag:4s} {sn:6s} AUROC {q.auroc.mean():.3f}   changed {100 * q.changed.mean():5.1f}%")
    print("\n=== Predictions (plan A.6; verdict on the mean over units)")
    m = per.groupby("dataset", sort=False)[["auroc_same", "changed_same"]].mean()
    r1 = all(m.auroc_same < 0.65)
    r2 = all(m.changed_same < 0.10)
    print("  R1 same-activity replay AUROC < 0.65 on every dataset: "
          + ", ".join(f"{DATASETS[d]} {v:.3f}" for d, v in m.auroc_same.items()) + f"  -> {'HELD' if r1 else 'FAILED'}")
    print("  R2 answer changed < 10% on every dataset: "
          + ", ".join(f"{DATASETS[d]} {100 * v:.1f}%" for d, v in m.changed_same.items()) + f"  -> {'HELD' if r2 else 'FAILED'}")


def main():
    pd.set_option("display.width", 220)
    parts = [score_dataset(ds) for ds in DATASETS]
    per = pd.concat([p for p, _ in parts], ignore_index=True)
    sen = pd.concat([s for _, s in parts], ignore_index=True)
    report(per, sen)
    per.to_csv(OUT / "iotj_replay_per_unit.csv", index=False)
    sen.to_csv(OUT / "iotj_replay_per_sensor.csv", index=False)
    print("\nsaved: results/certificate/iotj_replay_per_unit.csv, iotj_replay_per_sensor.csv")


if __name__ == "__main__":
    main()
