"""IoTJ plan amendment 2 (docs/plan_iotj_amend2_2026-12-03.md): REV3 judging TMC's answers ("REV3 on TMC")
against its own white-box adaptive attacker.

  REV3 on TMC   REV3's signals with TMC as the judged model (witnesses judge TMC's answers), fitted frozen on the
                validation lie bench of the stored on-TMC run; naming as REV3; drop = TMC without the named sensor
  attacker      per clip and sensor, the candidate with the lowest REV3-on-TMC score among those that change TMC's
                answer, else the lowest score (scripts/iotj_adapt_score.attack)
  alarm         the three calibrations of B.1 (scripts/iotj_conformal.Calib: val, enroll, matched)

CHECKS FIRST (stop on failure): (1) REV3-on-TMC lie AUROC, naming and lie-clip accuracy (revision 1) equal the stored
mi_<ds>_on_<tmc>_per_subject.csv to 1e-9; (2) the adaptive bench's clean rows equal the lie bench's clean test rows
(on-TMC files); (3) every candidate-0 row equals the stored s_swap row of the on-TMC lie bench; (4) the experts
file's main answers equal the evidential file's TMC answers (>= 99.9%, as cert_mi_score.py requires).

Compares, at enroll alpha = 0.05 and at matched 5% false alarms, with REV3 (on its own fused model) and TMC alone
from results/certificate/iotj_conformal_rates.csv. Grades N1-N3.
  python scripts/iotj_adapt_on_tmc.py                 full run
  python scripts/iotj_adapt_on_tmc.py --tag f0_s0     smoke files (code check only)
Writes results/certificate/iotj_on_tmc_rates[_<tag>].csv and iotj_on_tmc_acc[_<tag>].csv
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cert_policy as CP
import cert_mi_score as MS
import iotj_adapt_score as IA
import iotj_conformal as CF
from cert_evidential_score import is_lie, ev_drop, name, RES, EVFILE
from cert_fault_score import Frozen, check_clean, FULL
from cert_score import auroc, unit, fmt

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
TMC = {"d1v2": "tmc", "d2v": "tmc_s3", "d3": "tmc_w"}
REV3_SIG, REV3_RULES = MS.SYSTEMS[MS.MAIN]
KEYS = MS.KEYS
SYS = "REV3 on TMC"


def with_ev(ex, ev, mn, label):
    """Attach TMC's drop answers; TMC's own answer must equal the experts file's main answer."""
    evm = ev[ev.method == mn]
    drops = [c for c in evm.columns if c.startswith("drop_pred_")]
    m = ex.merge(evm[KEYS + ["pred"] + drops].rename(columns={"pred": "pred_ev"}), on=KEYS, how="inner",
                 validate="one_to_one")
    agree = (m.pred == m.pred_ev).mean()
    if len(m) != len(ex) or agree < 0.999:
        raise SystemExit(f"{label}: experts and evidential rows do not match ({len(m)}/{len(ex)}, "
                         f"answers agree {agree:.4f}): stop and paste this")
    print(f"check 4 ({label}): {len(m)} rows, main answers equal TMC's on {100 * agree:.2f}%")
    return m


def load(ds, tag):
    mn = TMC[ds]
    MS.journal_files(ds)
    ev_l = pd.read_parquet(RES / f"{EVFILE[ds]}.parquet")
    lie = pd.read_parquet(RES / f"experts_{ds}_{FULL}_main-{mn}.parquet")
    lie = with_ev(lie.assign(pred=lie.pred_fused), ev_l, mn, f"{ds} lie on {mn}")
    lie = MS.add_mi(lie, ds)
    a = pd.read_parquet(RES / f"experts_{ds}_{tag}_main-{mn}_adapt.parquet")
    mi = pd.read_parquet(RES / f"mi_{ds}_own_{tag}_adapt.parquet")
    cols = [c for c in mi.columns if c.startswith(("pmi_", "mi_", "s4"))]
    a = a.assign(pred=a.pred_fused).merge(mi[KEYS + cols], on=KEYS, how="inner", validate="one_to_one")
    a = with_ev(a, pd.read_parquet(RES / f"evidential_{ds}_{tag}_adapt.parquet"), mn, f"{ds} adapt on {mn}")
    return mn, lie[lie.available], a[a.available]


def score(ds, tag):
    mn, lie, a = load(ds, tag)
    feat_cols = ["pred", "msp", "exp_js", "s4"] + [f"exp_support_{m}" for m in CP.EXP[ds]]
    check_clean(lie[lie.part == "test"], a[a.part == "test"], feat_cols, f"{ds} adapt on {mn}")       # check 2
    c0 = a[a.condition.str.endswith(":c0")]                                                         # check 3
    sw = lie[(lie.part == "test") & lie.condition.str.startswith("s_swap:")]
    m = c0.merge(sw, on=["fold", "seed", "clip", "attacked"], suffixes=("_a", "_l"), how="left", validate="one_to_one")
    if m[[f"{c}_l" for c in feat_cols]].isna().any().any():
        raise SystemExit(f"{ds}: candidate-0 rows missing from the on-TMC lie bench: stop and paste this")
    w3 = max(float(np.max(np.abs(m[f"{c}_a"].to_numpy(float) - m[f"{c}_l"].to_numpy(float)))) for c in feat_cols)
    if w3 > 1e-9:
        raise SystemExit(f"{ds}: candidate 0 differs from the stored s_swap (on TMC) by {w3:.2e}: stop and paste this")
    print(f"check 3 ({DATASETS[ds]}): {len(c0)} candidate-0 rows equal the stored s_swap rows (largest diff {w3:.1e})")

    stored = pd.read_csv(RES / f"mi_{ds}_on_{mn}_per_subject.csv").query("revision == 1")
    feats = MS.signals(REV3_SIG)
    recs, acc, chk = [], [], 0.0
    for fold in sorted(a.fold.unique()):
        g = lie[lie.fold == fold]
        va, te = g[g.part == "val"], g[g.part == "test"]
        fz = Frozen(va, ds, feats, REV3_RULES, ev_drop, 1)
        Dv = fz.apply(va)[0]
        Dt, named_t, final_t, _ = fz.apply(te)
        u = str(unit(te))
        lt = is_lie(te)                                                                             # check 1
        s = stored[(stored.system == MS.MAIN) & (stored.subject.astype(str) == u)].iloc[0]
        got = dict(lie_auroc=auroc(Dt, lt), naming=np.mean(named_t[lt] == te.attacked.to_numpy()[lt]),
                   acc_policy_lie=np.mean(final_t[lt] == te.y.to_numpy()[lt]))
        chk = max(chk, *(abs(got[c] - s[c]) for c in got))
        tc = te[te.condition == "clean"]
        cal = CF.Calib(va, te, Dv, Dt, CF.enrollment(tc))
        base = dict(dataset=ds, unit=u, fold=fold, system=SYS)
        Dc = Dt[(te.condition == "clean").to_numpy()]
        CF.score_rows(tc, Dc, cal, None, dict(base, bench="lies", group="clean"), recs)
        k = te.condition.str.startswith("s_swap:").to_numpy()
        CF.score_rows(te[k], Dt[k], cal, CF.changed_vs_clean(te[k], tc), dict(base, bench="lies", group="s_swap"), recs)
        rows = a[(a.fold == fold) & (a.condition != "clean")]
        rows = rows.assign(cand=rows.condition.str.split(":c").str[-1].astype(int))
        D = fz.apply(rows)[0]
        cp = tc[["fold", "seed", "clip", "pred"]].rename(columns={"pred": "pred_clean"})
        picked, rand = IA.attack(rows, D, cp)
        for grp, r in (("adapt_random", rand), ("adapt_best", picked)):
            CF.score_rows(r, r.D.to_numpy(), cal, r.changed.to_numpy(), dict(base, bench="adapt", group=grp), recs)
            fin = fz.apply(r)[2]
            acc.append(dict(base, group=grp, acc_tmc=float(np.mean(r.pred.to_numpy() == r.y.to_numpy())),
                            acc_policy=float(np.mean(fin == r.y.to_numpy()))))
    if chk > 1e-9:
        raise SystemExit(f"{ds}: REV3-on-TMC differs from the stored on-TMC numbers by {chk:.2e}: stop and paste this")
    print(f"check 1 ({DATASETS[ds]}): stored REV3-on-{mn.upper()} lie AUROC, naming and lie accuracy reproduced "
          f"(largest difference {chk:.1e})")
    return pd.DataFrame(recs), pd.DataFrame(acc)


def report(R, A, ref):
    print("\n=== REV3 on TMC vs REV3 (own fused model) vs TMC alone; mean over units")
    print("    columns: clean false alarms (enroll, a=0.05) | lies caught (enroll a=0.05; matched 5%) | "
          "adaptive: alarms on attacker's picks (matched) | attack success (matched)")
    out = {}
    for ds in R.dataset.unique():
        print(f"\n{DATASETS[ds]}")
        mn = TMC[ds].upper()
        both = pd.concat([R[R.dataset == ds], ref[(ref.dataset == ds) & ref.system.isin(["REV3", mn])]])
        for sname in (SYS, "REV3", mn):
            q = both[both.system == sname]
            f = lambda grp, cal, col="alarm": q[(q.group == grp) & (q.calib == cal) & (q.alpha == 0.05)][col].mean()
            v = dict(fa=f("clean", "enroll"), lie_e=f("s_swap", "enroll"), lie_m=f("s_swap", "matched"),
                     ab_m=f("adapt_best", "matched"), succ=f("adapt_best", "matched", "success"),
                     succ_e=f("adapt_best", "enroll", "success"))
            out[(ds, sname)] = v
            print(f"  {sname:14s} FA {100 * v['fa']:4.1f}% | lies {100 * v['lie_e']:4.1f}% ; {100 * v['lie_m']:4.1f}% | "
                  f"alarms on picks {100 * v['ab_m']:4.1f}% | success {100 * v['succ']:4.1f}% (enroll {100 * v['succ_e']:4.1f}%)")
        a = A[A.dataset == ds]
        for grp in ("adapt_random", "adapt_best"):
            x = a[a.group == grp]
            print(f"  REV3 on TMC, {grp:12s}: TMC alone {100 * x.acc_tmc.mean():.1f}% -> after use / drop "
                  f"{100 * x.acc_policy.mean():.1f}%")
    print("\n=== Predictions (amendment 2)")
    ds_ = list(R.dataset.unique())
    n1 = all(out[(d, SYS)]["succ"] < out[(d, TMC[d].upper())]["succ"] for d in ds_)
    n2 = all(out[(d, SYS)]["lie_e"] > out[(d, TMC[d].upper())]["lie_e"] for d in ds_)
    n3 = sum(out[(d, SYS)]["succ"] < out[(d, "REV3")]["succ"] for d in ds_) >= 2
    print("  N1 success vs REV3-on-TMC < vs TMC alone, every dataset: " + "; ".join(
        f"{DATASETS[d]} {100 * out[(d, SYS)]['succ']:.1f} vs {100 * out[(d, TMC[d].upper())]['succ']:.1f}" for d in ds_)
          + f"  -> {'HELD' if n1 else 'FAILED'}")
    print("  N2 lies caught (enroll) REV3-on-TMC > TMC alone, every dataset: " + "; ".join(
        f"{DATASETS[d]} {100 * out[(d, SYS)]['lie_e']:.1f} vs {100 * out[(d, TMC[d].upper())]['lie_e']:.1f}" for d in ds_)
          + f"  -> {'HELD' if n2 else 'FAILED'}")
    print("  N3 success vs REV3-on-TMC < vs REV3, >= 2 datasets: " + "; ".join(
        f"{DATASETS[d]} {100 * out[(d, SYS)]['succ']:.1f} vs {100 * out[(d, 'REV3')]['succ']:.1f}" for d in ds_)
          + f"  -> {'HELD' if n3 else 'FAILED'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=FULL, help="adapt file tag (f0_s0 = smoke run, code check only)")
    tag = ap.parse_args().tag
    pd.set_option("display.width", 220)
    parts = [score(ds, tag) for ds in DATASETS]
    R = pd.concat([p for p, _ in parts], ignore_index=True)
    A = pd.concat([q for _, q in parts], ignore_index=True)
    ref = pd.read_csv(RES / "iotj_conformal_rates.csv")
    if tag != FULL:
        print(f"\nSMOKE RUN ({tag}): a code check only; REV3 / TMC rows below are the full B.1 run, so not comparable")
    report(R, A, ref)
    suf = "" if tag == FULL else f"_{tag}"
    R.to_csv(RES / f"iotj_on_tmc_rates{suf}.csv", index=False)
    A.to_csv(RES / f"iotj_on_tmc_acc{suf}.csv", index=False)
    print(f"\nsaved: results/certificate/iotj_on_tmc_rates{suf}.csv, iotj_on_tmc_acc{suf}.csv")


if __name__ == "__main__":
    main()
