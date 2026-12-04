"""IoTJ amendment 10 (docs/plan_iotj_amend10_2026-12-04.md): REV3 judging QMF's and PDF's answers ("REV3 on QMF",
"REV3 on PDF"), scored exactly as REV3 on TMC (journal on-TMC table and amendment 2).

  REV3 on QMF   REV3's four signals with QMF as the judged model (witnesses judge QMF's answers; MI reused), fitted on
                each fold's validation person (lie bench), applied to its test person; naming as REV3; drop = QMF's
                own fusion without the named sensor (drop_pred columns of the amendment-9 dynfusion files);
                use / drop / abstain revisions 1 and 2 (cert_evidential_score.per_subject)
  attacker      per clip and sensor, the candidate with the lowest REV3-on-QMF score among those that change QMF's
                answer, else the lowest score (iotj_adapt_score.attack)
  alarm         the three calibrations of B.1 (iotj_conformal.Calib: val, enroll, matched), alpha 0.05

CHECKS FIRST (stop on failure):
  1. The same code path, run on the stored on-TMC files, reproduces the stored REV3-on-TMC lie AUROC, naming and
     lie-clip accuracy (revision 1, mi_<ds>_on_<tmc>_per_subject.csv) to 1e-9.
  2. The experts files' main answers equal the dynfusion files' QMF / PDF answers on >= 99.9% of rows.
  3. The adaptive bench's clean rows equal the lie bench's clean test rows; every candidate-0 row equals the s_swap row.
Compared with stored files only (never recomputed): QMF / PDF alone (iotj_dynfusion_*), REV3 on B4 and TMC alone
(mi_<ds>_per_subject.csv, iotj_conformal_rates.csv), REV3 on TMC (mi_<ds>_on_<tmc>_per_subject.csv,
iotj_on_tmc_rates.csv). "QMF alone" = the amendment-9 row: QMF's own score, naming and drop (revision 1); its plain
answers without any drop (main_lie) are printed too. Cost per clip from stored timings. Grades O1-O6 (QMF).
Writes results/certificate/iotj_on_dynfusion_per_unit.csv, iotj_on_dynfusion_rates.csv, iotj_on_dynfusion_acc.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cert_policy as CP
import cert_mi_score as MS
import iotj_adapt_score as IA
import iotj_conformal as CF
from cert_evidential_score import per_subject, is_lie, ev_drop, ci, RES, EVFILE
from cert_fault_score import Frozen, check_clean, FULL
from cert_score import auroc, unit

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
DYN = {"d1v2": ("qmf", "pdf"), "d2v": ("qmf_s3", "pdf_s3"), "d3": ("qmf_w", "pdf_w")}
TMC = {"d1v2": "tmc", "d2v": "tmc_s3", "d3": "tmc_w"}
REV3_SIG, REV3_RULES = MS.SYSTEMS[MS.MAIN]
FEATS = MS.signals(REV3_SIG)
KEYS = MS.KEYS


def fam(m):
    return m.split("_")[0].upper()


def on(m):
    return f"REV3 on {fam(m)}"


def str_index(df):
    df = df.copy()
    df.index = df.index.astype(str)
    return df


def with_drop(ex, src, mn, label):
    """Attach the judged model's drop answers; its own answer must equal the experts file's main answer (check 2)."""
    s = src[src.method == mn]
    drops = [c for c in s.columns if c.startswith("drop_pred_")]
    m = ex.merge(s[KEYS + ["pred"] + drops].rename(columns={"pred": "pred_src"}), on=KEYS, how="inner",
                 validate="one_to_one")
    agree = (m.pred == m.pred_src).mean()
    if len(m) != len(ex) or agree < 0.999:
        raise SystemExit(f"{label}: experts and model rows do not match ({len(m)}/{len(ex)}, answers agree "
                         f"{agree:.4f}): stop and paste this")
    print(f"check 2 ({label}): {len(m)} rows, main answers equal the model's own on {100 * agree:.2f}%")
    return m


def load_lie(ds, mn, src):
    ex = pd.read_parquet(RES / f"experts_{ds}_{FULL}_main-{mn}.parquet")
    ex = with_drop(ex.assign(pred=ex.pred_fused), src, mn, f"{ds} lie on {mn}")
    return MS.add_mi(ex, ds)


def load_adapt(ds, mn, src):
    a = pd.read_parquet(RES / f"experts_{ds}_{FULL}_main-{mn}_adapt.parquet")
    mi = pd.read_parquet(RES / f"mi_{ds}_own_{FULL}_adapt.parquet")
    cols = [c for c in mi.columns if c.startswith(("pmi_", "mi_", "s4"))]
    a = a.assign(pred=a.pred_fused).merge(mi[KEYS + cols], on=KEYS, how="inner", validate="one_to_one")
    return with_drop(a, src, mn, f"{ds} adapt on {mn}")


# ---------------------------------------------------------------- check 1: the code path reproduces REV3 on TMC
def check_on_tmc(ds):
    mn = TMC[ds]
    lie = load_lie(ds, mn, pd.read_parquet(RES / f"{EVFILE[ds]}.parquet"))
    p = str_index(per_subject(lie, ds, FEATS, REV3_RULES, ev_drop, 1))
    s = pd.read_csv(RES / f"mi_{ds}_on_{mn}_per_subject.csv")
    s = str_index(s[(s.system == MS.MAIN) & (s.revision == 1)].set_index("subject")).loc[p.index]
    worst = max(float(np.nanmax(np.abs(p[c].to_numpy(float) - s[c].to_numpy(float))))
                for c in ("lie_auroc", "naming", "acc_policy_lie"))
    if worst > 1e-9:
        raise SystemExit(f"{ds}: REV3 on {mn} recomputed differs from the stored file by {worst:.2e}: stop and paste this")
    print(f"check 1 ({DATASETS[ds]}): the scoring path reproduces the stored REV3-on-{mn.upper()} numbers "
          f"(largest difference {worst:.1e}, {len(p)} units)")


# ---------------------------------------------------------------- journal table (lie bench)
def journal(ds, lies):
    per = {}
    st = pd.read_csv(RES / f"mi_{ds}_per_subject.csv")
    ot = pd.read_csv(RES / f"mi_{ds}_on_{TMC[ds]}_per_subject.csv")
    dj = pd.read_csv(RES / "iotj_dynfusion_journal_per_unit.csv").query("table == 'journal'")
    for rev in (1, 2):
        for mn in DYN[ds]:
            per[(on(mn), rev)] = str_index(per_subject(lies[mn], ds, FEATS, REV3_RULES, ev_drop, rev))
            q = dj[(dj.dataset == ds) & (dj.version == mn) & (dj.revision == rev)].set_index("subject")
            per[(f"{fam(mn)} alone", rev)] = str_index(q)
        per[("REV3 on B4", rev)] = str_index(st[(st.system == MS.MAIN) & (st.revision == rev)].set_index("subject"))
        per[("REV3 on TMC", rev)] = str_index(ot[(ot.system == MS.MAIN) & (ot.revision == rev)].set_index("subject"))
    units = per[("REV3 on B4", 1)].index
    for k, p in per.items():
        if set(p.index) != set(units):
            raise SystemExit(f"{ds}: {k} has different units from REV3 on B4: stop and paste this")
        per[k] = p.loc[units]
    return per


def print_journal(ds, per):
    order = ["REV3 on B4", "REV3 on TMC", "QMF alone", "REV3 on QMF", "PDF alone", "REV3 on PDF"]
    for rev in (1, 2):
        print(f"\n{DATASETS[ds]}: lie bench, revision {rev}" + (" (post hoc, labelled)" if rev == 2 else ""))
        print(f"  {'system':12s} {'clean_acc%':>10s} {'lie_AUROC':>9s} {'naming%':>8s} {'main_lie%':>9s} "
              f"{'policy_lie%':>11s} {'normal%':>8s} {'ans80%':>7s}")
        for s in order:
            q = per[(s, rev)]
            print(f"  {s:12s} {100 * q.acc_main_normal.mean():10.1f} {q.lie_auroc.mean():9.3f} {100 * q.naming.mean():8.1f} "
                  f"{100 * q.acc_main_lie.mean():9.1f} {100 * q.acc_policy_lie.mean():11.1f} "
                  f"{100 * q.acc_policy_normal.mean():8.1f} {100 * q.all_cov80_cert_policy.mean():7.1f}")
        for f in ("QMF", "PDF"):
            o = per[(f"REV3 on {f}", rev)]
            for ref in (f"{f} alone", "REV3 on B4"):
                q = per[(ref, rev)]
                print(f"  REV3 on {f} minus {ref}: lie {ci(o.lie_auroc - q.lie_auroc, 1, 3)} | naming "
                      f"{ci(o.naming - q.naming, 100)} | policy_lie {ci(o.acc_policy_lie - q.acc_policy_lie, 100)} | "
                      f"normal {ci(o.acc_policy_normal - q.acc_policy_normal, 100)} | ans80 "
                      f"{ci(o.all_cov80_cert_policy - q.all_cov80_cert_policy, 100)}")


# ---------------------------------------------------------------- adaptive attacker (as amendment 2)
def adaptive(ds, mn, lie, a):
    lie, a = lie[lie.available], a[a.available]
    fc = ["pred", "msp", "exp_js", "s4"] + [f"exp_support_{m}" for m in CP.EXP[ds]]
    check_clean(lie[lie.part == "test"], a[a.part == "test"], fc, f"{ds} adapt on {mn}")              # check 3
    c0 = a[a.condition.str.endswith(":c0")]
    sw = lie[(lie.part == "test") & lie.condition.str.startswith("s_swap:")]
    m = c0.merge(sw, on=["fold", "seed", "clip", "attacked"], suffixes=("_a", "_l"), how="left", validate="one_to_one")
    if m[[f"{c}_l" for c in fc]].isna().any().any():
        raise SystemExit(f"{ds}: candidate-0 rows missing from the on-{mn} lie bench: stop and paste this")
    w = max(float(np.max(np.abs(m[f"{c}_a"].to_numpy(float) - m[f"{c}_l"].to_numpy(float)))) for c in fc)
    if w > 1e-9:
        raise SystemExit(f"{ds}: candidate 0 differs from the s_swap rows (on {mn}) by {w:.2e}: stop and paste this")
    print(f"check 3 ({DATASETS[ds]}, on {mn}): {len(c0)} candidate-0 rows equal the s_swap rows (largest diff {w:.1e})")
    recs, acc = [], []
    for fold in sorted(a.fold.unique()):
        g = lie[lie.fold == fold]
        va, te = g[g.part == "val"], g[g.part == "test"]
        fz = Frozen(va, ds, FEATS, REV3_RULES, ev_drop, 1)
        Dv, Dt = fz.apply(va)[0], fz.apply(te)[0]
        u = str(unit(te))
        tc = te[te.condition == "clean"]
        cal = CF.Calib(va, te, Dv, Dt, CF.enrollment(tc))
        base = dict(dataset=ds, unit=u, fold=fold, system=on(mn))
        CF.score_rows(tc, Dt[(te.condition == "clean").to_numpy()], cal, None, dict(base, bench="lies", group="clean"), recs)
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
            acc.append(dict(base, group=grp, acc_alone=float(np.mean(r.pred.to_numpy() == r.y.to_numpy())),
                            acc_policy=float(np.mean(fin == r.y.to_numpy()))))
    return pd.DataFrame(recs), pd.DataFrame(acc)


def rate(R, ds, system, grp, calib, col="alarm"):
    q = R[(R.dataset == ds) & (R.system == system) & (R.group == grp) & (R.calib == calib) & (R.alpha == 0.05)]
    return q[col].mean()


def print_adaptive(ds, R, A):
    print(f"\n{DATASETS[ds]}: clean false alarms (enroll) | lies caught (enroll ; matched 5%) | adaptive: alarms on "
          "the attacker's picks (matched) | attack success (matched; enroll)")
    for s in ("REV3 on QMF", "QMF", "REV3 on PDF", "PDF", "REV3", "REV3 on TMC", "TMC"):
        if not (R[(R.dataset == ds) & (R.system == s)]).size:
            continue
        print(f"  {s:12s} FA {100 * rate(R, ds, s, 'clean', 'enroll'):4.1f}% | lies {100 * rate(R, ds, s, 's_swap', 'enroll'):4.1f}% ; "
              f"{100 * rate(R, ds, s, 's_swap', 'matched'):4.1f}% | alarms on picks {100 * rate(R, ds, s, 'adapt_best', 'matched'):4.1f}% | "
              f"success {100 * rate(R, ds, s, 'adapt_best', 'matched', 'success'):4.1f}% "
              f"(enroll {100 * rate(R, ds, s, 'adapt_best', 'enroll', 'success'):4.1f}%)")
    a = A[A.dataset == ds]
    for s in a.system.unique():
        for grp in ("adapt_random", "adapt_best"):
            x = a[(a.system == s) & (a.group == grp)]
            print(f"  {s}, {grp:12s}: {s.split()[-1]} alone {100 * x.acc_alone.mean():.1f}% -> after use / drop "
                  f"{100 * x.acc_policy.mean():.1f}%")


def cost():
    c = pd.read_csv(RES / "iotj_cost.csv"); c["threads"] = c.threads.astype(str)
    d = pd.read_csv(RES / "iotj_cost_dynfusion.csv"); d["threads"] = d.threads.astype(str)
    print("\n=== Cost per clip, one thread (stored timings): judged model + the certificate's additions")
    for ds in DATASETS:
        g = lambda f, comp: float(f[(f.dataset == ds) & (f.component == comp) & (f.threads == "1")].median_ms.iloc[0])
        add = g(c, "TOTAL certificate additions")
        print(f"  {DATASETS[ds]:12s} REV3 on B4 {g(c, 'TOTAL REV3 certificate'):.2f} ms | REV3 on TMC "
              f"{g(c, 'tmc') + add:.2f} | REV3 on QMF {g(d, 'qmf') + add:.2f} | REV3 on PDF {g(d, 'pdf') + add:.2f} | "
              f"QMF alone {g(d, 'qmf'):.2f}")


def predictions(J, R):
    print("\n=== Predictions (amendment 10; QMF; verdict on the mean over units)")
    res = {k: (True, []) for k in ("O1", "O2", "O3", "O4", "O5", "O6")}

    def put(k, ok, text):
        res[k] = (res[k][0] and ok, res[k][1] + [text])
    wins5 = 0
    for ds in DATASETS:
        o, q, b = J[ds][("REV3 on QMF", 1)], J[ds][("QMF alone", 1)], J[ds][("REV3 on B4", 1)]
        n = DATASETS[ds]
        put("O1", o.lie_auroc.mean() > q.lie_auroc.mean(), f"{n} {o.lie_auroc.mean():.3f} vs {q.lie_auroc.mean():.3f}")
        put("O2", o.naming.mean() > q.naming.mean(), f"{n} {100 * o.naming.mean():.1f} vs {100 * q.naming.mean():.1f}")
        put("O3", o.acc_policy_lie.mean() > q.acc_policy_lie.mean(),
            f"{n} {100 * o.acc_policy_lie.mean():.1f} vs {100 * q.acc_policy_lie.mean():.1f}")
        put("O4", o.acc_policy_normal.mean() > b.acc_policy_normal.mean(),
            f"{n} {100 * o.acc_policy_normal.mean():.1f} vs {100 * b.acc_policy_normal.mean():.1f}")
        s_on, s_b4, s_q = (rate(R, ds, s, "adapt_best", "matched", "success") for s in ("REV3 on QMF", "REV3", "QMF"))
        wins5 += s_on < s_b4
        res["O5"] = (True, res["O5"][1] + [f"{n} {100 * s_on:.1f} vs {100 * s_b4:.1f}"])
        put("O6", s_on < s_q, f"{n} {100 * s_on:.1f} vs {100 * s_q:.1f}")
    res["O5"] = (wins5 >= 2, res["O5"][1])
    text = {"O1": "lie AUROC, REV3 on QMF > QMF alone, every dataset",
            "O2": "naming %, REV3 on QMF > QMF alone, every dataset",
            "O3": "lie-clip accuracy after use / drop %, REV3 on QMF > QMF alone, every dataset",
            "O4": "clean-clip accuracy after use / drop %, REV3 on QMF > REV3 on B4, every dataset",
            "O5": "adaptive success (matched) %, REV3 on QMF < REV3 on B4, >= 2 datasets",
            "O6": "adaptive success (matched) %, REV3 on QMF < QMF alone, every dataset"}
    for k, (ok, lines) in res.items():
        print(f"  {k} {text[k]}: " + "; ".join(lines) + f"  -> {'HELD' if ok else 'FAILED'}")


def main():
    pd.set_option("display.width", 220)
    J, Rs, As, jrows = {}, [], [], []
    for ds in DATASETS:
        print(f"\n######## {DATASETS[ds]}")
        MS.journal_files(ds)
        check_on_tmc(ds)
        dyn_lie = pd.read_parquet(RES / f"dynfusion_{ds}_{FULL}.parquet")
        dyn_ad = pd.read_parquet(RES / f"dynfusion_{ds}_{FULL}_adapt.parquet")
        lies = {mn: load_lie(ds, mn, dyn_lie) for mn in DYN[ds]}
        J[ds] = journal(ds, lies)
        for (s, rev), p in J[ds].items():
            if s.startswith("REV3 on") and s.split()[-1] in ("QMF", "PDF"):
                jrows.append(p.rename_axis("subject").reset_index().assign(dataset=ds, system=s, revision=rev))
        print_journal(ds, J[ds])
        for mn in DYN[ds]:
            r, a = adaptive(ds, mn, lies[mn], load_adapt(ds, mn, dyn_ad))
            Rs.append(r); As.append(a)
    R, A = pd.concat(Rs, ignore_index=True), pd.concat(As, ignore_index=True)
    ref = pd.concat([pd.read_csv(RES / "iotj_conformal_rates.csv"), pd.read_csv(RES / "iotj_dynfusion_conformal_rates.csv"),
                     pd.read_csv(RES / "iotj_on_tmc_rates.csv")], ignore_index=True)
    ref["system"] = ref.system.map(lambda s: s if s.startswith("REV3") or s == "confidence" else fam(s))
    allR = pd.concat([R, ref], ignore_index=True)
    for ds in DATASETS:
        print_adaptive(ds, allR, A)
    cost()
    predictions(J, allR)
    pd.concat(jrows, ignore_index=True).to_csv(RES / "iotj_on_dynfusion_per_unit.csv", index=False)
    R.to_csv(RES / "iotj_on_dynfusion_rates.csv", index=False)
    A.to_csv(RES / "iotj_on_dynfusion_acc.csv", index=False)
    print("\nsaved: results/certificate/iotj_on_dynfusion_per_unit.csv, iotj_on_dynfusion_rates.csv, iotj_on_dynfusion_acc.csv")


if __name__ == "__main__":
    main()
