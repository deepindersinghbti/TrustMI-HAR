"""IoTJ amendment 9, scoring step 2 (docs/plan_iotj_amend9_2026-12-03.md, sections 2, 6, 7): QMF and PDF scored by
exactly the same rules as TMC and ECML, next to REV3, TMC and ECML on every bench.

No model is run. Reads results/certificate/dynfusion_<ds>_all_s0-1-2[_paper][_<bench>].parquet (cert_dynfusion.py)
and the stored per-unit files of the earlier scorers for REV3 / TMC / ECML (never recomputed or changed here):
mi_<ds>_per_subject.csv, iotj_replay_per_unit.csv, iotj_xswap_per_unit.csv, iotj_adapt_per_unit.csv,
iotj_conformal_rates.csv.

Rules (as TMC / ECML in cert_evidential_score.per_subject, fitted on each fold's validation person, applied to its
test person, all seeds; units = test person, WearGait-PD: fold):
  LIE     combined score 1 - msp, conflict, weight spread; positives s_swap, negatives clean / c_swap_same / h_all
  NAMING  best of three rules on validation: lowest weight / lowest own confidence / least supports the answer
  POLICY  use / drop / abstain revisions 1 and 2; drop = the method's own fusion without the named sensor
  BENCHES the frozen revision-1 score on same-activity replay, cross-person swaps (paired, iotj_xswap_score),
          the adaptive attacker against its OWN score (iotj_adapt_score.attack), and the conformal alarm on
          every bench (iotj_conformal: validation-calibrated alpha 0.05, and matched 5% false alarms)
VERSION CHOICE (fixed in the plan before any result): on UTD-MHAD, per method, our protocol or the papers' settings
(_p), whichever has the higher mean validation lie AUROC. If a _p version wins, the plan requires training it on
MMAct and WearGait-PD first: the script says so and stops.

CHECKS FIRST (stop on failure):
  1. TMC lie AUROC, naming and lie-clip accuracy, recomputed here from the stored evidential file with the same
     functions, equal the stored mi_<ds>_per_subject.csv (1e-9): the pipeline is the paper's.
  2. Every bench's clean rows equal the lie bench's clean test rows (QMF and PDF: pred, msp, conflict, spread).
  3. Adaptive bench: every candidate-0 row equals the stored s_swap row of the same clip and sensor.
Predictions (plan section 7) graded at the end. Writes results/certificate/iotj_dynfusion_journal_per_unit.csv,
iotj_dynfusion_benches_per_unit.csv, iotj_dynfusion_conformal_rates.csv.
"""
import sys, gc
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cert_policy as CP
import cert_mi_score as MS
import iotj_xswap_score as XS
import iotj_adapt_score as IA
import iotj_conformal as CF
from cert_evidential_score import per_subject, ev_drop, ev_feats, EV_RULES, ci, is_lie, RES
from cert_fault_score import Frozen, check_clean, FULL
from cert_score import auroc, fmt, unit

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
DYN = {"d1v2": ("qmf", "pdf"), "d2v": ("qmf_s3", "pdf_s3"), "d3": ("qmf_w", "pdf_w")}
PAPER = {"qmf": "qmf_p", "pdf": "pdf_p"}
DYN_RULES = {"lowest weight": ("dw_w", "min"), "lowest own confidence": ("dw_conf", "min"),
             "least supports the answer": ("dw_supp", "min")}
BENCHES = ("xswap", "adapt", "faults", "faults2")
SUMMARY = ["lie_auroc", "error_auroc", "naming", "acc_main_normal", "acc_main_lie", "acc_policy_lie",
           "acc_policy_normal", "all_cov80_cert_policy"]


def dyn_feats(d, ds):
    return np.column_stack([1 - d.msp.to_numpy(), d.conflict.to_numpy(), d.spread.to_numpy()])


def fam(m):
    return m.split("_")[0].upper()            # qmf_s3 -> QMF, tmc_w -> TMC


def load(ds, bench="lies", paper=False):
    sfx = ("_paper" if paper else "") + ("" if bench == "lies" else f"_{bench}")
    return pd.read_parquet(RES / f"dynfusion_{ds}_{FULL}{sfx}.parquet")


def as_str_index(df):
    df = df.copy()
    df.index = df.index.astype(str)
    return df


# ---------------------------------------------------------------- version choice (UTD-MHAD)
def version_choice():
    lie = pd.concat([load("d1v2"), load("d1v2", paper=True)], ignore_index=True)
    print("VERSION CHOICE (UTD-MHAD; mean validation lie AUROC; rule fixed in the plan before any result):")
    out, per = {}, {}
    for f in ("qmf", "pdf"):
        v = {}
        for m in (f, PAPER[f]):
            per[m] = per_subject(lie[lie.method == m], "d1v2", dyn_feats, DYN_RULES, ev_drop, 1)
            v[m] = per[m].val_lie_auroc.mean()
        out[f] = max(v, key=v.get)
        print(f"  {f.upper()}: " + ", ".join(f"{m} {x:.3f}" for m, x in v.items()) + f"  -> {out[f]}")
    won = [m for m in out.values() if m.endswith("_p")]
    if won:
        print(f"\nSTOPPED (plan section 2): the papers' settings won for {', '.join(won)}. Train them on MMAct and "
              "WearGait-PD first (queue with --lr / --wd as for _p), then score all three datasets.")
        raise SystemExit(0)
    rows = [p.reset_index().assign(table="version_choice", dataset="d1v2", system=fam(m), version=m, revision=1)
            for m, p in per.items()]
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- checks
def check_tmc(ds, ev_lie, stored):
    """Check 1: the scoring pipeline reproduces the stored TMC numbers."""
    m = MS.MAIN_EV[ds][0]
    p = as_str_index(per_subject(ev_lie[ev_lie.method == m], ds, ev_feats, EV_RULES, ev_drop, 1))
    s = stored[(stored.system == f"{m.upper()} alone") & (stored.revision == 1)].set_index("subject")
    s = as_str_index(s).loc[p.index]
    worst = max(float(np.nanmax(np.abs(p[c].to_numpy(float) - s[c].to_numpy(float))))
                for c in ("lie_auroc", "naming", "acc_policy_lie"))
    if worst > 1e-9:
        raise SystemExit(f"{ds}: recomputed {m} differs from the stored file by {worst:.2e}: stop and paste this")
    print(f"check 1 ({DATASETS[ds]}): {m.upper()} recomputed with the same functions equals the stored numbers "
          f"(largest difference {worst:.1e}, {len(p)} units)")


def check_c0(lie, ad, ds):
    """Check 3: candidate 0 of the adaptive bench is the stored s_swap, row for row (both methods)."""
    k = ["method", "fold", "seed", "clip", "attacked"]
    c0 = ad[ad.condition.str.endswith(":c0") & ad.available]
    sw = lie[(lie.part == "test") & lie.condition.str.startswith("s_swap:")]
    m = c0.merge(sw, on=k, suffixes=("_a", "_l"), how="left", validate="one_to_one")
    cols = ["pred", "msp", "conflict", "spread"]
    if m[[f"{c}_l" for c in cols]].isna().any().any():
        raise SystemExit(f"{ds}: candidate-0 rows missing from the lie bench: stop and paste this")
    worst = max(float(np.max(np.abs(m[f"{c}_a"].to_numpy(float) - m[f"{c}_l"].to_numpy(float)))) for c in cols)
    if worst > 1e-9:
        raise SystemExit(f"{ds}: candidate 0 differs from the stored s_swap by {worst:.2e}: stop and paste this")
    print(f"check 3 ({DATASETS[ds]}): {len(c0)} candidate-0 rows equal the s_swap rows (largest difference {worst:.1e})")


# ---------------------------------------------------------------- journal table (lie bench)
def journal(ds, lie, stored):
    per = {}
    for rev in (1, 2):
        for m in DYN[ds]:
            per[(fam(m), rev)] = as_str_index(per_subject(lie[lie.method == m], ds, dyn_feats, DYN_RULES, ev_drop, rev))
        for sysname, lab in [(MS.MAIN, "REV3")] + [(f"{e.upper()} alone", fam(e)) for e in MS.MAIN_EV[ds]]:
            s = stored[(stored.system == sysname) & (stored.revision == rev)].set_index("subject")
            per[(lab, rev)] = as_str_index(s)
    units = per[("REV3", 1)].index
    for k, p in per.items():
        if set(p.index) != set(units):
            raise SystemExit(f"{ds}: {k} has different units from REV3: stop and paste this")
        per[k] = p.loc[units]
    return per


def print_journal(ds, per):
    labs = ["REV3", "TMC", "ECML", "QMF", "PDF"]
    for rev in (1, 2):
        print(f"\n{DATASETS[ds]}: lie bench, revision {rev}" + (" (post hoc, labelled)" if rev == 2 else "")
              + "   [REV3 row: certificate on B4; its main-model columns are B4's]")
        print(f"  {'system':6s} {'clean_acc%':>10s} {'lie_AUROC':>9s} {'error_AUROC':>11s} {'naming%':>8s} "
              f"{'main_lie%':>9s} {'policy_lie%':>11s} {'normal%':>8s} {'ans80%':>7s}  naming rules chosen")
        for lab in labs:
            q = per[(lab, rev)]
            rules = q.rule.value_counts().to_dict() if lab in ("QMF", "PDF") else ""
            print(f"  {lab:6s} {100 * q.acc_main_normal.mean():10.1f} {q.lie_auroc.mean():9.3f} {q.error_auroc.mean():11.3f} "
                  f"{100 * q.naming.mean():8.1f} {100 * q.acc_main_lie.mean():9.1f} {100 * q.acc_policy_lie.mean():11.1f} "
                  f"{100 * q.acc_policy_normal.mean():8.1f} {100 * q.all_cov80_cert_policy.mean():7.1f}  {rules}")
        o = per[("REV3", rev)]
        for lab in ("QMF", "PDF"):
            q = per[(lab, rev)]
            print(f"  REV3 minus {lab}: lie {ci(o.lie_auroc - q.lie_auroc, 1, 3)} | naming {ci(o.naming - q.naming, 100)}"
                  f" | policy_lie {ci(o.acc_policy_lie - q.acc_policy_lie, 100)} | normal "
                  f"{ci(o.acc_policy_normal - q.acc_policy_normal, 100)} | ans80 "
                  f"{ci(o.all_cov80_cert_policy - q.all_cov80_cert_policy, 100)}")


# ---------------------------------------------------------------- replay, cross-person, adaptive
def frozen_pair(L, ds, feats):
    va, te = L[L.part == "val"], L[L.part == "test"]
    fz = Frozen(va, ds, feats, None, None, 1)
    return fz, va, te


def benches(ds, lie, ev_lie, xs, ad):
    rows = []
    systems = [(m, lie, dyn_feats) for m in DYN[ds]] + [(m, ev_lie, ev_feats) for m in MS.MAIN_EV[ds]]
    for fold in sorted(lie.fold.unique()):
        r = None
        for m, src, feats in systems:
            L = src[(src.method == m) & (src.fold == fold) & src.available]
            fz, va, te = frozen_pair(L, ds, feats)
            Dt = fz.apply(te)[0]
            if r is None:
                r = dict(dataset=ds, fold=fold, unit=str(unit(te)))
            lab = fam(m)
            clean = (te.condition == "clean").to_numpy()
            for kind, tag in (("s_swap", "diff"), ("c_swap_same", "same")):            # as iotj_replay_score
                k = te.condition.str.startswith(kind + ":").to_numpy()
                r[f"{lab}_replay_auroc_{tag}"] = auroc(Dt[clean | k], k[clean | k])
            if m not in DYN[ds]:
                continue                                                               # TMC / ECML: stored files
            X = xs[(xs.method == m) & (xs.fold == fold) & xs.available]               # cross-person (paired)
            if len(X):
                Dx = fz.apply(X)[0]
                nc = (X.condition != "clean").to_numpy()
                both = pd.concat([te.assign(D=Dt), X[nc].assign(D=Dx[nc])], ignore_index=True)
                for kname, pre in XS.KINDS.items():
                    r[f"{lab}_auroc_{kname}"] = XS.vs_clean(both, both.D, pre)
                _, ch, wr = XS.changed_wrong(both, "x_swap")
                r[f"{lab}_changed_xdiff"], r[f"{lab}_wrong_xdiff"] = ch.mean(), wr.mean()
            A = ad[(ad.method == m) & (ad.fold == fold) & ad.available & (ad.condition != "clean")]
            if len(A):                                                                 # own adaptive attacker
                A = A.assign(cand=A.condition.str.split(":c").str[-1].astype(int))
                Dv, Da = fz.apply(va)[0], fz.apply(A)[0]
                tc = te[clean]
                cp = tc[["fold", "seed", "clip", "pred"]].rename(columns={"pred": "pred_clean"})
                pk, rd = IA.attack(A, Da, cp)
                cv = (va.condition == "clean").to_numpy()
                IA.measures(f"{lab}_", tc, Dt[clean], pk, rd, Dv[cv], va.seed.to_numpy()[cv], r)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- conformal alarm on every bench
def conformal(ds, lie, bench_frames):
    recs = []
    for m in DYN[ds]:
        lab = fam(m)
        for fold in sorted(lie.fold.unique()):
            L = lie[(lie.method == m) & (lie.fold == fold) & lie.available]
            fz, va, te = frozen_pair(L, ds, dyn_feats)
            Dv, Dt = fz.apply(va)[0], fz.apply(te)[0]
            u = str(unit(te))
            tc = te[te.condition == "clean"]
            cal = CF.Calib(va, te, Dv, Dt, CF.enrollment(tc))
            base = dict(dataset=ds, unit=u, fold=fold, system=lab)
            CF.score_rows(tc, Dt[(te.condition == "clean").to_numpy()], cal, None, dict(base, bench="lies", group="clean"), recs)
            for grp in ("s_swap", "c_swap_same", "h_all"):
                k = te.condition.str.startswith(grp + ":").to_numpy()
                rows = te[k]
                CF.score_rows(rows, Dt[k], cal, CF.changed_vs_clean(rows, tc), dict(base, bench="lies", group=grp), recs)
            for bench, B in bench_frames.items():
                rows = B[(B.method == m) & (B.fold == fold) & (B.part != "val") & B.available & (B.condition != "clean")]
                if rows.empty:
                    continue
                D = fz.apply(rows)[0]
                b = dict(base, bench=bench)
                if bench == "adapt":
                    rows = rows.assign(cand=rows.condition.str.split(":c").str[-1].astype(int))
                    cp = tc[["fold", "seed", "clip", "pred"]].rename(columns={"pred": "pred_clean"})
                    picked, rand = IA.attack(rows, D, cp)
                    for grp, r in (("adapt_random", rand), ("adapt_best", picked)):
                        CF.score_rows(r, r.D.to_numpy(), cal, r.changed.to_numpy(), dict(b, group=grp), recs)
                    continue
                grp = rows.condition.str.split(":").str[0].to_numpy()
                ch = CF.changed_vs_clean(rows, tc)
                for g in np.unique(grp):
                    k = grp == g
                    CF.score_rows(rows[k], D[k], cal, None if ch is None else ch[k], dict(b, group=g), recs)
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- report and predictions
def print_benches(ds, B, stored):
    p = B[B.dataset == ds].set_index("unit")
    sx = stored["xswap"][stored["xswap"].dataset == ds].set_index("unit")
    sa = stored["adapt"][stored["adapt"].dataset == ds].set_index("unit")
    sr = stored["replay"][stored["replay"].dataset == ds].set_index("unit")
    evs = MS.MAIN_EV[ds]
    print(f"\n{DATASETS[ds]}: replay and cross-person (frozen revision-1 scores; AUROC vs clean; mean over units)")
    print(f"  {'':34s} {'REV3':>6s} " + " ".join(f"{fam(e):>6s}" for e in evs) + f" {'QMF':>6s} {'PDF':>6s}")
    print(f"  {'same person, other activity (lie)':34s} {sr.auroc_diff.mean():6.3f} "
          + " ".join(f"{p[f'{fam(e)}_replay_auroc_diff'].mean():6.3f}" for e in evs)
          + f" {p.QMF_replay_auroc_diff.mean():6.3f} {p.PDF_replay_auroc_diff.mean():6.3f}")
    print(f"  {'same person, same activity':34s} {sr.auroc_same.mean():6.3f} "
          + " ".join(f"{p[f'{fam(e)}_replay_auroc_same'].mean():6.3f}" for e in evs)
          + f" {p.QMF_replay_auroc_same.mean():6.3f} {p.PDF_replay_auroc_same.mean():6.3f}")
    for kname, lab in (("xdiff", "cross-person, other activity"), ("xsame", "cross-person, same activity")):
        print(f"  {lab:34s} {sx[f'auroc_{kname}'].mean():6.3f} "
              + " ".join(f"{sx[f'auroc_{kname}_{e}'].mean():6.3f}" for e in evs)
              + f" {p[f'QMF_auroc_{kname}'].mean():6.3f} {p[f'PDF_auroc_{kname}'].mean():6.3f}")
    print(f"{DATASETS[ds]}: adaptive attacker, each system against its own score (alarm alpha = {IA.ALPHA})")
    sysrows = [("REV3", sa, "")] + [(fam(e), sa, f"{e}_") for e in evs] + [(s, p, f"{s}_") for s in ("QMF", "PDF")]
    for lab, src, pre in sysrows:
        print(f"  {lab:5s} AUROC random {src[f'{pre}auroc_rand'].mean():.3f} -> adaptive {src[f'{pre}auroc_adapt'].mean():.3f}"
              f" | changed {100 * src[f'{pre}changed_rand'].mean():4.1f}% -> {100 * src[f'{pre}changed_adapt'].mean():4.1f}%"
              f" | attack success {100 * src[f'{pre}success_rand'].mean():4.1f}% -> {100 * src[f'{pre}success_adapt'].mean():4.1f}%"
              f" | clean false alarms {100 * src[f'{pre}fa_clean'].mean():.1f}%")


def print_conformal(ds, R):
    d = R[(R.dataset == ds) & (R.alpha == 0.05)]
    systems = [s for s in ("REV3", "TMC", "ECML", "QMF", "PDF") if s in set(d.system)]
    print(f"\n{DATASETS[ds]}: share of clips alarmed at alpha 0.05, validation-calibrated | matched 5% false alarms")
    print(f"  {'group':34s} " + "  ".join(f"{s:>11s}" for s in systems))
    groups = [g for g, _ in CF.FAMILY if g in set(d.group)] + sorted(set(d.group) - {g for g, _ in CF.FAMILY} - {"clean"})
    for g in ["clean"] + groups:
        cells = []
        for s in systems:
            x = d[(d.group == g) & (d.system == s)]
            cells.append(f"{100 * x[x.calib == 'val'].alarm.mean():4.0f} |{100 * x[x.calib == 'matched'].alarm.mean():4.0f}")
        print(f"  {dict(CF.FAMILY).get(g, g)[:34]:34s} " + "  ".join(f"{c:>11s}" for c in cells))


def predictions(J, B, R, stored_x):
    print("\n=== Predictions (plan amendment 9, section 7; verdict on the mean over units)")
    ok = {k: True for k in ("Q1", "Q2", "Q3", "Q4", "Q5")}
    lines = {k: [] for k in ok}
    for ds in DATASETS:
        per = J[ds]
        b4_clean, b4_lie = per[("REV3", 1)].acc_main_normal.mean(), per[("REV3", 1)].acc_main_lie.mean()
        sx = stored_x[stored_x.dataset == ds]
        bx = B[B.dataset == ds]
        Rm = R[(R.dataset == ds) & (R.calib == "matched") & (R.group == "s_swap")]
        rev_lie, rev_x = per[("REV3", 1)].lie_auroc.mean(), sx.auroc_xdiff.mean()
        rev_m, rev_n = Rm[Rm.system == "REV3"].alarm.mean(), per[("REV3", 1)].naming.mean()
        for lab in ("QMF", "PDF"):
            q = per[(lab, 1)]
            d1 = q.acc_main_normal.mean() - b4_clean
            ok["Q1"] &= abs(d1) <= 0.03
            lines["Q1"].append(f"{DATASETS[ds]} {lab} {100 * d1:+.1f}")
            ok["Q2"] &= rev_lie > q.lie_auroc.mean() and rev_x > bx[f"{lab}_auroc_xdiff"].mean()
            lines["Q2"].append(f"{DATASETS[ds]} {lab} lie {rev_lie:.3f} vs {q.lie_auroc.mean():.3f}, cross "
                               f"{rev_x:.3f} vs {bx[f'{lab}_auroc_xdiff'].mean():.3f}")
            qm = Rm[Rm.system == lab].alarm.mean()
            ok["Q3"] &= rev_m > qm
            lines["Q3"].append(f"{DATASETS[ds]} {lab} {100 * rev_m:.1f} vs {100 * qm:.1f}")
            ok["Q4"] &= rev_n > q.naming.mean()
            lines["Q4"].append(f"{DATASETS[ds]} {lab} {100 * rev_n:.1f} vs {100 * q.naming.mean():.1f}")
            ok["Q5"] &= q.acc_main_lie.mean() > b4_lie
            lines["Q5"].append(f"{DATASETS[ds]} {lab} {100 * q.acc_main_lie.mean():.1f} vs B4 {100 * b4_lie:.1f}")
    text = {"Q1": "clean accuracy of QMF and PDF within 3 points of B4 (difference, points)",
            "Q2": "REV3 lie AUROC above QMF and PDF, lie bench and cross-person",
            "Q3": "matched 5% false alarms, REV3 catches more s_swap lies (REV3 vs method, %)",
            "Q4": "REV3 names the tampered sensor more often (REV3 vs method, %)",
            "Q5": "QMF and PDF keep the right answer on lie clips more often than B4 (%)"}
    for k in ok:
        print(f"  {k} {text[k]}: " + "; ".join(lines[k]) + f"  -> {'HELD' if ok[k] else 'FAILED'}")
    print("  No direction was predicted for the adaptive attacker (reported above).")


def main():
    pd.set_option("display.width", 220)
    J, Bs, Rs, jrows = {}, [], [], [version_choice()]
    stored = {"xswap": pd.read_csv(RES / "iotj_xswap_per_unit.csv"), "adapt": pd.read_csv(RES / "iotj_adapt_per_unit.csv"),
              "replay": pd.read_csv(RES / "iotj_replay_per_unit.csv")}
    for k in stored:
        stored[k]["unit"] = stored[k]["unit"].astype(str)
    R_stored = pd.read_csv(RES / "iotj_conformal_rates.csv")
    R_stored["unit"] = R_stored["unit"].astype(str)
    R_stored["system"] = R_stored.system.map(lambda s: s if s in ("REV3", "confidence") else fam(s))
    for ds in DATASETS:
        print(f"\n######## {DATASETS[ds]}")
        MS.journal_files(ds)
        st = pd.read_csv(RES / f"mi_{ds}_per_subject.csv")
        st["subject"] = st.subject.astype(str)
        ev_lie = pd.read_parquet(RES / f"{MS.EVFILE[ds]}.parquet")
        check_tmc(ds, ev_lie, st)
        lie = load(ds)
        frames = {b: load(ds, b) for b in BENCHES}
        for m in DYN[ds]:
            ref = lie[(lie.method == m) & (lie.part == "test")]
            for b, F in frames.items():
                check_clean(ref, F[(F.method == m) & (F.part != "val")], ["pred", "msp", "conflict", "spread"],
                            f"{ds} {b} {m}")
        check_c0(lie, frames["adapt"], ds)
        J[ds] = journal(ds, lie, st)
        for (lab, rev), p in J[ds].items():
            if lab in ("QMF", "PDF"):
                version = dict(zip(("QMF", "PDF"), DYN[ds]))[lab]
                jrows.append(p.rename_axis("subject").reset_index().assign(table="journal", dataset=ds, system=lab,
                                                                         version=version, revision=rev))
        print_journal(ds, J[ds])
        Bs.append(benches(ds, lie, ev_lie[ev_lie.method.isin(MS.MAIN_EV[ds])], frames["xswap"], frames["adapt"]))
        print_benches(ds, Bs[-1], stored)
        Rs.append(conformal(ds, lie, frames))
        print_conformal(ds, pd.concat([R_stored[(R_stored.dataset == ds) & R_stored.system.isin(["REV3", "TMC", "ECML"])
                                                & R_stored.bench.isin(("lies",) + BENCHES)], Rs[-1]], ignore_index=True))
        del frames, ev_lie
        gc.collect()
    B, R = pd.concat(Bs, ignore_index=True), pd.concat(Rs, ignore_index=True)
    allR = pd.concat([R_stored[R_stored.system.isin(["REV3", "TMC", "ECML"])], R], ignore_index=True)
    predictions(J, B, allR, stored["xswap"])
    pd.concat(jrows, ignore_index=True).to_csv(RES / "iotj_dynfusion_journal_per_unit.csv", index=False)
    B.to_csv(RES / "iotj_dynfusion_benches_per_unit.csv", index=False)
    R.to_csv(RES / "iotj_dynfusion_conformal_rates.csv", index=False)
    print("\nsaved: results/certificate/iotj_dynfusion_journal_per_unit.csv, iotj_dynfusion_benches_per_unit.csv, "
          "iotj_dynfusion_conformal_rates.csv")


if __name__ == "__main__":
    main()
