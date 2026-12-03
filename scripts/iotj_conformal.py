"""IoTJ plan Part B.1 (docs/plan_iotj_2026-12-03.md) with amendment 1 (docs/plan_iotj_amend1_2026-12-03.md):
the conformal alarm on every bench, three ways of setting it.

  val       the plan's rule: p = (1 + #{validation clean clips, same seed, score >= s}) / (n + 1); alarm if p <= alpha
  enroll    amendment 1, analysis E: the same rule, calibrated on the SAME person's enrollment clips (n_E =
            min(50, half of that person's clean clips), drawn keyed on (300, person), same clips for every seed);
            evaluated only on that person's clips outside the enrollment set
  matched   amendment 1, analysis M (labelled comparison, not deployable): threshold = 95th percentile of the
            system's own scores on the test people's clean clips, per unit and seed

Systems (frozen exactly as in the paper: cert_fault_score.Frozen fitted on each fold's validation lie bench):
REV3 (main), confidence alone, TMC, ECML (dataset's main evidential variants). Benches: the lie bench (s_swap,
c_swap_same, h_all), xswap, adapt (random = c0; adaptive = each system's own pick, iotj_adapt_score.attack),
faults, faults2, MMAct nowatch / nowatch2, WearGait-PD realdrop / imuoff / imuoff2. Validation rows never scored.

CHECKS FIRST (stop on failure): (1) REV3 / TMC / ECML lie AUROC per unit equal the stored paper file (1e-9);
(2) every bench's clean rows equal the lie bench's clean rows, experts and evidential (cert_fault_score.check_clean); (3) enrollment and
evaluation clips of a person never overlap; every p-value lies in (0, 1].

Outputs (results/certificate/):
  iotj_conformal_rates[_<tag>].csv   dataset, unit, system, calib, bench, group, alpha, n, alarm, n_changed,
                                     caught_changed, success (changed and no alarm); group "clean" = false alarms
  iotj_conformal_fa_person[_<tag>].csv   clean false-alarm rate per PERSON (all datasets), system, calib, alpha
Predictions graded at the end (plan C1, C2; amendment E1, E2, M1, M2).

  python scripts/iotj_conformal.py                       full run, all datasets
  python scripts/iotj_conformal.py --folds 0 --tag f0    code check on fold 0 only (never the paper's numbers)
"""
import argparse, sys, zlib, gc
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cert_policy as CP
import cert_mi_score as MS
import iotj_adapt_score as IA
from cert_evidential_score import is_lie, ev_feats, RES, EVFILE
from cert_fault_score import Frozen, check_clean, FULL
from cert_score import auroc, unit

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
ALPHAS = (0.01, 0.02, 0.05, 0.10, 0.20)
N_ENROLL = 50
BENCHES = {"d1v2": ["xswap", "adapt", "faults", "faults2"],
           "d2v": ["xswap", "adapt", "faults", "faults2", "nowatch", "nowatch2"],
           "d3": ["xswap", "adapt", "faults", "faults2", "realdrop", "imuoff", "imuoff2"]}
KEYS = MS.KEYS
REV3_SIG = MS.SYSTEMS[MS.MAIN][0]


# ---------------------------------------------------------------- data (only the columns the scores need)
def _read(path, want):
    have = set(pq.read_schema(path).names)
    return pd.read_parquet(path, columns=[c for c in want if c in have])


def experts_cols(ds):
    return KEYS + ["subject", "y", "attacked", "available", "pred_fused", "msp", "exp_js"] + \
        [f"exp_support_{m}" for m in CP.EXP[ds]]


def load_bench(ds, bench):
    """(experts + s4 rows, evidential rows) of one bench; the lie bench is bench = 'lies'."""
    sfx = "" if bench == "lies" else f"_{bench}"
    ex = _read(RES / f"experts_{ds}_{FULL}{sfx}.parquet", experts_cols(ds))
    ex = ex.assign(pred=ex.pred_fused)
    mi = _read(RES / f"mi_{ds}_own_{FULL}{sfx}.parquet", KEYS + ["s4"])
    n = len(ex)
    ex = ex.merge(mi, on=KEYS, how="inner", validate="one_to_one")
    if len(ex) != n:
        raise SystemExit(f"{ds} {bench}: {n - len(ex)} rows have no MI row: stop and paste this")
    evf = RES / (f"{EVFILE[ds]}.parquet" if bench == "lies" else f"evidential_{ds}_{FULL}{sfx}.parquet")
    ev = _read(evf, KEYS + ["method", "subject", "y", "attacked", "available", "pred", "msp", "u", "conflict"])
    ev = ev[ev.method.isin(MS.MAIN_EV[ds])]
    return ex[ex.available], ev[ev.available]


def systems_for(ds):
    """name -> (which frame: 'ex' or the evidential method, features)."""
    out = {"REV3": ("ex", MS.signals(REV3_SIG)), "confidence": ("ex", MS.signals(["s1"]))}
    for m in MS.MAIN_EV[ds]:
        out[m.upper()] = (m, ev_feats)
    return out


def pick(frame, which):
    return frame if which == "ex" else frame[frame.method == which]


# ---------------------------------------------------------------- p-values
def pvals(cal_sorted, scores):
    """Conformal p-value of each score against one sorted calibration set."""
    ge = len(cal_sorted) - np.searchsorted(cal_sorted, scores, side="left")
    return (1 + ge) / (len(cal_sorted) + 1)


def person_key(s):
    return int(s) if str(s).isdigit() else zlib.crc32(str(s).encode())


def enrollment(te_clean):
    """{person: set of enrolled clip ids}: n_E = min(50, half) clean clips per person, keyed on (300, person)."""
    out = {}
    for p, g in te_clean.groupby("subject"):
        clips = np.sort(g["clip"].unique())
        n = min(N_ENROLL, len(clips) // 2)
        rng = np.random.default_rng([300, person_key(p)])
        out[p] = set(rng.choice(clips, n, replace=False).tolist())
    return out


class Calib:
    """The three calibrations of one system in one fold."""

    def __init__(self, va, te, D_va, D_te, enrolled):
        cv = (va.condition == "clean").to_numpy()
        self.val = {s: np.sort(D_va[cv & (va.seed.to_numpy() == s)]) for s in np.unique(va.seed)}
        tc = (te.condition == "clean").to_numpy()
        T = te[tc].assign(D=D_te[tc])
        self.enrolled = enrolled
        pairs = [(p, c) for p, cs in enrolled.items() for c in cs]
        self.enr_idx = pd.MultiIndex.from_tuples(pairs) if pairs else None
        ein = self.in_enroll(T)
        self.enr = {(s, p): np.sort(g.D.to_numpy()) for (s, p), g in T[ein].groupby(["seed", "subject"])}
        self.match = {s: np.quantile(g.D.to_numpy(), 0.95) for s, g in T.groupby("seed")}

    def in_enroll(self, rows):
        if self.enr_idx is None:
            return np.zeros(len(rows), bool)
        return pd.MultiIndex.from_arrays([rows.subject.to_numpy(), rows["clip"].to_numpy()]).isin(self.enr_idx)

    def p_val(self, rows, D):
        p = np.ones(len(rows))
        for s, cal in self.val.items():
            k = rows.seed.to_numpy() == s
            p[k] = pvals(cal, D[k])
        return p

    def p_enroll(self, rows, D):
        p = np.full(len(rows), np.nan)
        idx = pd.DataFrame({"seed": rows.seed.to_numpy(), "subject": rows.subject.to_numpy()}).groupby(
            ["seed", "subject"]).indices
        for key, k in idx.items():
            cal = self.enr.get(key)
            if cal is not None and len(cal):
                p[k] = pvals(cal, D[k])
        return p

    def matched(self, rows, D):
        t = np.array([self.match.get(s, np.inf) for s in rows.seed.to_numpy()])
        return D > t


# ---------------------------------------------------------------- aggregation
def rates(rows, alarm_by_alpha, changed, base):
    """One record per alpha (or one for 'matched'): alarm rate, harmful (changed) caught, success."""
    out = []
    for a, al in alarm_by_alpha.items():
        r = dict(base, alpha=a, n=int(len(al)), alarm=float(al.mean()) if len(al) else np.nan)
        if changed is not None:
            ch = changed
            r.update(n_changed=int(ch.sum()), caught_changed=float(al[ch].mean()) if ch.any() else np.nan,
                     success=float(np.mean(ch & ~al)) if len(al) else np.nan)
        out.append(r)
    return out


def score_rows(rows, D, cal, changed, base, recs, eval_mask=None):
    """Append val / enroll / matched records for these rows."""
    if len(rows) == 0:
        return
    pv = cal.p_val(rows, D)
    if not ((pv > 0) & (pv <= 1)).all():
        raise SystemExit("check 3: a p-value outside (0, 1]: stop and paste this")
    recs += rates(rows, {a: pv <= a for a in ALPHAS}, changed, dict(base, calib="val"))
    ok = ~cal.in_enroll(rows) if eval_mask is None else eval_mask
    pe = cal.p_enroll(rows, D)
    ok = ok & ~np.isnan(pe)
    if ok.any():
        recs += rates(rows[ok], {a: pe[ok] <= a for a in ALPHAS}, None if changed is None else changed[ok],
                      dict(base, calib="enroll"))
    recs += rates(rows, {0.05: cal.matched(rows, D)}, changed, dict(base, calib="matched"))


def changed_vs_clean(rows, te_clean):
    cp = te_clean[["seed", "clip", "pred"]].rename(columns={"pred": "pred_clean"})
    m = rows[["seed", "clip", "pred"]].merge(cp, on=["seed", "clip"], how="left", validate="many_to_one")
    if m.pred_clean.isna().all():
        return None                                            # no clean twin (other parts: nowatch, dropout)
    return (m.pred.to_numpy() != m.pred_clean.to_numpy()) & m.pred_clean.notna().to_numpy()


# ---------------------------------------------------------------- one dataset
def run_dataset(ds, folds):
    MS.journal_files(ds)
    lie_ex, lie_ev = load_bench(ds, "lies")
    if folds is not None:
        lie_ex, lie_ev = lie_ex[lie_ex.fold.isin(folds)], lie_ev[lie_ev.fold.isin(folds)]
    stored = pd.read_csv(RES / f"mi_{ds}_per_subject.csv").query("revision == 1")
    SYS = systems_for(ds)
    frozen, calibs, recs, fa_person, chk = {}, {}, [], [], 0.0
    for fold in sorted(lie_ex.fold.unique()):
        for sname, (which, feats) in SYS.items():
            L = pick(lie_ex if which == "ex" else lie_ev, which)
            L = L[L.fold == fold]
            va, te = L[L.part == "val"], L[L.part == "test"]
            fz = Frozen(va, ds, feats, None, None, 1)
            Dv, Dt = fz.apply(va)[0], fz.apply(te)[0]
            u = str(unit(te))
            sysname = MS.MAIN if sname == "REV3" else (f"{which.upper()} alone" if which != "ex" else None)
            if sysname is not None:                                                   # check 1
                s = stored[(stored.system == sysname) & (stored.subject.astype(str) == u)]
                if len(s):
                    chk = max(chk, abs(auroc(Dt, is_lie(te)) - s.lie_auroc.iloc[0]))
            tc = te[te.condition == "clean"]
            enrolled = enrollment(tc)
            cal = Calib(va, te, Dv, Dt, enrolled)
            frozen[(fold, sname)], calibs[(fold, sname)] = fz, cal
            base = dict(dataset=ds, unit=u, fold=fold, system=sname)
            # clean false alarms (per unit, and per person below) and the lie bench groups
            Dc = Dt[(te.condition == "clean").to_numpy()]
            score_rows(tc, Dc, cal, None, dict(base, bench="lies", group="clean"), recs)
            pv = cal.p_val(tc, Dc)
            pe = cal.p_enroll(tc, Dc)
            ein = cal.in_enroll(tc)
            for per, k in tc.groupby("subject").groups.items():
                k = tc.index.get_indexer(k)
                for a in ALPHAS:
                    fa_person.append(dict(dataset=ds, unit=u, person=str(per), system=sname, calib="val", alpha=a,
                                          n=len(k), fa=float(np.mean(pv[k] <= a))))
                    ke = k[~ein[k]]
                    if len(ke):
                        fa_person.append(dict(dataset=ds, unit=u, person=str(per), system=sname, calib="enroll",
                                              alpha=a, n=len(ke), fa=float(np.mean(pe[ke] <= a))))
            for grp in ("s_swap", "c_swap_same", "h_all"):
                k = te.condition.str.startswith(grp + ":").to_numpy() | (te.condition == grp).to_numpy()
                rows = te[k]
                score_rows(rows, Dt[k], cal, changed_vs_clean(rows, tc), dict(base, bench="lies", group=grp), recs)
    if chk > 1e-9:
        raise SystemExit(f"{ds}: frozen fits differ from the stored paper numbers by {chk:.2e}: stop and paste this")
    print(f"check 1 ({DATASETS[ds]}): REV3 / TMC / ECML lie AUROC reproduce the stored numbers "
          f"(largest difference {chk:.1e})")
    clean_ref = lie_ex[(lie_ex.part == "test") & (lie_ex.condition == "clean")]

    for bench in BENCHES[ds]:
        b_ex, b_ev = load_bench(ds, bench)
        if folds is not None:
            b_ex, b_ev = b_ex[b_ex.fold.isin(folds)], b_ev[b_ev.fold.isin(folds)]
        bt = b_ex[b_ex.part != "val"]
        if bt.empty:                       # e.g. MMAct no-watch: only folds 1, 9, 10, 12, 15, 19 have such clips
            print(f"skipped: {DATASETS[ds]} {bench} has no rows in the selected folds")
            continue
        check_clean(clean_ref[clean_ref.fold.isin(bt.fold.unique())], bt,
                    ["pred", "msp", "exp_js", "s4"] + [f"exp_support_{m}" for m in CP.EXP[ds]], f"{ds} {bench}")
        for m in MS.MAIN_EV[ds]:
            le = lie_ev[(lie_ev.method == m) & (lie_ev.part == "test") & lie_ev.fold.isin(bt.fold.unique())]
            check_clean(le, b_ev[(b_ev.method == m) & (b_ev.part != "val")], ["pred", "msp", "u", "conflict"],
                        f"{ds} {bench} {m}")
        for fold in sorted(bt.fold.unique()):
            for sname, (which, feats) in SYS.items():
                B = pick(b_ex if which == "ex" else b_ev, which)
                B = B[(B.fold == fold) & (B.part != "val")]
                L = pick(lie_ex if which == "ex" else lie_ev, which)
                tc = L[(L.fold == fold) & (L.part == "test") & (L.condition == "clean")]
                fz, cal = frozen[(fold, sname)], calibs[(fold, sname)]
                u = str(unit(tc))
                rows = B[B.condition != "clean"]
                if rows.empty:
                    continue
                D = fz.apply(rows)[0]
                base = dict(dataset=ds, unit=u, fold=fold, system=sname, bench=bench)
                if bench == "adapt":
                    rows = rows.assign(cand=rows.condition.str.split(":c").str[-1].astype(int))
                    cp = tc[["fold", "seed", "clip", "pred"]].rename(columns={"pred": "pred_clean"})
                    picked, rand = IA.attack(rows, D, cp)
                    for grp, r in (("adapt_random", rand), ("adapt_best", picked)):
                        score_rows(r, r.D.to_numpy(), cal, r.changed.to_numpy(), dict(base, group=grp), recs)
                    continue
                grp = rows.condition.str.split(":").str[0].to_numpy()
                ch = changed_vs_clean(rows, tc)
                for g in np.unique(grp):
                    k = grp == g
                    score_rows(rows[k], D[k], cal, None if ch is None else ch[k], dict(base, group=g), recs)
        print(f"scored: {DATASETS[ds]} {bench}")
        del b_ex, b_ev, bt
        gc.collect()
    return pd.DataFrame(recs), pd.DataFrame(fa_person)


# ---------------------------------------------------------------- report
FAMILY = [("s_swap", "lie: same person, other activity"), ("c_swap_same", "replay: same person, same activity"),
          ("h_all", "harmless change (should NOT alarm)"), ("x_swap", "cross-person, other activity"),
          ("x_swap_same", "cross-person, same activity"), ("adapt_random", "adaptive bench: random candidate"),
          ("adapt_best", "adaptive bench: attacker's best")]


def summary(R, FP):
    print("\n=== B.1 VALIDITY: clean false-alarm rate (mean over units; worst person in brackets)")
    for ds in R.dataset.unique():
        print(f"\n{DATASETS[ds]}")
        for sname in R[R.dataset == ds].system.unique():
            for calib in ("val", "enroll"):
                q = R[(R.dataset == ds) & (R.system == sname) & (R.calib == calib) & (R.group == "clean")]
                f = FP[(FP.dataset == ds) & (FP.system == sname) & (FP.calib == calib)]
                cells = []
                for a in ALPHAS:
                    m = q[q.alpha == a].alarm.mean()
                    w = f[f.alpha == a].fa.max()
                    cells.append(f"a={a:.2f}: {100 * m:5.1f}% [{100 * w:5.1f}]")
                print(f"  {sname:10s} {calib:6s} " + "  ".join(cells))
    print("\n=== Detection at alpha = 0.05 (val | enroll) and at matched 5% false alarms; mean over units")
    for ds in R.dataset.unique():
        print(f"\n{DATASETS[ds]}")
        d = R[(R.dataset == ds) & (R.alpha == 0.05)]
        groups = [g for g, _ in FAMILY if g in d.group.unique()]
        other = sorted(set(d.group.unique()) - set(groups) - {"clean"})
        for g in groups + other:
            label = dict(FAMILY).get(g, g)
            parts = []
            for sname in d.system.unique():
                x = d[(d.group == g) & (d.system == sname)]
                v = {c: x[x.calib == c].alarm.mean() for c in ("val", "enroll", "matched")}
                parts.append(f"{sname} {100 * v['val']:4.0f}|{100 * v['enroll']:4.0f}|{100 * v['matched']:4.0f}")
            print(f"  {label[:38]:38s} " + "  ".join(parts))
        for g in ("adapt_random", "adapt_best"):
            x = d[d.group == g]
            if len(x):
                print(f"  attack success, {g:12s} (matched): " + "  ".join(
                    f"{s} {100 * x[(x.system == s) & (x.calib == 'matched')].success.mean():4.1f}%"
                    for s in x.system.unique()))


def predictions(R, FP):
    print("\n=== Predictions (plan C1, C2; amendment 1: E1, E2, M1, M2)")
    clean = R[(R.group == "clean") & (R.system == "REV3")]
    mv = clean[clean.calib == "val"].groupby(["dataset", "alpha"]).alarm.mean()
    c1 = all(abs(v - a) <= 0.03 for (d, a), v in mv.items())
    print(f"  C1 val, |mean FA - alpha| <= 0.03 at every alpha, every dataset: "
          + "; ".join(f"{DATASETS[d]} " + " ".join(f"{100 * mv[(d, a)]:.1f}" for a in ALPHAS) for d in mv.index.levels[0])
          + f"  -> {'HELD' if c1 else 'FAILED'}")
    f = FP[(FP.system == "REV3") & (FP.calib == "val") & (FP.alpha == 0.05)]
    worst = f.groupby("dataset").fa.max()
    c2 = all(worst.get(d, 0) > 0.10 for d in ("d1v2", "d2v") if d in worst)
    print(f"  C2 val, alpha 0.05, some person > 10% on UTD-MHAD and MMAct: "
          + ", ".join(f"{DATASETS[d]} worst {100 * v:.1f}%" for d, v in worst.items()) + f"  -> {'HELD' if c2 else 'FAILED'}")
    me = clean[clean.calib == "enroll"].groupby(["dataset", "alpha"]).alarm.mean()
    e1 = all(abs(me[(d, a)] - a) <= 0.02 for d in me.index.levels[0] for a in (0.05, 0.10, 0.20))
    print(f"  E1 enroll, |mean FA - alpha| <= 0.02 at 0.05/0.10/0.20: "
          + "; ".join(f"{DATASETS[d]} " + " ".join(f"{100 * me[(d, a)]:.1f}" for a in (0.05, 0.10, 0.20))
                      for d in me.index.levels[0]) + f"  -> {'HELD' if e1 else 'FAILED'}")
    fe = FP[(FP.system == "REV3") & (FP.calib == "enroll") & (FP.alpha == 0.05)].groupby("dataset").fa.max()
    e2 = all(v <= 0.15 for v in fe.values)
    print(f"  E2 enroll, alpha 0.05, no person > 15%: " + ", ".join(f"{DATASETS[d]} worst {100 * v:.1f}%" for d, v in fe.items())
          + f"  -> {'HELD' if e2 else 'FAILED'}")
    m = R[(R.calib == "matched")]
    lie = m[m.group == "s_swap"].groupby(["dataset", "system"]).alarm.mean().unstack()
    evs = [c for c in lie.columns if c not in ("REV3", "confidence")]
    m1 = all(lie.loc[d, "REV3"] > lie.loc[d, e] for d in lie.index for e in evs if pd.notna(lie.loc[d, e]))
    print("  M1 matched, REV3 catches more lies than TMC / ECML on every dataset: "
          + "; ".join(f"{DATASETS[d]} " + " ".join(f"{c} {100 * lie.loc[d, c]:.1f}" for c in lie.columns if pd.notna(lie.loc[d, c]))
                      for d in lie.index) + f"  -> {'HELD' if m1 else 'FAILED'}")
    sc = m[m.group == "adapt_best"].groupby(["dataset", "system"]).success.mean().unstack()
    wins = sum(all(sc.loc[d, "REV3"] < sc.loc[d, e] for e in evs if pd.notna(sc.loc[d, e])) for d in sc.index)
    print("  M2 matched, adaptive success lower against REV3 than TMC / ECML on >= 2 datasets: "
          + "; ".join(f"{DATASETS[d]} " + " ".join(f"{c} {100 * sc.loc[d, c]:.1f}" for c in sc.columns if pd.notna(sc.loc[d, c]))
                      for d in sc.index) + f"  -> {'HELD' if wins >= 2 else 'FAILED'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="d1v2,d2v,d3")
    ap.add_argument("--folds", default=None, help="comma list (code check only)")
    ap.add_argument("--tag", default="", help="output suffix for a code check")
    args = ap.parse_args()
    folds = None if args.folds is None else [int(f) for f in args.folds.split(",")]
    pd.set_option("display.width", 220)
    Rs, Fs = [], []
    for ds in args.datasets.split(","):
        R, F = run_dataset(ds, folds)
        Rs.append(R); Fs.append(F)
        gc.collect()
    R, FP = pd.concat(Rs, ignore_index=True), pd.concat(Fs, ignore_index=True)
    if folds is not None or args.tag:
        print("\nCODE CHECK (subset of folds): not the paper's numbers")
    summary(R, FP)
    predictions(R, FP)
    suf = f"_{args.tag}" if args.tag else ""
    R.to_csv(RES / f"iotj_conformal_rates{suf}.csv", index=False)
    FP.to_csv(RES / f"iotj_conformal_fa_person{suf}.csv", index=False)
    print(f"\nsaved: results/certificate/iotj_conformal_rates{suf}.csv, iotj_conformal_fa_person{suf}.csv")


if __name__ == "__main__":
    main()
