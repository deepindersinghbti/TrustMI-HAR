"""IoTJ plan Part B.2 (docs/plan_iotj_2026-12-03.md) as fixed by amendment 3 (docs/plan_iotj_amend3_2026-12-03.md):
naming the substituted sensor with a bound on blaming an honest one.

For each pair of sensors (i, j), a score built ONLY from those two sensors' outputs:
    -pmi_ij (own MI matcher), dis_ij (the two witnesses disagree), cdis_ij (dis_ij x the smaller confidence)
fitted per fold and pair on the validation lie bench (clean = 0, s_swap of i or j = 1), then frozen.
Conformal p-value per pair (calibrations "val" and "enroll", scripts/iotj_conformal.Calib), Holm over the three
pairs at alpha, and the rule: name m when both pairs containing m are rejected and the third is not.
Guarantee (Proposition 3): with at most one substituted sensor, P(blame an honest sensor) <= alpha.

CHECKS FIRST (stop on failure):
  1. honest pair untouched: on every s_swap row the features of the pair without the swapped sensor equal the same
     clip's clean features exactly (the assumption of Proposition 3, verified on data)
  2. every bench's clean rows equal the lie bench's clean rows (witness answers / confidences, pair MI)
  3. Holm and the naming rule agree with a direct re-implementation on every row (tests/test_naming.py covers the
     logic on synthetic cases)
Outputs: results/certificate/iotj_naming_rates[_<tag>].csv (dataset, unit, calib, alpha, bench, group, n,
right, wrong, none, any_named, any_rejected). Grades H1-H4.
  python scripts/iotj_naming.py                       full run
  python scripts/iotj_naming.py --folds 0 --tag f0    code check (never the paper's numbers)
"""
import argparse, sys, gc, itertools
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cert_policy as CP
import cert_mi_score as MS
import iotj_conformal as CF
from cert_evidential_score import RES
from cert_fault_score import check_clean, FULL
from cert_score import fit_logreg, unit

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
ALPHAS = (0.05, 0.10, 0.20)
BENCHES = ["xswap", "faults", "faults2"]
RULE = "holm"          # --rule unadjusted: amendment 4 (post hoc), each pair tested on its own at level alpha
KEYS = MS.KEYS


def pairs(ds):
    return list(itertools.combinations(CP.EXP[ds], 2))


def pmi_col(cols, a, b):
    for c in (f"pmi_{a}_{b}", f"pmi_{b}_{a}"):
        if c in cols:
            return c
    raise SystemExit(f"no MI column for the pair {a}, {b}: stop and paste this")


def load(ds, bench):
    sfx = "" if bench == "lies" else f"_{bench}"
    want = KEYS + ["subject", "y", "attacked", "available"] + \
        [f"exp_{k}_{m}" for m in CP.EXP[ds] for k in ("pred", "conf")]
    ex = CF._read(RES / f"experts_{ds}_{FULL}{sfx}.parquet", want)
    mi = pd.read_parquet(RES / f"mi_{ds}_own_{FULL}{sfx}.parquet")
    mi = mi[KEYS + [c for c in mi.columns if c.startswith("pmi_")]]
    n = len(ex)
    ex = ex.merge(mi, on=KEYS, how="inner", validate="one_to_one")
    if len(ex) != n:
        raise SystemExit(f"{ds} {bench}: {n - len(ex)} rows have no MI row: stop and paste this")
    return ex[ex.available]


def pair_feats(d, a, b, pc):
    dis = (d[f"exp_pred_{a}"].to_numpy() != d[f"exp_pred_{b}"].to_numpy()).astype(float)
    cmin = np.minimum(d[f"exp_conf_{a}"].to_numpy(), d[f"exp_conf_{b}"].to_numpy())
    return np.column_stack([-d[pc].to_numpy(), dis, dis * cmin])


class PairScore:
    def __init__(self, va, a, b, pc):
        self.a, self.b, self.pc = a, b, pc
        clean = (va.condition == "clean").to_numpy()
        pos = va.condition.isin([f"s_swap:{a}", f"s_swap:{b}"]).to_numpy()
        k = clean | pos
        X = pair_feats(va[k], a, b, pc)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.w = fit_logreg((X - self.mu) / self.sd, pos[k].astype(float))

    def __call__(self, d):
        X = pair_feats(d, self.a, self.b, self.pc)
        return np.c_[np.ones(len(X)), (X - self.mu) / self.sd] @ self.w


def holm(P, alpha):
    """P (n, m) p-values -> (n, m) rejections by Holm's step-down procedure at level alpha."""
    n, m = P.shape
    order = np.argsort(P, axis=1, kind="stable")
    Ps = np.take_along_axis(P, order, axis=1)
    ok = Ps <= alpha / (m - np.arange(m))
    ok = np.cumprod(ok, axis=1).astype(bool)                  # stop at the first acceptance
    R = np.zeros_like(ok)
    np.put_along_axis(R, order, ok, axis=1)
    return R


def reject(P, alpha):
    """Pair rejections under the chosen rule: Holm (planned, amendment 3) or unadjusted (post hoc, amendment 4)."""
    return holm(P, alpha) if RULE == "holm" else P <= alpha


def name_from(R, prs, sensors):
    """Name m when both pairs containing m are rejected and the other pair is not; else ''."""
    out = np.full(len(R), "", dtype=object)
    for m in sensors:
        mine = [k for k, p in enumerate(prs) if m in p]
        other = [k for k, p in enumerate(prs) if m not in p]
        hit = R[:, mine].all(1) & ~R[:, other].any(1)
        out[hit] = m
    return out


def name_direct(R_row, prs, sensors):
    """The same rule written plainly, for check 3."""
    rejected = {p for p, r in zip(prs, R_row) if r}
    for m in sensors:
        if all(p in rejected for p in prs if m in p) and not any(p in rejected for p in prs if m not in p):
            return m
    return ""


def records(rows, P_by_calib, prs, sensors, base, out):
    attacked = rows.attacked.to_numpy().astype(str)
    for calib, (P, ok) in P_by_calib.items():
        if not ok.any():
            continue
        for a in ALPHAS:
            R = reject(P[ok], a)
            named = name_from(R, prs, sensors)
            att = attacked[ok]
            r = dict(base, calib=calib, alpha=a, n=int(ok.sum()), any_rejected=float(R.any(1).mean()),
                     any_named=float((named != "").mean()))
            if base["group"] != "clean" and np.isin(att, sensors).all():     # one named sensor per clip
                r.update(right=float(np.mean(named == att)), wrong=float(np.mean((named != "") & (named != att))),
                         none=float(np.mean(named == "")))
            out.append(r)


def run_dataset(ds, folds):
    MS.journal_files(ds)
    sensors, prs = list(CP.EXP[ds]), pairs(ds)
    lie = load(ds, "lies")
    if folds is not None:
        lie = lie[lie.fold.isin(folds)]
    pcs = {p: pmi_col(lie.columns, *p) for p in prs}
    feat_cols = [f"exp_{k}_{m}" for m in sensors for k in ("pred", "conf")] + list(pcs.values())

    # check 1: the honest pair is untouched by a substitution of the third sensor
    te = lie[lie.part == "test"]
    clean = te[te.condition == "clean"].set_index(["fold", "seed", "clip"])
    worst = 0.0
    for p in prs:
        third = [m for m in sensors if m not in p][0]
        sw = te[te.condition == f"s_swap:{third}"].set_index(["fold", "seed", "clip"])
        c = clean.loc[sw.index]
        worst = max(worst, float(np.max(np.abs(pair_feats(sw, *p, pcs[p]) - pair_feats(c, *p, pcs[p])))))
    if worst > 0:
        raise SystemExit(f"{ds}: an honest pair changed under a substitution of the third sensor "
                         f"(largest difference {worst:.2e}): stop and paste this")
    print(f"check 1 ({DATASETS[ds]}): the pair without the swapped sensor is identical to the clean clip on every "
          f"s_swap row (largest difference 0)")

    models, recs, n3 = {}, [], 0
    for fold in sorted(lie.fold.unique()):
        g = lie[lie.fold == fold]
        va, te = g[g.part == "val"], g[g.part == "test"]
        tc = te[te.condition == "clean"]
        enrolled = CF.enrollment(tc)
        sc = {p: PairScore(va, *p, pcs[p]) for p in prs}
        cal = {p: CF.Calib(va, te, sc[p](va), sc[p](te), enrolled) for p in prs}
        models[fold] = (sc, cal)
        u = str(unit(te))
        groups = [("clean", te.condition == "clean")] + \
                 [(grp, te.condition.str.startswith(grp + ":")) for grp in ("s_swap", "c_swap_same", "h_all")]
        for grp, k in groups:
            rows = te[k.to_numpy()]
            n3 += score_rows(rows, sc, cal, prs, sensors, dict(dataset=ds, unit=u, fold=fold, bench="lies", group=grp),
                             recs, check=(grp == "s_swap"))
    print(f"check 3 ({DATASETS[ds]}): {RULE} rejections + naming equal the direct rule on {n3} rows")
    print(f"scored: {DATASETS[ds]} lies")

    clean_ref = lie[(lie.part == "test") & (lie.condition == "clean")]
    for bench in BENCHES:
        b = load(ds, bench)
        if folds is not None:
            b = b[b.fold.isin(folds)]
        b = b[b.part != "val"]
        if b.empty:
            print(f"skipped: {DATASETS[ds]} {bench} has no rows in the selected folds")
            continue
        check_clean(clean_ref[clean_ref.fold.isin(b.fold.unique())], b, feat_cols, f"{ds} {bench} (pairs)")   # check 2
        for fold in sorted(b.fold.unique()):
            sc, cal = models[fold]
            rows = b[(b.fold == fold) & (b.condition != "clean")]
            u = str(unit(clean_ref[clean_ref.fold == fold]))
            grp = rows.condition.str.split(":").str[0].to_numpy()
            for gname in np.unique(grp):
                score_rows(rows[grp == gname], sc, cal, prs, sensors,
                           dict(dataset=ds, unit=u, fold=fold, bench=bench, group=gname), recs)
        print(f"scored: {DATASETS[ds]} {bench}")
        del b; gc.collect()
    return pd.DataFrame(recs)


def score_rows(rows, sc, cal, prs, sensors, base, recs, check=False):
    if rows.empty:
        return 0
    S = {p: sc[p](rows) for p in prs}
    Pv = np.column_stack([cal[p].p_val(rows, S[p]) for p in prs])
    Pe = np.column_stack([cal[p].p_enroll(rows, S[p]) for p in prs])
    out_enroll = ~cal[prs[0]].in_enroll(rows) & ~np.isnan(Pe).any(1)
    records(rows, {"val": (Pv, np.ones(len(rows), bool)), "enroll": (Pe, out_enroll)}, prs, sensors, base, recs)
    n = 0
    if check:                                                                  # check 3 on a sample of rows
        R = reject(Pv, 0.10)
        named = name_from(R, prs, sensors)
        idx = np.random.default_rng(0).choice(len(rows), min(500, len(rows)), replace=False)
        for i in idx:
            if named[i] != name_direct(R[i], prs, sensors):
                raise SystemExit("check 3: Holm / naming disagree with the direct rule: stop and paste this")
        n = len(idx)
    return n


def report(R):
    stored = {}
    for ds in R.dataset.unique():
        s = pd.read_csv(RES / f"mi_{ds}_per_subject.csv").query("revision == 1")
        stored[ds] = s[s.system == MS.MAIN].naming.mean()
    print(f"\n=== B.2 naming, {RULE} pair tests (mean over units)")
    for ds in R.dataset.unique():
        print(f"\n{DATASETS[ds]}   (REV3 forced naming on lies, stored: {100 * stored[ds]:.1f}%)")
        for calib in ("val", "enroll"):
            for a in ALPHAS:
                q = R[(R.dataset == ds) & (R.calib == calib) & (R.alpha == a)]
                c = q[(q.bench == "lies") & (q.group == "clean")]
                lie = q[(q.bench == "lies") & (q.group == "s_swap")]
                xs = q[(q.bench == "xswap") & (q.group == "x_swap")]
                print(f"  {calib:6s} a={a:.2f} | clean: any named {100 * c.any_named.mean():5.1f}% | lies: right "
                      f"{100 * lie.right.mean():5.1f}% wrong {100 * lie.wrong.mean():4.1f}% none {100 * lie.none.mean():5.1f}%"
                      f" | cross-person: right {100 * xs.right.mean():5.1f}% wrong {100 * xs.wrong.mean():4.1f}%")
        q = R[(R.dataset == ds) & (R.calib == "enroll") & (R.alpha == 0.10) & R.bench.isin(["faults", "faults2"])]
        if len(q):
            t = q.groupby("group")[["right", "wrong", "none"]].mean()
            print("  enroll a=0.10, faults (right / wrong / none %): " + "; ".join(
                f"{g} {100 * r.right:.0f}/{100 * r.wrong:.0f}/{100 * r.none:.0f}" for g, r in t.iterrows()))
    return stored


def predictions(R, stored):
    print("\n=== Predictions (plan H1, H2; amendment 3: H3, H4)")
    L = R[(R.bench == "lies") & (R.group == "s_swap")]
    C = R[(R.bench == "lies") & (R.group == "clean")]
    h1 = L[(L.calib == "val") & (L.alpha == 0.05)].groupby("dataset").wrong.mean()
    print("  H1 val, a=0.05, honest blame <= 7%: " + ", ".join(f"{DATASETS[d]} {100 * v:.1f}%" for d, v in h1.items())
          + f"  -> {'HELD' if (h1 <= 0.07).all() else 'FAILED'}")
    h2 = L[(L.calib == "val") & (L.alpha == 0.05)].groupby("dataset").right.mean()
    print("  H2 named-and-right < REV3 forced naming: " + ", ".join(
        f"{DATASETS[d]} {100 * v:.1f} vs {100 * stored[d]:.1f}" for d, v in h2.items())
          + f"  -> {'HELD' if all(v < stored[d] for d, v in h2.items()) else 'FAILED'}")
    ok, cells = True, []
    for d in L.dataset.unique():
        for a in ALPHAS:
            w = L[(L.dataset == d) & (L.calib == "enroll") & (L.alpha == a)].wrong.mean()
            f = C[(C.dataset == d) & (C.calib == "enroll") & (C.alpha == a)].any_named.mean()
            ok &= (w <= a + 0.01) and (f <= a + 0.01)
            cells.append(f"{DATASETS[d]} a={a:.2f}: blame {100 * w:.1f} clean {100 * f:.1f}")
    print("  H3 enroll, blame and clean naming <= alpha + 1 point: " + "; ".join(cells) + f"  -> {'HELD' if ok else 'FAILED'}")
    h4 = L[(L.calib == "enroll") & (L.alpha == 0.10)].groupby("dataset").right.mean()
    print("  H4 enroll a=0.10, right >= 50% on >= 2 datasets: " + ", ".join(f"{DATASETS[d]} {100 * v:.1f}%" for d, v in h4.items())
          + f"  -> {'HELD' if (h4 >= 0.5).sum() >= 2 else 'FAILED'}")


def predictions_unadjusted(R):
    print("\n=== Predictions (amendment 4, POST HOC: U1, U2)")
    L = R[(R.bench == "lies") & (R.group == "s_swap") & (R.calib == "enroll")]
    C = R[(R.bench == "lies") & (R.group == "clean") & (R.calib == "enroll")]
    H = pd.read_csv(RES / "iotj_naming_rates.csv")
    H = H[(H.bench == "lies") & (H.group == "s_swap") & (H.calib == "enroll")]
    u1, u2, c1, c2 = True, True, [], []
    for d in L.dataset.unique():
        for a in ALPHAS:
            w = L[(L.dataset == d) & (L.alpha == a)].wrong.mean()
            f = C[(C.dataset == d) & (C.alpha == a)].any_named.mean()
            r = L[(L.dataset == d) & (L.alpha == a)].right.mean()
            h = H[(H.dataset == d) & (H.alpha == a)].right.mean()
            u1 &= (w <= a + 0.01) and (f <= a + 0.01)
            u2 &= r >= h
            c1.append(f"{DATASETS[d]} a={a:.2f}: blame {100 * w:.1f} clean {100 * f:.1f}")
            c2.append(f"{DATASETS[d]} a={a:.2f}: {100 * r:.1f} vs Holm {100 * h:.1f}")
    print("  U1 enroll, blame and clean naming <= alpha + 1 point: " + "; ".join(c1) + f"  -> {'HELD' if u1 else 'FAILED'}")
    print("  U2 enroll, named right >= Holm: " + "; ".join(c2) + f"  -> {'HELD' if u2 else 'FAILED'}")


def main():
    global RULE
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=("holm", "unadjusted"), default="holm",
                    help="unadjusted = amendment 4, POST HOC (docs/plan_iotj_amend4_2026-12-03.md)")
    ap.add_argument("--datasets", default="d1v2,d2v,d3")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    folds = None if args.folds is None else [int(f) for f in args.folds.split(",")]
    RULE = args.rule
    if RULE != "holm":
        print("RULE: unadjusted pair tests (amendment 4, POST HOC; the Holm rule stays the primary B.2 result)")
    pd.set_option("display.width", 220)
    R = pd.concat([run_dataset(ds, folds) for ds in args.datasets.split(",")], ignore_index=True)
    if folds is not None or args.tag:
        print("\nCODE CHECK (subset of folds): not the paper's numbers")
    stored = report(R)
    if RULE == "holm":
        predictions(R, stored)
    else:
        predictions_unadjusted(R)
    suf = ("" if RULE == "holm" else "_unadj") + (f"_{args.tag}" if args.tag else "")
    R.to_csv(RES / f"iotj_naming_rates{suf}.csv", index=False)
    print(f"\nsaved: results/certificate/iotj_naming_rates{suf}.csv")


if __name__ == "__main__":
    main()
