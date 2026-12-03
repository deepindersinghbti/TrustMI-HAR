"""IoTJ plan Part B.3 as fixed by amendment 5 (docs/plan_iotj_amend5_2026-12-03.md): certified use / drop / abstain
by Learn-then-Test (LTT, Angelopoulos et al.), Hoeffding-Bentkus p-values, fixed-sequence testing.

Systems (frozen exactly as in B.1 and the fault scorer: cert_fault_score.Frozen, revision 1, fitted on the fold's
validation lie bench, applied unchanged): REV3 (main; its naming rule, revision-1 use / drop to the backups),
confidence alone (use / abstain only), TMC alone and ECML alone (their own naming and drop = their fusion without the
named sensor). The abstain score A is each system's lie score (revision 1). A clip is answered when A < lambda.

Stream of one person (per seed; R draws keyed on (700, dataset, person, seed, draw)): every clip gets ONE version,
clean 50% / s_swap 30% / c_swap_same 10% / h_all 10%, sensor or variant uniform among the clip's available versions,
category redrawn among the available ones if the drawn one has none for the clip (= renormalised probabilities).
  val          calibration = the fold's validation clips (one version each, drawn per draw); test = all the person's clips
  enroll_n50   calibration = n_E = min(50, half) of the person's clips (random); test = the rest
  enroll_half  the same with n_E = half of the person's clips (the n50 set is the first part of the same shuffle)
Loss = answered and the final answer wrong. Grid: -inf, the 0.5%..100% quantiles of A on the fold's validation rows
(no labels), +inf (202 values, strict to loose). The chosen lambda is the last one before the first p > delta.

CHECKS FIRST (stop on failure):
  3. the HB p-value reproduces the amendment's feasibility table; fixed-sequence picks the right index on fixed cases
  4. synthetic risk curve: true risk at the chosen lambda <= eps in >= 1 - delta of 1,000 draws (n = 50 and 400);
     planted bug = the plug-in rule (largest lambda with empirical risk <= eps, no test) must FAIL this check.
     (Amendment 5 named "testing loose to strict" as the planted bug; with a loss that only grows with lambda that
     order stops at once and abstains on everything, which is safe, so the check could not catch it. The plug-in
     rule is the bug the check can catch. This changes a check, not a result.)
  1. each frozen system with a naming rule reproduces per_subject on the lie test rows exactly (lie AUROC, naming,
     policy accuracies; cert_fault_score.check_frozen_on_lies)
  2. every draw: one version per clip, enrollment and test clips disjoint, only rows present for every system; the
     realised mix pooled per dataset within 3 points of 50 / 30 / 10 / 10
Outputs (results/certificate/):
  iotj_ltt_draws[_<tag>].parquet    one row per draw (git-ignored like every parquet here; rebuilt exactly by this script)
  iotj_ltt_per_unit[_<tag>].csv     per unit: share of draws with risk <= eps, mean answered, mean risk, ...
Grades L1-L5 at the end.
  python scripts/iotj_ltt.py --folds 0 --draws 5 --tag f0     smoke run (code check, never the paper's numbers)
  python scripts/iotj_ltt.py                                  full run
"""
import argparse, sys, time, zlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
EPS = (0.05, 0.10, 0.15)
DELTA = 0.10
CATS = ("clean", "s_swap", "c_swap_same", "h_all")
MIX = np.array([0.5, 0.3, 0.1, 0.1])
CALIBS = ("val", "enroll_n50", "enroll_half")
N_ENROLL = 50
KEYS = ["fold", "part", "seed", "clip", "condition"]
FEAS = {50: (0, 1, 2), 108: (1, 5, 9), 200: (4, 12, 20), 422: (12, 30, 49), 1000: (37, 82, 129)}   # amendment 5


# ---------------------------------------------------------------- LTT core (no project imports)
def _h1(a, b):
    a = np.asarray(a, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(a > 0, a * np.log(a / b), 0.0)
    return t + (1 - a) * np.log((1 - a) / (1 - b))


@lru_cache(maxsize=None)
def hb_table(n, eps):
    """Hoeffding-Bentkus p-value for k = 0..n losses out of n (null hypothesis: risk > eps)."""
    k = np.arange(n + 1)
    hoef = np.exp(-n * _h1(np.minimum(k / n, eps), eps))
    bent = np.e * binom.cdf(k, n, eps)
    return np.minimum(hoef, bent)


def fixed_sequence(p, delta=DELTA):
    """Walk strict -> loose while p <= delta. Returns (index of the last passing value, any passed).
    If the first value fails, index 0 (lambda = -inf: abstain on everything)."""
    fail = p > delta
    ff = int(np.argmax(fail)) if fail.any() else len(p)
    return max(ff - 1, 0), ff > 0


def ltt_pick(A_cal, W_cal, grid, eps, rule="ltt"):
    """Index into grid chosen from calibration scores A_cal and wrong flags W_cal (answered iff A < lambda)."""
    n = len(A_cal)
    counts = np.searchsorted(np.sort(A_cal[W_cal]), grid, side="left")       # answered-and-wrong per lambda
    if rule == "plugin":                                                      # planted bug for check 4 only
        ok = np.nonzero(counts / n <= eps)[0]
        return (int(ok[-1]) if len(ok) else 0), len(ok) > 0
    return fixed_sequence(hb_table(n, eps)[counts])


# ---------------------------------------------------------------- versions of clips
def build(Ksub):
    """Per-clip version table of a set of rows (Ksub: columns clip, cat; index = row id in K)."""
    s = Ksub.sort_values(["clip", "cat"], kind="stable")
    clips, ci = np.unique(s["clip"].to_numpy(), return_inverse=True)
    counts = np.zeros((len(clips), len(CATS)), int)
    np.add.at(counts, (ci, s["cat"].to_numpy()), 1)
    start = np.r_[0, np.cumsum(counts.ravel())[:-1]].reshape(counts.shape)
    return clips, counts, start, s.index.to_numpy()


def draw_versions(st, rng):
    """One row id per clip (in clip order) and its category, by the amendment's mix."""
    clips, counts, start, rows = st
    n = len(clips)
    avail = counts > 0
    pr = avail * MIX
    pr = pr / pr.sum(1, keepdims=True)
    u = rng.random(n)
    cat = np.argmax(np.cumsum(pr, 1) > u[:, None], axis=1)
    bad = ~avail[np.arange(n), cat]                       # floating-point edge: take the last available category
    if bad.any():
        cat[bad] = (avail[bad] * np.arange(1, len(CATS) + 1)).argmax(1)
    c = counts[np.arange(n), cat]
    j = start[np.arange(n), cat] + np.minimum((rng.random(n) * c).astype(int), c - 1)
    return rows[j], cat


def person_draws(st, st_val, A, W, grids, R, key, clip_of):
    """All draws of one person in one seed. Returns (columns dict, category counts, clips)."""
    nclip = len(st[0])
    nE = {"enroll_n50": min(N_ENROLL, nclip // 2), "enroll_half": nclip // 2}
    cols = {k: [] for k in ("system", "calib", "eps", "draw", "n_cal", "n_test", "lam_idx", "passed",
                            "risk", "answered", "acc_answered")}
    mix = np.zeros(len(CATS), int)
    for d in range(R):
        rng = np.random.default_rng(list(key) + [d])
        v_te, c_te = draw_versions(st, rng)
        perm = rng.permutation(nclip)
        v_va, c_va = draw_versions(st_val, rng)
        mix += np.bincount(c_te, minlength=len(CATS)) + np.bincount(c_va, minlength=len(CATS))
        streams = {"val": (v_va, v_te)}
        for name, n in nE.items():
            if n > 0:
                streams[name] = (v_te[perm[:n]], v_te[perm[n:]])
        for name, (cal, te) in streams.items():                                # check 2
            cc, ct = clip_of[cal], clip_of[te]
            if len(np.unique(cc)) != len(cc) or len(np.unique(ct)) != len(ct) or \
                    (name != "val" and np.intersect1d(cc, ct).size):
                raise SystemExit(f"check 2: {name} stream repeats a clip or mixes enrollment and test: stop and paste this")
        for s, a in A.items():
            w, g = W[s], grids[s]
            for name, (cal, te) in streams.items():
                counts = np.searchsorted(np.sort(a[cal][w[cal]]), g, side="left")
                at, wt = a[te], w[te]
                for eps in EPS:
                    i, passed = fixed_sequence(hb_table(len(cal), eps)[counts])
                    ans = at < g[i]
                    for k, v in (("system", s), ("calib", name), ("eps", eps), ("draw", d), ("n_cal", len(cal)),
                                 ("n_test", len(te)), ("lam_idx", i), ("passed", passed),
                                 ("risk", float(np.mean(ans & wt))), ("answered", float(ans.mean())),
                                 ("acc_answered", float(np.mean(~wt[ans])) if ans.any() else np.nan)):
                        cols[k].append(v)
    return cols, mix


# ---------------------------------------------------------------- checks 3 and 4
def check_feasibility():
    for n, want in FEAS.items():
        for eps, w in zip(EPS, want):
            got = int(np.nonzero(hb_table(n, eps) <= DELTA)[0].max(initial=-1))
            if got != w:
                raise SystemExit(f"check 3: n={n} eps={eps}: {got} errors pass, amendment says {w}: stop and paste this")
    for p, want in (([0.01, 0.05, 0.2, 0.01], (1, True)), ([0.5, 0.01], (0, False)), ([0.01, 0.02], (1, True))):
        if fixed_sequence(np.array(p)) != want:
            raise SystemExit(f"check 3: fixed-sequence on {p} gives {fixed_sequence(np.array(p))}, want {want}: stop")
    print("check 3: HB p-values reproduce the amendment's feasibility table; fixed-sequence picks correctly")


def check_synthetic(draws=1000):
    rng = np.random.default_rng(900)
    grid = np.r_[-np.inf, np.quantile(rng.random(5000), np.linspace(0.005, 1, 200)), np.inf]
    true_risk = lambda lam: np.clip(lam, 0, 1) ** 2 / 2               # A ~ U(0, 1), P(wrong | A) = A
    out = {}
    for n in (50, 400):
        for rule in ("ltt", "plugin"):
            v = 0
            for _ in range(draws):
                A = rng.random(n)
                W = rng.random(n) < A
                v += true_risk(grid[ltt_pick(A, W, grid, 0.10, rule)[0]]) > 0.10
            out[(n, rule)] = v / draws
    if max(out[(50, "ltt")], out[(400, "ltt")]) > DELTA:
        raise SystemExit(f"check 4: LTT violates eps in more than delta of draws {out}: stop and paste this")
    if min(out[(50, "plugin")], out[(400, "plugin")]) <= DELTA:
        raise SystemExit(f"check 4: the planted plug-in bug was NOT caught {out}: stop and paste this")
    print(f"check 4: synthetic violations LTT {100 * out[(50, 'ltt')]:.1f}% (n=50), {100 * out[(400, 'ltt')]:.1f}% "
          f"(n=400) <= {100 * DELTA:.0f}%; planted plug-in bug caught ({100 * out[(50, 'plugin')]:.1f}%, "
          f"{100 * out[(400, 'plugin')]:.1f}%)")


# ---------------------------------------------------------------- data (project imports from here on)
def project():
    import cert_policy as CP
    import cert_mi_score as MS
    import iotj_conformal as CF
    from cert_evidential_score import per_subject, ev_feats, ev_drop, EV_RULES, RES, EVFILE
    from cert_fault_score import Frozen, check_frozen_on_lies
    from cert_score import unit
    return dict(CP=CP, MS=MS, CF=CF, per_subject=per_subject, ev_feats=ev_feats, ev_drop=ev_drop, EV_RULES=EV_RULES,
                RES=RES, EVFILE=EVFILE, Frozen=Frozen, check_frozen_on_lies=check_frozen_on_lies, unit=unit)


def load(P, ds, folds):
    CP, MS = P["CP"], P["MS"]
    MS.journal_files(ds)
    lie = MS.add_mi(CP.load(ds), ds)
    lie = lie[lie.available]
    ev = pd.read_parquet(P["RES"] / f"{P['EVFILE'][ds]}.parquet")
    ev = ev[ev.available]
    if folds is not None:
        lie, ev = lie[lie.fold.isin(folds)], ev[ev.fold.isin(folds)]
    sig, rules = MS.SYSTEMS[MS.MAIN]
    systems = {"REV3": (lie, MS.signals(sig), rules, CP.backup_answer),
               "confidence": (lie, MS.signals(["s1"]), None, None),
               **{m.upper(): (ev[ev.method == m], P["ev_feats"], P["EV_RULES"], P["ev_drop"]) for m in MS.MAIN_EV[ds]}}
    return lie, systems


def run_dataset(P, ds, folds, R):
    t0 = time.time()
    lie, systems = load(P, ds, folds)
    refs = {s: P["per_subject"](L, ds, f, r, d, 1) for s, (L, f, r, d) in systems.items() if r}
    dkey = zlib.crc32(ds.encode())
    blocks, mix, n_chk1 = [], np.zeros(len(CATS), int), 0
    for fold in sorted(lie.fold.unique()):
        frames = {s: L[L.fold == fold] for s, (L, *_) in systems.items()}
        idx = None
        for s, F in frames.items():
            i = pd.MultiIndex.from_frame(F[KEYS])
            if i.has_duplicates:
                raise SystemExit(f"{ds} fold {fold} {s}: duplicate rows: stop and paste this")
            idx = i if idx is None else idx.intersection(i)
        lost = {s: len(F) - len(idx) for s, F in frames.items() if len(F) != len(idx)}
        if lost:
            print(f"  note ({DATASETS[ds]} fold {fold}): rows not present for every system, left out: {lost}")
        K = idx.to_frame(index=False)
        fam = K.condition.str.split(":").str[0]
        unknown = sorted(set(fam) - set(CATS))
        if unknown:
            raise SystemExit(f"{ds}: lie bench conditions outside the mix: {unknown}: stop and paste this")
        K["cat"] = fam.map({c: i for i, c in enumerate(CATS)}).to_numpy()
        A, W, grids = {}, {}, {}
        for s, (L, feats, rules, drop) in systems.items():
            F = frames[s]
            va, te = F[F.part == "val"], F[F.part == "test"]
            fz = P["Frozen"](va, ds, feats, rules, drop, 1)
            if rules:                                                                       # check 1
                P["check_frozen_on_lies"](fz, te, refs[s].loc[P["unit"](te)], f"{ds} {s} fold {fold}")
                n_chk1 += 1
            _, _, final, a = fz.apply(F)
            pos = pd.MultiIndex.from_frame(F[KEYS]).get_indexer(idx)
            if (pos < 0).any():
                raise SystemExit(f"{ds} fold {fold} {s}: alignment failed: stop and paste this")
            A[s], W[s] = a[pos], (final != F.y.to_numpy())[pos]
            grids[s] = np.r_[-np.inf, np.quantile(a[(F.part == "val").to_numpy()], np.linspace(0.005, 1, 200)), np.inf]
            if s == "REV3":
                K["subject"] = F.subject.to_numpy()[pos]
        u = str(P["unit"](frames["REV3"][frames["REV3"].part == "test"]))
        clip_of = K["clip"].to_numpy()
        for seed in sorted(K.seed.unique()):
            ks = (K.seed == seed).to_numpy()
            st_val = build(K[ks & (K.part == "val").to_numpy()])
            tm = ks & (K.part == "test").to_numpy()
            for person in sorted(pd.unique(K.subject[tm]), key=str):
                st = build(K[tm & (K.subject == person).to_numpy()])
                cols, m = person_draws(st, st_val, A, W, grids, R,
                                       (700, dkey, P["CF"].person_key(person), int(seed)), clip_of)
                mix += m
                blocks.append(pd.DataFrame(cols).assign(dataset=ds, unit=u, fold=int(fold), person=str(person),
                                                        seed=int(seed)))
        print(f"  {DATASETS[ds]} fold {fold} done ({time.time() - t0:.0f} s)")
    share = mix / mix.sum()
    if np.max(np.abs(share - MIX)) > 0.03:
        raise SystemExit(f"check 2: realised mix {np.round(100 * share, 1)} is more than 3 points from the plan: stop")
    print(f"check 1 ({DATASETS[ds]}): {n_chk1} frozen fits reproduce per_subject on the lie test rows exactly")
    print(f"check 2 ({DATASETS[ds]}): one version per clip, enrollment and test disjoint in every draw; realised mix "
          + " / ".join(f"{c} {100 * v:.1f}%" for c, v in zip(CATS, share)) + f"  ({time.time() - t0:.0f} s)")
    return pd.concat(blocks, ignore_index=True)


# ---------------------------------------------------------------- summaries and predictions
def per_unit(D):
    D = D.assign(ok=D.risk <= D.eps + 1e-12, abstain_all=D.lam_idx == 0)
    return D.groupby(["dataset", "unit", "system", "calib", "eps"], sort=False).agg(
        valid=("ok", "mean"), answered=("answered", "mean"), risk=("risk", "mean"),
        acc_answered=("acc_answered", "mean"), abstain_all=("abstain_all", "mean"), passed=("passed", "mean"),
        n_cal=("n_cal", "mean"), n_test=("n_test", "mean"), n_draws=("draw", "size")).reset_index()


def ds_mean(U, ds, system, calib, eps, col):
    q = U[(U.dataset == ds) & (U.system == system) & (U.calib == calib) & np.isclose(U.eps, eps)]
    return q[col].mean()


def report(U):
    print("\n=== B.3 certified use / drop / abstain (mean over units): valid = share of draws with test risk <= eps")
    for ds in U.dataset.unique():
        print(f"\n{DATASETS[ds]}   (calibration size, mean: " + ", ".join(
            f"{c} {U[(U.dataset == ds) & (U.calib == c)].n_cal.mean():.0f}" for c in CALIBS) + ")")
        for eps in EPS:
            for calib in CALIBS:
                cells = []
                for s in U[U.dataset == ds].system.unique():
                    cells.append(f"{s} valid {100 * ds_mean(U, ds, s, calib, eps, 'valid'):5.1f} answered "
                                 f"{100 * ds_mean(U, ds, s, calib, eps, 'answered'):5.1f} risk "
                                 f"{100 * ds_mean(U, ds, s, calib, eps, 'risk'):4.1f}")
                print(f"  eps={eps:.2f} {calib:11s} | " + " | ".join(cells))


def predictions(U, MS):
    print("\n=== Predictions (plan L1, L2; amendment 5: L3, L4, L5)")
    dss = list(U.dataset.unique())
    v = {d: ds_mean(U, d, "REV3", "val", 0.10, "valid") for d in dss}
    print("  L1 val, eps 0.10, REV3 valid share >= 0.80 on every dataset: "
          + ", ".join(f"{DATASETS[d]} {100 * x:.1f}%" for d, x in v.items())
          + f"  -> {'HELD' if all(x >= 0.80 for x in v.values()) else 'FAILED'}")
    if "d3" in dss:
        a = ds_mean(U, "d3", "REV3", "val", 0.10, "answered")
        print(f"  L2 val, eps 0.10, WearGait-PD REV3 answers >= 50%: {100 * a:.1f}%  -> {'HELD' if a >= 0.5 else 'FAILED'}")
    for calib in ("enroll_n50", "enroll_half"):
        v = {d: ds_mean(U, d, "REV3", calib, 0.10, "valid") for d in dss}
        print(f"  L3 {calib}, eps 0.10, REV3 valid share >= 0.90 on every dataset: "
              + ", ".join(f"{DATASETS[d]} {100 * x:.1f}%" for d, x in v.items())
              + f"  -> {'HELD' if all(x >= 0.90 for x in v.values()) else 'FAILED'}")
    for calib in ("enroll_n50", "enroll_half"):
        cells, wins = [], 0
        for d in dss:
            tmc = MS.MAIN_EV[d][0].upper()
            r, t = ds_mean(U, d, "REV3", calib, 0.10, "answered"), ds_mean(U, d, tmc, calib, 0.10, "answered")
            wins += r > t
            cells.append(f"{DATASETS[d]} REV3 {100 * r:.1f} vs {tmc} {100 * t:.1f}")
        print(f"  L4 {calib}, eps 0.10, REV3 answers more than TMC on >= 2 datasets: " + "; ".join(cells)
              + f"  -> {'HELD' if wins >= 2 else 'FAILED'}")
    a = {d: ds_mean(U, d, "REV3", "enroll_n50", 0.10, "answered") for d in dss}
    print("  L5 enroll_n50, eps 0.10, REV3 answers < 50% on every dataset: "
          + ", ".join(f"{DATASETS[d]} {100 * x:.1f}%" for d, x in a.items())
          + f"  -> {'HELD' if all(x < 0.5 for x in a.values()) else 'FAILED'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="d1v2,d2v,d3")
    ap.add_argument("--folds", default=None, help="comma list (code check only)")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--tag", default="", help="output suffix for a code check")
    args = ap.parse_args()
    folds = None if args.folds is None else [int(f) for f in args.folds.split(",")]
    pd.set_option("display.width", 220)
    t0 = time.time()
    check_feasibility()
    check_synthetic()
    P = project()
    D = pd.concat([run_dataset(P, ds, folds, args.draws) for ds in args.datasets.split(",")], ignore_index=True)
    code_check = folds is not None or bool(args.tag) or args.draws != 100
    if code_check:
        print("\nCODE CHECK (subset of folds or draws): not the paper's numbers")
    U = per_unit(D)
    report(U)
    predictions(U, P["MS"])
    suf = f"_{args.tag}" if args.tag else ""
    D.to_parquet(P["RES"] / f"iotj_ltt_draws{suf}.parquet", index=False)
    U.to_csv(P["RES"] / f"iotj_ltt_per_unit{suf}.csv", index=False)
    print(f"\nsaved: results/certificate/iotj_ltt_per_unit{suf}.csv (commit), iotj_ltt_draws{suf}.parquet "
          f"(git-ignored, rebuilt by this script)   total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
