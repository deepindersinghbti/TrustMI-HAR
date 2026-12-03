"""IoTJ addition item 7 (docs/plan_iotj_amend7_2026-12-03.md): continuous monitoring over consecutive clips.

Scores: each system's lie score D frozen exactly as in B.1 (REV3, confidence, TMC, ECML; Frozen, revision 1, fitted on
the fold's validation lie bench), applied to the test rows of the lie, xswap, faults and faults2 benches.
Setup and stream: item 6's shuffles (key 800, R draws); setup = clips ranked < 50 (clean versions); people with fewer
than 100 clips left out. Stream = the other clips, in shuffle order ("random") or, on WearGait-PD only, in recording
order ("recording": sorted by recording file and start time from data/processed/weargait_v1_clips.parquet).
Scenarios: clean; lie (s_swap:<sensor>); cross-person (x_swap:<sensor>); every fault type and level
(f_<type>:<level>:<sensor>). An attack starts at tau ~ U{10..T-20} and persists; one sensor per stream; both keyed on
(900, dataset, person, seed, draw, scenario). A post-onset clip with no stored version stays clean (share reported).
Monitors:
  martingale  online smoothed conformal p-values (bag = setup + earlier stream clips; theta keyed on
              (901, dataset, person, seed, draw)), composite jumper over power bets k in {0.05, 0.1, 0.2, 0.5, 1},
              J = 0.01, alarm at the first capital >= 1/alpha; P(any false alarm on a clean exchangeable stream) <= alpha
  per-clip    the B.1 alarm: fixed setup bag, p = (1 + #{setup >= s}) / (n + 1) <= alpha
CHECKS (stop on failure): 1 synthetic (bound, uniform p-values, planted bug caught, shift detected); 2 the per-clip
baseline's clean false-alarm rate per clip equals item 6 at n_E = 50, draw by draw (iotj_setup_draws.parquet, 1e-12); 3 every bench's clean
rows equal the lie bench's (cert_fault_score.check_clean); 4 recording order: every WearGait-PD clip found with the
same person in weargait_v1_clips.parquet.
Outputs (results/certificate/): iotj_monitor_summary[_<tag>].csv (commit); iotj_monitor_streams[_<tag>].parquet
(per-unit delay counts; git-ignored, rebuilt by the script)
  python scripts/iotj_monitor.py --folds 0 --draws 5 --tag f0     smoke run (code check)
  python scripts/iotj_monitor.py                                  full run
"""
import argparse, gc, sys, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import iotj_ltt as LT                      # no project imports at module level
import iotj_setup_size as SS

DATASETS = LT.DATASETS
ALPHAS = (0.05, 0.10)
KAPPAS = np.array([0.05, 0.1, 0.2, 0.5, 1.0])
J = 0.01
N_SETUP = 50
BENCHES = ("lies", "xswap", "faults", "faults2")
MAXD = 1000
CHUNK = 8_000_000                          # elements per block of the earlier-clip comparison
WG_CLIPS = ROOT / "data/processed/weargait_v1_clips.parquet"


# ---------------------------------------------------------------- monitors (no project imports)
def _has_ties(bag, S):
    Z = np.sort(np.concatenate([bag, S], axis=1), axis=1)
    return bool((Z[:, 1:] == Z[:, :-1]).any())


def online_pvalues(bag, S, theta):
    """Smoothed online conformal p-values. bag (B, n) setup scores, S (B, T) streams, theta (B, T) in (0, 1].
    p_t = (#{bag + S[:t]: s > s_t} + theta_t (#{bag + S[:t]: s = s_t} + 1)) / (n + t + 1)."""
    B, T = S.shape
    n = bag.shape[1]
    ties = _has_ties(bag, S)
    gt = (bag[:, None, :] > S[:, :, None]).sum(2).astype(float)
    eq = (bag[:, None, :] == S[:, :, None]).sum(2).astype(float) if ties else np.zeros((B, T))
    low = np.tril(np.ones((T, T), bool), k=-1)                  # [t, j]: j < t
    step = max(1, CHUNK // (T * T))
    for a in range(0, B, step):
        X = S[a:a + step]
        gt[a:a + step] += ((X[:, None, :] > X[:, :, None]) & low).sum(2)
        if ties:
            eq[a:a + step] += ((X[:, None, :] == X[:, :, None]) & low).sum(2)
    return (gt + theta * (eq + 1)) / (n + np.arange(T) + 1)


def martingale_first(P, levels=ALPHAS, scale=1.0):
    """First t with capital >= 1/alpha (-1 if never). scale != 1 only for the planted-bug check."""
    B, T = P.shape
    K = len(KAPPAS)
    C = np.full((B, K), 1.0 / K)
    first = {a: np.full(B, -1) for a in levels}
    with np.errstate(over="ignore"):
        for t in range(T):
            C = (1 - J) * C + J * C.sum(1, keepdims=True) / K
            C = np.minimum(C * (scale * KAPPAS * P[:, t:t + 1] ** (KAPPAS - 1)), 1e250)   # only above every threshold
            cap = C.sum(1)
            for a in levels:
                hit = (first[a] < 0) & (cap >= 1 / a)
                first[a][hit] = t
    return first


def fixed_pvalues(bag, S):
    """The B.1 per-clip p-value against the setup only (same arithmetic as iotj_conformal.pvals)."""
    ge = (bag[:, None, :] >= S[:, :, None]).sum(2)
    return (1 + ge) / (bag.shape[1] + 1)


def first_true(A):
    return np.where(A.any(1), A.argmax(1), -1)


# ---------------------------------------------------------------- check 1 (synthetic)
def check_synthetic(n_streams=2000, T=300, n=50):
    from scipy.stats import kstest
    rng = np.random.default_rng(950)
    bag, S, th = rng.normal(size=(n_streams, n)), rng.normal(size=(n_streams, T)), 1 - rng.random((n_streams, T))
    P = online_pvalues(bag, S, th)
    ks = kstest(P[:200].ravel(), "uniform").pvalue
    f = martingale_first(P)
    fa = {a: float(np.mean(f[a] >= 0)) for a in ALPHAS}
    fb = martingale_first(P[:500], scale=1.2)
    bug = float(np.mean(fb[0.05] >= 0))
    S2 = S[:500].copy()
    S2[:, 150:] += 3.0
    f2 = martingale_first(online_pvalues(bag[:500], S2, th[:500]))
    det = float(np.mean(f2[0.05] >= 150))
    ok = ks > 0.01 and all(fa[a] <= a + 0.01 for a in ALPHAS) and bug > 0.06 and det >= 0.9
    msg = (f"KS p = {ks:.3f}; clean false alarm " + ", ".join(f"a={a:.2f}: {100 * v:.1f}%" for a, v in fa.items())
           + f"; planted bug (bets x1.2) false alarm {100 * bug:.1f}%; shift of 3 detected {100 * det:.1f}%")
    if not ok:
        raise SystemExit("check 1: " + msg + ": stop and paste this")
    print("check 1: synthetic " + msg)


# ---------------------------------------------------------------- data
def scenarios_of(cols):
    """{scenario: {sensor: column}} from the wide table's condition columns."""
    out = {}
    for c in cols:
        parts = c.split(":")
        if parts[0] == "s_swap" and len(parts) == 2:
            out.setdefault("lie", {})[parts[1]] = c
        elif parts[0] == "x_swap" and len(parts) == 2:
            out.setdefault("cross-person", {})[parts[1]] = c
        elif parts[0].startswith("f_") and len(parts) == 3:
            out.setdefault(f"{parts[0]}:{parts[1]}", {})[parts[2]] = c
    return dict(sorted(out.items()))


def load_all(P, ds, folds):
    CF, MS = P["CF"], P["MS"]
    MS.journal_files(ds)
    data = {}
    for b in BENCHES:
        ex, ev = CF.load_bench(ds, b)
        if folds is not None:
            ex, ev = ex[ex.fold.isin(folds)], ev[ev.fold.isin(folds)]
        data[b] = (ex, ev)
    lie_ex, lie_ev = data["lies"]
    ref = lie_ex[(lie_ex.part == "test") & (lie_ex.condition == "clean")]
    cols = ["pred", "msp", "exp_js", "s4"] + [f"exp_support_{m}" for m in P["CP"].EXP[ds]]
    for b in BENCHES[1:]:                                                                   # check 3
        bx, bv = data[b]
        bt = bx[bx.part != "val"]
        if bt.empty:
            print(f"  note: {DATASETS[ds]} {b} has no rows in the selected folds")
            continue
        P["check_clean"](ref[ref.fold.isin(bt.fold.unique())], bt, cols, f"{ds} {b}")
        for m in MS.MAIN_EV[ds]:
            le = lie_ev[(lie_ev.method == m) & (lie_ev.part == "test") & lie_ev.fold.isin(bt.fold.unique())]
            P["check_clean"](le, bv[(bv.method == m) & (bv.part != "val")], ["pred", "msp", "u", "conflict"],
                             f"{ds} {b} {m}")
    return data


def fold_wide(P, ds, data, fold, SYS):
    """{system: DataFrame indexed (seed, clip), columns = conditions, values = D}, on the keys every system has."""
    CF = P["CF"]
    wides = {}
    for s, (which, feats) in SYS.items():
        L = CF.pick(data["lies"][0] if which == "ex" else data["lies"][1], which)
        L = L[L.fold == fold]
        fz = P["Frozen"](L[L.part == "val"], ds, feats, None, None, 1)
        parts = []
        for b in BENCHES:
            ex, ev = data[b]
            F = CF.pick(ex if which == "ex" else ev, which)
            F = F[(F.fold == fold) & (F.part == "test")]
            if b != "lies":
                F = F[F.condition != "clean"]
            if len(F):
                parts.append(F[["seed", "clip", "condition"]].assign(D=fz.apply(F)[0]))
        df = pd.concat(parts, ignore_index=True)
        if df.duplicated(["seed", "clip", "condition"]).any():
            raise SystemExit(f"{ds} fold {fold} {s}: a (seed, clip, condition) appears twice: stop and paste this")
        wides[s] = df.pivot(index=["seed", "clip"], columns="condition", values="D")
    idx = sorted(set().union(*[set(w.index) for w in wides.values()]))
    cols = sorted(set().union(*[set(w.columns) for w in wides.values()]))
    wides = {s: w.reindex(index=pd.MultiIndex.from_tuples(idx, names=["seed", "clip"]), columns=cols)
             for s, w in wides.items()}
    common = np.logical_and.reduce([w.notna().to_numpy() for w in wides.values()])
    dropped = int(sum((w.notna().to_numpy() & ~common).sum() for w in wides.values()))
    if dropped:
        print(f"  note ({DATASETS[ds]} fold {fold}): {dropped} system-specific entries not present for every system, "
              "left out")
    return {s: w.where(common) for s, w in wides.items()}


# ---------------------------------------------------------------- one dataset
def new_acc():
    return dict(n=0, fa=0, early=0, det=0, w5=0, w10=0, dsum=0.0, att=0.0, hist=np.zeros(MAXD + 1))


def add_outcomes(acc, key, first, tau, att_share):
    A = acc.setdefault(key, new_acc())
    A["n"] += len(first)
    if tau is None:
        A["fa"] += int((first >= 0).sum())
        return
    early = (first >= 0) & (first < tau)
    det = first >= tau
    delay = first - tau + 1
    A["early"] += int(early.sum())
    A["det"] += int(det.sum())
    A["w5"] += int((det & (delay <= 5)).sum())
    A["w10"] += int((det & (delay <= 10)).sum())
    A["dsum"] += float(delay[det].sum())
    A["att"] += float(att_share.sum())
    np.add.at(A["hist"], np.minimum(delay[det], MAXD), 1)
    A["hist"][0] += int((~det).sum())


def run_dataset(P, ds, folds, R):
    CF, unit = P["CF"], P["unit"]
    data = load_all(P, ds, folds)
    lie_ex = data["lies"][0]
    tc = lie_ex[(lie_ex.part == "test") & (lie_ex.condition == "clean")]
    orders = SS.make_orders(ds, tc, R, CF.person_key)
    SYS = CF.systems_for(ds)
    names = list(SYS)
    dkey = zlib.crc32(ds.encode())
    rec = None
    if ds == "d3":                                                                          # check 4
        C = pd.read_parquet(WG_CLIPS, columns=["clip", "person", "file", "start"]).set_index("clip")
        bench = lie_ex[lie_ex.part == "test"].drop_duplicates("clip")
        miss = ~bench["clip"].isin(C.index)
        if miss.any() or (C.loc[bench["clip"], "person"].astype(str).to_numpy() != bench.subject.astype(str).to_numpy()).any():
            raise SystemExit("check 4: WearGait-PD bench clips not found with the same person in "
                             "weargait_v1_clips.parquet: stop and paste this")
        rec = C
        print(f"check 4 (WearGait-PD): all {len(bench)} test clips found with the same person in weargait_v1_clips.parquet")
    order_kinds = ("random", "recording") if rec is not None else ("random",)
    acc, chk, skipped = {}, {}, 0
    for fold in sorted(lie_ex.fold.unique()):
        t0 = time.time()
        wides = fold_wide(P, ds, data, fold, SYS)
        u = str(unit(lie_ex[(lie_ex.fold == fold) & (lie_ex.part == "test")]))
        cols = list(wides[names[0]].columns)
        ci = {c: i for i, c in enumerate(cols)}
        clean_c = ci["clean"]
        scen = {sc: {s: ci[c] for s, c in sens.items()} for sc, sens in scenarios_of(cols).items()}
        scen_names = ["clean"] + list(scen)
        subj_of = tc[tc.fold == fold].drop_duplicates("clip").set_index("clip").subject
        for seed in sorted({k[0] for k in wides[names[0]].index}):
            W = {s: w.loc[seed] for s, w in wides.items()}
            clip_ids = W[names[0]].index.to_numpy()
            Warr = {s: W[s].to_numpy() for s in names}
            has_clean = ~np.isnan(Warr[names[0]][:, clean_c])
            subj = subj_of.reindex(clip_ids).to_numpy()
            for person in sorted(pd.unique(subj[has_clean & pd.notna(subj)]), key=str):
                if person not in orders or len(orders[person][0]) // 2 < N_SETUP:
                    continue
                rows_p = np.nonzero(has_clean & (subj == person))[0]
                cp = clip_ids[rows_p]
                rk = SS.row_ranks(orders[person][0], orders[person][1], cp)
                pk = CF.person_key(person)
                if rec is not None:
                    rkey = rec.loc[cp]
                    rec_order = np.lexsort((cp, rkey.start.to_numpy(), rkey.file.astype(str).to_numpy()))
                groups = {}                                                         # (order, T, nb) -> streams
                for d in range(R):
                    setup = rk[d] < N_SETUP
                    rest = np.nonzero(~setup)[0]
                    th_full = None
                    for kind in order_kinds:
                        if kind == "random":
                            srt = rest[np.argsort(rk[d][rest], kind="stable")]
                        else:
                            pos = np.empty(len(cp), int)
                            pos[rec_order] = np.arange(len(cp))
                            srt = rest[np.argsort(pos[rest], kind="stable")]
                        T = len(srt)
                        if T < 30:
                            skipped += 1
                            continue
                        if th_full is None:
                            th_full = 1 - np.random.default_rng([901, dkey, pk, int(seed), d]).random(T)
                        for sc in scen_names:
                            cols_t = np.full(T, clean_c)
                            tau = None
                            if sc != "clean":
                                g = np.random.default_rng([900, dkey, pk, int(seed), d, zlib.crc32(sc.encode())])
                                tau = int(g.integers(10, T - 19))
                                sens = sorted(scen[sc])
                                cols_t[tau:] = scen[sc][sens[int(g.integers(len(sens)))]]
                            groups.setdefault((kind, T, int(setup.sum())), []).append(
                                (d, sc, tau, rows_p[srt], cols_t, rows_p[setup], th_full))
                for (kind, T, nb), items in groups.items():
                    ROWS = np.stack([it[3] for it in items])
                    COLS = np.stack([it[4] for it in items])
                    BAG = np.stack([it[5] for it in items])
                    TH = np.stack([it[6] for it in items])
                    taus = np.array([-1 if it[2] is None else it[2] for it in items])
                    sc_of = np.array([it[1] for it in items])
                    d_of = np.array([it[0] for it in items])
                    ref = Warr[names[0]][ROWS, COLS]
                    attacked = ~np.isnan(ref) & (COLS != clean_c)
                    post = np.arange(T)[None, :] >= np.where(taus < 0, T, taus)[:, None]
                    att_share = np.where(taus >= 0, (attacked & post).sum(1) / np.maximum(post.sum(1), 1), 0.0)
                    for s in names:
                        Ws = Warr[s]
                        S = Ws[ROWS, COLS]
                        S = np.where(np.isnan(S), Ws[ROWS, clean_c], S)
                        bag = Ws[BAG, clean_c]
                        Pm = online_pvalues(bag, S, TH)
                        fm = martingale_first(Pm)
                        pf = fixed_pvalues(bag, S)
                        for sc in scen_names:
                            k = sc_of == sc
                            if not k.any():
                                continue
                            tau = None if sc == "clean" else taus[k]
                            for a in ALPHAS:
                                add_outcomes(acc, (u, s, "martingale", kind, sc, a), fm[a][k], tau, att_share[k])
                                add_outcomes(acc, (u, s, "per-clip", kind, sc, a), first_true(pf[k] <= a), tau,
                                             att_share[k])
                                if sc == "clean" and kind == "random":                      # check 2 counts
                                    al = (pf[k] <= a).sum(1)
                                    for dd, x in zip(d_of[k], al):
                                        c = chk.setdefault((u, s, a, int(dd)), [0, 0])
                                        c[0] += int(x)
                                        c[1] += T
        print(f"  {DATASETS[ds]} fold {fold} done ({time.time() - t0:.0f} s)")
    del data
    gc.collect()
    if skipped:
        print(f"  note ({DATASETS[ds]}): {skipped} streams shorter than 30 clips left out")
    return acc, chk


def check_item6(P, ds, chk):
    """Per draw: the per-clip clean false-alarm rate must equal item 6's B.1 rate at n_E = 50 (same setup clips)."""
    f = P["RES"] / "iotj_setup_draws.parquet"
    if not f.exists():
        raise SystemExit("check 2: iotj_setup_draws.parquet is missing; re-run scripts/iotj_setup_size.py first: stop")
    ref = pd.read_parquet(f, columns=["part", "dataset", "unit", "name", "n_E", "level", "draw", "fa"])
    ref = ref[(ref.part == "B1") & (ref.dataset == ds) & (ref.n_E == N_SETUP)]
    ref = ref.assign(unit=ref.unit.astype(str), lv=ref.level.round(6)).set_index(["unit", "name", "lv", "draw"]).fa
    worst, k = 0.0, 0
    for (u, s, a, d), (x, n) in chk.items():
        key = (u, s, round(a, 6), d)
        if key not in ref.index:
            raise SystemExit(f"check 2: no item-6 row for {ds} {u} {s} a={a} draw {d}: stop and paste this")
        worst = max(worst, abs(x / n - ref.loc[key]))
        k += 1
    if worst > 1e-12:
        raise SystemExit(f"check 2: per-clip clean false alarms differ from item 6 by {worst:.2e}: stop and paste this")
    print(f"check 2 ({DATASETS[ds]}): per-clip clean false alarms equal item 6 at n_E = 50, draw by draw, in {k} cells "
          f"(largest difference {worst:.1e})")


# ---------------------------------------------------------------- summaries and predictions
def median_from_hist(h):
    """Median delay; undetected (h[0]) counts as infinitely late. inf if half or more are undetected."""
    n = h.sum()
    cum = np.cumsum(np.r_[h[1:], h[0]])
    i = int(np.searchsorted(cum, n / 2))
    return float(i + 1) if i < MAXD else np.inf


def summarise(acc, ds):
    rows, hist = [], []
    for (u, s, meth, kind, sc, a), A in acc.items():
        n = A["n"]
        r = dict(dataset=ds, unit=u, system=s, method=meth, order=kind, scenario=sc, alpha=a, n_streams=n)
        if sc == "clean":
            r.update(false_alarm=A["fa"] / n)
        else:
            r.update(early=A["early"] / n, detected=A["det"] / n, within5=A["w5"] / n, within10=A["w10"] / n,
                     mean_delay=A["dsum"] / A["det"] if A["det"] else np.nan,
                     median_delay=median_from_hist(A["hist"]), attacked_share=A["att"] / n)
            for dly in np.nonzero(A["hist"])[0]:
                hist.append(dict(dataset=ds, unit=u, system=s, method=meth, order=kind, scenario=sc, alpha=a,
                                 delay=int(dly), count=int(A["hist"][dly])))
        rows.append(r)
    return rows, hist


def ds_median(H, ds, system, method, kind, sc, a):
    q = H[(H.dataset == ds) & (H.system == system) & (H.method == method) & (H.order == kind) & (H.scenario == sc)
          & np.isclose(H.alpha, a)]
    mix = np.zeros(MAXD + 1)
    units = q.unit.unique()
    for u in units:
        g = q[q.unit == u]
        h = np.zeros(MAXD + 1)
        h[g.delay.to_numpy()] = g["count"].to_numpy()
        mix += h / h.sum()
    return median_from_hist(mix / max(len(units), 1)) if len(units) else np.nan


def m(S, ds, system, method, kind, sc, a, col):
    q = S[(S.dataset == ds) & (S.system == system) & (S.method == method) & (S.order == kind) & (S.scenario == sc)
          & np.isclose(S.alpha, a)]
    return q[col].mean() if len(q) else np.nan


def report(S, H):
    print("\n=== Item 7: continuous monitoring (mean over units; alpha = 0.05; random order unless stated)")
    for ds in S.dataset.unique():
        print(f"\n{DATASETS[ds]}")
        for kind in S[S.dataset == ds].order.unique():
            print(f"  [{kind} order] clean streams, any false alarm: " + "; ".join(
                f"{s} martingale {100 * m(S, ds, s, 'martingale', kind, 'clean', 0.05, 'false_alarm'):.1f}% / per-clip "
                f"{100 * m(S, ds, s, 'per-clip', kind, 'clean', 0.05, 'false_alarm'):.1f}%"
                for s in S[S.dataset == ds].system.unique()))
        scs = [x for x in S[S.dataset == ds].scenario.unique() if x != "clean"]
        print("  martingale, random order: scenario | " + " | ".join(
            f"{s}: within10 / median" for s in S[S.dataset == ds].system.unique()) + " | attacked share")
        for sc in scs:
            cells = []
            for s in S[S.dataset == ds].system.unique():
                md = ds_median(H, ds, s, "martingale", "random", sc, 0.05)
                cells.append(f"{100 * m(S, ds, s, 'martingale', 'random', sc, 0.05, 'within10'):5.1f}% / "
                             f"{'never' if np.isinf(md) else f'{md:.0f}'}")
            print(f"    {sc:16s} | " + " | ".join(cells)
                  + f" | {100 * m(S, ds, 'REV3', 'martingale', 'random', sc, 0.05, 'attacked_share'):.0f}%")


def predictions(S, H):
    print("\n=== Predictions (amendment 7: M1-M4)")
    dss = list(S.dataset.unique())
    v = {(d, a): m(S, d, "REV3", "martingale", "random", "clean", a, "false_alarm") for d in dss for a in ALPHAS}
    ok = all(x <= a + 0.01 for (d, a), x in v.items())
    print("  M1 random order, REV3 martingale, any false alarm <= alpha + 1 point: "
          + "; ".join(f"{DATASETS[d]} a={a:.2f}: {100 * x:.1f}%" for (d, a), x in v.items()) + f"  -> {'HELD' if ok else 'FAILED'}")
    v = {d: m(S, d, "REV3", "per-clip", "random", "clean", 0.05, "false_alarm") for d in dss}
    print("  M2 per-clip baseline at alpha 0.05, any false alarm >= 80%: "
          + ", ".join(f"{DATASETS[d]} {100 * x:.1f}%" for d, x in v.items())
          + f"  -> {'HELD' if all(x >= 0.8 for x in v.values()) else 'FAILED'}")
    med = {d: ds_median(H, d, "REV3", "martingale", "random", "lie", 0.05) for d in dss}
    ok = all(x <= 15 for x in med.values())
    cell = ", ".join(f"{DATASETS[d]} median {x:.0f}" for d, x in med.items())
    if "d3" in dss:
        w = m(S, "d3", "REV3", "martingale", "random", "lie", 0.05, "within10")
        ok &= w >= 0.9
        cell += f"; WearGait-PD within 10 clips {100 * w:.1f}%"
    print(f"  M3 lie streams, REV3 martingale at alpha 0.05: median delay <= 15 everywhere, WearGait-PD >= 90% within 10: "
          f"{cell}  -> {'HELD' if ok else 'FAILED'}")
    if "d3" in dss:
        x = m(S, "d3", "REV3", "martingale", "recording", "clean", 0.05, "false_alarm")
        print(f"  M4 WearGait-PD recording order, REV3 martingale at alpha 0.05, any false alarm > 6%: {100 * x:.1f}%"
              f"  -> {'HELD' if x > 0.06 else 'FAILED'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="d1v2,d2v,d3")
    ap.add_argument("--folds", default=None, help="comma list (code check only)")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    folds = None if args.folds is None else [int(f) for f in args.folds.split(",")]
    pd.set_option("display.width", 220)
    t0 = time.time()
    check_synthetic()
    P = LT.project()
    from cert_fault_score import check_clean
    P["check_clean"] = check_clean
    rows, hist = [], []
    for ds in args.datasets.split(","):
        acc, chk = run_dataset(P, ds, folds, args.draws)
        check_item6(P, ds, chk)
        r, h = summarise(acc, ds)
        rows += r
        hist += h
        print(f"  {DATASETS[ds]} done ({time.time() - t0:.0f} s)")
        gc.collect()
    S, H = pd.DataFrame(rows), pd.DataFrame(hist)
    if folds is not None or args.tag or args.draws != 100:
        print("\nCODE CHECK (subset of folds or draws): not the paper's numbers")
    report(S, H)
    predictions(S, H)
    suf = f"_{args.tag}" if args.tag else ""
    S.to_csv(P["RES"] / f"iotj_monitor_summary{suf}.csv", index=False)
    H.to_parquet(P["RES"] / f"iotj_monitor_streams{suf}.parquet", index=False)
    print(f"\nsaved: results/certificate/iotj_monitor_summary{suf}.csv (commit), iotj_monitor_streams{suf}.parquet "
          f"(git-ignored, rebuilt by this script)   total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
