"""IoTJ addition item 6 (docs/plan_iotj_amend6_2026-12-03.md): how many guided setup clips a new user needs.

For each person, R shuffles of the person's clips, keyed on (800, dataset, person, draw), from the B.1 lie bench's
clean test clips (REV3 frame). The setup set of size n_E is the first n_E clips of a shuffle, so sets are nested
across sizes and are the SAME for B.1, B.2, B.3, every system and every seed. A size is used for a person only when
n_E <= half of that person's clips; it is reported for a dataset only when >= 80% of its people qualify.
  B.1  conformal alarm (iotj_conformal, "enroll"): REV3, confidence, TMC, ECML frozen as in B.1; calibration = the
       setup clips' clean scores (same seed); test = the person's lie-bench rows of non-setup clips (clean, s_swap)
  B.2  naming (iotj_naming pair scores): Holm (planned) and unadjusted (amendment 4, POST HOC, labelled)
  B.3  LTT (iotj_ltt, revision 1): versions per (person, seed, draw) keyed on (801, ...), amendment 5's mix;
       calibration = setup clips, test = the other clips
CHECKS (stop on failure):
  1. reproduction: with the stored analyses' own setup draws this code gives exactly the stored enroll numbers of
     iotj_conformal_rates.csv (lies: clean, s_swap), iotj_naming_rates[_unadj].csv (lies) and iotj_ltt_per_unit.csv
  2. floors (amendment 6, section 2): computed floors equal the plan's; below them nothing alarms, nothing is named,
     LTT answers nothing
  3. setup and test clips disjoint in every draw (sets nested by construction); one version per clip in B.3
Outputs (results/certificate/): iotj_setup_summary[_<tag>].csv (commit), iotj_setup_draws[_<tag>].parquet (ignored)
  python scripts/iotj_setup_size.py --folds 0 --draws 5 --tag f0     smoke run (code check)
  python scripts/iotj_setup_size.py                                  full run
"""
import argparse, gc, sys, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import iotj_ltt as LT                      # no project imports at module level

DATASETS = LT.DATASETS
SIZES = (10, 20, 30, 40, 50, 75, 100, 150, 200)
ALPHAS = (0.05, 0.10, 0.20)
EPS = LT.EPS
RULES = ("holm", "unadjusted")
REPORT_SHARE = 0.80
BIG = 10 ** 9
PLAN_FLOORS = {"alarm": {0.05: 19, 0.10: 9, 0.20: 4}, "holm": {0.05: 59, 0.10: 29, 0.20: 14},
               "ltt": {0.05: 45, 0.10: 22, 0.15: 15}}
STORED_LTT_DRAWS = 100                     # iotj_ltt.py full run


# ---------------------------------------------------------------- floors and setup draws (no project imports)
def floors():
    f = {"alarm": {a: next(n for n in range(1, 10 ** 4) if 1 / (n + 1) <= a) for a in ALPHAS},
         "holm": {a: next(n for n in range(1, 10 ** 4) if 1 / (n + 1) <= a / 3) for a in ALPHAS},
         "ltt": {e: next(n for n in range(1, 10 ** 4) if LT.hb_table(n, e)[0] <= LT.DELTA) for e in EPS}}
    return f


def check_floors():
    f = floors()
    if f != PLAN_FLOORS:
        raise SystemExit(f"check 2: computed floors {f} differ from the plan's {PLAN_FLOORS}: stop and paste this")
    print("check 2a: floors equal the plan's (alarm 19/9/4, Holm 59/29/14, LTT 45/22/15)")
    return f


def make_orders(ds, tc, R, person_key):
    """{person: (sorted clips, ranks (R, n_clips))}: ranks[d, j] = place of clip j in shuffle d."""
    dkey = zlib.crc32(ds.encode())
    out = {}
    for person, g in tc.groupby("subject"):
        clips = np.sort(g["clip"].unique())
        ranks = np.empty((R, len(clips)), int)
        for d in range(R):
            order = np.random.default_rng([800, dkey, person_key(person), d]).permutation(len(clips))
            ranks[d, order] = np.arange(len(clips))
        out[person] = (clips, ranks)
    return out


def row_ranks(clips, ranks, row_clips):
    """(R, rows) rank of each row's clip in each shuffle; clips outside the person's list get BIG (always test)."""
    pos = np.minimum(np.searchsorted(clips, row_clips), len(clips) - 1)
    hit = clips[pos] == row_clips
    out = np.full((ranks.shape[0], len(row_clips)), BIG)
    out[:, hit] = ranks[:, pos[hit]]
    return out


def sizes_for(n_clips):
    return [i for i, n in enumerate(SIZES) if n <= n_clips // 2]


# ---------------------------------------------------------------- B.1 conformal alarm
def b1(P, ds, folds, R):
    CF, MS, unit = P["CF"], P["MS"], P["unit"]
    MS.journal_files(ds)
    ex, ev = CF.load_bench(ds, "lies")
    if folds is not None:
        ex, ev = ex[ex.fold.isin(folds)], ev[ev.fold.isin(folds)]
    SYS = CF.systems_for(ds)
    orders = make_orders(ds, ex[(ex.part == "test") & (ex.condition == "clean")], R, CF.person_key)
    nS, nA, al_v = len(SIZES), len(ALPHAS), np.array(ALPHAS)
    acc, stored, worst, n_chk3 = {}, {}, {}, 0
    for fold in sorted(ex.fold.unique()):
        for s, (which, feats) in SYS.items():
            L = CF.pick(ex if which == "ex" else ev, which)
            L = L[L.fold == fold]
            va, te = L[L.part == "val"], L[L.part == "test"]
            D = P["Frozen"](va, ds, feats, None, None, 1).apply(te)[0]
            u = str(unit(te))
            cond = te.condition
            grp = np.full(len(te), -1)
            grp[(cond == "clean").to_numpy()] = 0
            grp[(cond.str.startswith("s_swap:") | (cond == "s_swap")).to_numpy()] = 1
            subj, seed, clip = te.subject.to_numpy(), te.seed.to_numpy(), te["clip"].to_numpy()
            enrolled = CF.enrollment(te[grp == 0])
            A = acc.setdefault((u, s), dict(al=np.zeros((2, nS, nA, R)), n=np.zeros((2, nS, R))))
            S = stored.setdefault((u, s), dict(al=np.zeros((2, nA)), n=np.zeros(2)))
            for person in pd.unique(subj[grp == 0]):
                pm = subj == person
                en = np.array(sorted(enrolled.get(person, set())), dtype=clip.dtype)
                W = worst.setdefault((person, s), dict(al=np.zeros((nS, nA)), n=np.zeros(nS)))
                clips, ranks = orders.get(person, (None, None))
                for sd in np.unique(seed[pm]):
                    m = pm & (seed == sd) & (grp >= 0)
                    Dm, gm, cm = D[m], grp[m], clip[m]
                    # stored analysis' own enrollment (check 1)
                    ine = np.isin(cm, en)
                    cal = np.sort(Dm[(gm == 0) & ine])
                    if len(cal):
                        al = CF.pvals(cal, Dm[~ine])[:, None] <= al_v
                        gt = gm[~ine]
                        for g in (0, 1):
                            S["al"][g] += al[gt == g].sum(0)
                            S["n"][g] += (gt == g).sum()
                    if clips is None:
                        continue
                    rk = row_ranks(clips, ranks, cm)
                    for d in range(R):
                        for i in sizes_for(len(clips)):
                            setup = rk[d] < SIZES[i]
                            cal = np.sort(Dm[(gm == 0) & setup])
                            if not len(cal):
                                continue
                            if d == 0 and np.intersect1d(cm[setup], cm[~setup]).size:              # check 3
                                raise SystemExit("check 3: a setup clip is also a test clip: stop and paste this")
                            n_chk3 += d == 0
                            al = CF.pvals(cal, Dm[~setup])[:, None] <= al_v
                            gt = gm[~setup]
                            for g in (0, 1):
                                A["al"][g, i, :, d] += al[gt == g].sum(0)
                                A["n"][g, i, d] += (gt == g).sum()
                            W["al"][i] += al[gt == 0].sum(0)
                            W["n"][i] += (gt == 0).sum()
    del ex, ev
    gc.collect()
    return acc, stored, worst, orders, n_chk3


def check_b1(P, ds, stored):
    ref = pd.read_csv(P["RES"] / "iotj_conformal_rates.csv")
    ref = ref[(ref.dataset == ds) & (ref.calib == "enroll") & (ref.bench == "lies")]
    worst, n = 0.0, 0
    for (u, s), S in stored.items():
        for g, gname in enumerate(("clean", "s_swap")):
            for ai, a in enumerate(ALPHAS):
                r = ref[(ref.unit.astype(str) == u) & (ref.system == s) & (ref.group == gname) & np.isclose(ref.alpha, a)]
                if len(r) != 1:
                    raise SystemExit(f"check 1 (B.1): no stored row for {ds} {u} {s} {gname} a={a}: stop and paste this")
                if int(r.n.iloc[0]) != int(S["n"][g]):
                    raise SystemExit(f"check 1 (B.1): {ds} {u} {s} {gname}: n {int(S['n'][g])} vs stored "
                                     f"{int(r.n.iloc[0])}: stop and paste this")
                worst = max(worst, abs(S["al"][g, ai] / S["n"][g] - r.alarm.iloc[0]))
                n += 1
    if worst > 1e-12:
        raise SystemExit(f"check 1 (B.1): differs from iotj_conformal_rates.csv by {worst:.2e}: stop and paste this")
    print(f"check 1 (B.1, {DATASETS[ds]}): {n} stored enroll rates reproduced exactly (largest difference {worst:.1e})")


# ---------------------------------------------------------------- B.2 naming
def b2(P, ds, folds, R, orders):
    import iotj_naming as IN
    CF, CP, MS, unit = P["CF"], P["CP"], P["MS"], P["unit"]
    MS.journal_files(ds)
    sensors, prs = list(CP.EXP[ds]), IN.pairs(ds)
    lie = IN.load(ds, "lies")
    if folds is not None:
        lie = lie[lie.fold.isin(folds)]
    pcs = {p: IN.pmi_col(lie.columns, *p) for p in prs}
    nS, nA = len(SIZES), len(ALPHAS)
    mk = lambda shape: {k: np.zeros(shape + (len(RULES),)) for k in ("right", "wrong", "none", "named_clean")}
    acc, stored = {}, {}

    def record(Pm, gt, at, T, idx):
        for ai, a in enumerate(ALPHAS):
            for ri, rule in enumerate(RULES):
                Rj = IN.holm(Pm, a) if rule == "holm" else Pm <= a
                named = IN.name_from(Rj, prs, sensors)
                k1, k0 = gt == 1, gt == 0
                T["right"][idx(ai) + (ri,)] += np.sum(named[k1] == at[k1])
                T["wrong"][idx(ai) + (ri,)] += np.sum((named[k1] != "") & (named[k1] != at[k1]))
                T["none"][idx(ai) + (ri,)] += np.sum(named[k1] == "")
                T["named_clean"][idx(ai) + (ri,)] += np.sum(named[k0] != "")

    for fold in sorted(lie.fold.unique()):
        g_ = lie[lie.fold == fold]
        va, te = g_[g_.part == "val"], g_[g_.part == "test"]
        sc = {p: IN.PairScore(va, *p, pcs[p]) for p in prs}
        Sc = np.column_stack([sc[p](te) for p in prs])
        cond = te.condition
        grp = np.full(len(te), -1)
        grp[(cond == "clean").to_numpy()] = 0
        grp[cond.str.startswith("s_swap:").to_numpy()] = 1
        att = te.attacked.to_numpy().astype(str)
        if not np.isin(att[grp == 1], sensors).all():
            raise SystemExit(f"{ds}: an s_swap row names no single sensor: stop and paste this")
        subj, seed, clip = te.subject.to_numpy(), te.seed.to_numpy(), te["clip"].to_numpy()
        enrolled = CF.enrollment(te[grp == 0])
        u = str(unit(te))
        A = acc.setdefault(u, dict(mk((nS, nA, R)), n1=np.zeros((nS, R)), n0=np.zeros((nS, R))))
        S = stored.setdefault(u, dict(mk((nA,)), n1=np.zeros(1), n0=np.zeros(1)))
        for person in pd.unique(subj[grp == 0]):
            pm = subj == person
            en = np.array(sorted(enrolled.get(person, set())), dtype=clip.dtype)
            clips, ranks = orders.get(person, (None, None))
            for sd in np.unique(seed[pm]):
                m = pm & (seed == sd) & (grp >= 0)
                Sm, gm, cm, am = Sc[m], grp[m], clip[m], att[m]
                ine = np.isin(cm, en)
                cals = [np.sort(Sm[(gm == 0) & ine, k]) for k in range(len(prs))]
                if all(len(c) for c in cals):
                    t = ~ine
                    Pm = np.column_stack([CF.pvals(cals[k], Sm[t, k]) for k in range(len(prs))])
                    record(Pm, gm[t], am[t], S, lambda ai: (ai,))
                    S["n1"][0] += (gm[t] == 1).sum()
                    S["n0"][0] += (gm[t] == 0).sum()
                if clips is None:
                    continue
                rk = row_ranks(clips, ranks, cm)
                for d in range(R):
                    for i in sizes_for(len(clips)):
                        setup = rk[d] < SIZES[i]
                        cals = [np.sort(Sm[(gm == 0) & setup, k]) for k in range(len(prs))]
                        if not all(len(c) for c in cals):
                            continue
                        t = ~setup
                        Pm = np.column_stack([CF.pvals(cals[k], Sm[t, k]) for k in range(len(prs))])
                        record(Pm, gm[t], am[t], A, lambda ai: (i, ai, d))
                        A["n1"][i, d] += (gm[t] == 1).sum()
                        A["n0"][i, d] += (gm[t] == 0).sum()
    del lie
    gc.collect()
    return acc, stored


def check_b2(P, ds, stored):
    worst, n = 0.0, 0
    for ri, (rule, f) in enumerate(zip(RULES, ("iotj_naming_rates.csv", "iotj_naming_rates_unadj.csv"))):
        ref = pd.read_csv(P["RES"] / f)
        ref = ref[(ref.dataset == ds) & (ref.calib == "enroll") & (ref.bench == "lies")]
        for u, S in stored.items():
            for ai, a in enumerate(ALPHAS):
                q = ref[(ref.unit.astype(str) == u) & np.isclose(ref.alpha, a)]
                lie, cl = q[q.group == "s_swap"], q[q.group == "clean"]
                if len(lie) != 1 or len(cl) != 1:
                    raise SystemExit(f"check 1 (B.2): stored rows missing for {ds} {u} a={a} {rule}: stop and paste this")
                if int(lie.n.iloc[0]) != int(S["n1"][0]) or int(cl.n.iloc[0]) != int(S["n0"][0]):
                    raise SystemExit(f"check 1 (B.2): {ds} {u} {rule}: row counts differ from {f}: stop and paste this")
                for k in ("right", "wrong", "none"):
                    worst = max(worst, abs(S[k][ai, ri] / S["n1"][0] - lie[k].iloc[0]))
                worst = max(worst, abs(S["named_clean"][ai, ri] / S["n0"][0] - cl.any_named.iloc[0]))
                n += 1
    if worst > 1e-12:
        raise SystemExit(f"check 1 (B.2): differs from the stored naming rates by {worst:.2e}: stop and paste this")
    print(f"check 1 (B.2, {DATASETS[ds]}): {n} stored enroll cells (Holm and unadjusted) reproduced exactly "
          f"(largest difference {worst:.1e})")


# ---------------------------------------------------------------- B.3 LTT
def b3_fold_tables(P, ds, systems, fold):
    """Exactly iotj_ltt.run_dataset's preparation of one fold (K, A, W, grids)."""
    KEYS = LT.KEYS
    frames = {s: L[L.fold == fold] for s, (L, *_) in systems.items()}
    idx = None
    for s, F in frames.items():
        i = pd.MultiIndex.from_frame(F[KEYS])
        idx = i if idx is None else idx.intersection(i)
    K = idx.to_frame(index=False)
    fam = K.condition.str.split(":").str[0]
    if sorted(set(fam) - set(LT.CATS)):
        raise SystemExit(f"{ds}: lie bench conditions outside the mix: stop and paste this")
    K["cat"] = fam.map({c: i for i, c in enumerate(LT.CATS)}).to_numpy()
    A, W, grids = {}, {}, {}
    for s, (L, feats, rules, drop) in systems.items():
        F = frames[s]
        fz = P["Frozen"](F[F.part == "val"], ds, feats, rules, drop, 1)
        _, _, final, a = fz.apply(F)
        pos = pd.MultiIndex.from_frame(F[KEYS]).get_indexer(idx)
        if (pos < 0).any():
            raise SystemExit(f"{ds} fold {fold} {s}: alignment failed: stop and paste this")
        A[s], W[s] = a[pos], (final != F.y.to_numpy())[pos]
        grids[s] = np.r_[-np.inf, np.quantile(a[(F.part == "val").to_numpy()], np.linspace(0.005, 1, 200)), np.inf]
        if s == "REV3":
            K["subject"] = F.subject.to_numpy()[pos]
    u = str(P["unit"](frames["REV3"][frames["REV3"].part == "test"]))
    return K, A, W, grids, u


def ltt_stream(a, w, g, cal, te, out_risk, out_valid, out_ans, at):
    counts = np.searchsorted(np.sort(a[cal][w[cal]]), g, side="left")
    aa, wt = a[te], w[te]
    for ei, eps in enumerate(EPS):
        i, _ = LT.fixed_sequence(LT.hb_table(len(cal), eps)[counts])
        ans = aa < g[i]
        r = float(np.mean(ans & wt))
        out_risk[at + (ei,)] += r
        out_valid[at + (ei,)] += r <= eps + 1e-12
        out_ans[at + (ei,)] += float(ans.mean())


def b3(P, ds, folds, R, orders):
    lie, systems = LT.load(P, ds, folds)
    names = list(systems)
    dkey = zlib.crc32(ds.encode())
    nY, nS, nE = len(names), len(SIZES), len(EPS)
    acc, stored = {}, {}
    for fold in sorted(lie.fold.unique()):
        K, A, W, grids, u = b3_fold_tables(P, ds, systems, fold)
        clip_of = K["clip"].to_numpy()
        T = acc.setdefault(u, dict(risk=np.zeros((nY, nS, R, nE)), valid=np.zeros((nY, nS, R, nE)),
                                   ans=np.zeros((nY, nS, R, nE)), n=np.zeros((nS, R)), ncal=np.zeros((nS, R))))
        S = stored.setdefault(u, dict(risk=np.zeros((nY, 2, nE)), valid=np.zeros((nY, 2, nE)),
                                      ans=np.zeros((nY, 2, nE)), n=np.zeros(2), ncal=np.zeros(2)))
        for seed in sorted(K.seed.unique()):
            tm = ((K.seed == seed) & (K.part == "test")).to_numpy()
            for person in sorted(pd.unique(K.subject[tm]), key=str):
                st = LT.build(K[tm & (K.subject == person).to_numpy()])
                nclip, pk = len(st[0]), P["CF"].person_key(person)
                # stored analysis' own draws (check 1): iotj_ltt keying, enroll_n50 and enroll_half
                for d in range(STORED_LTT_DRAWS):
                    rng = np.random.default_rng([700, dkey, pk, int(seed), d])
                    v, _ = LT.draw_versions(st, rng)
                    perm = rng.permutation(nclip)
                    for c, n in enumerate((min(LT.N_ENROLL, nclip // 2), nclip // 2)):
                        if n == 0:
                            continue
                        S["n"][c] += 1
                        S["ncal"][c] += n
                        for y, s in enumerate(names):
                            ltt_stream(A[s], W[s], grids[s], v[perm[:n]], v[perm[n:]], S["risk"], S["valid"],
                                       S["ans"], (y, c))
                # sweep
                if person not in orders:
                    continue
                clips, ranks = orders[person]
                rk = row_ranks(clips, ranks, st[0])
                for d in range(R):
                    v, _ = LT.draw_versions(st, np.random.default_rng([801, dkey, pk, int(seed), d]))
                    for i in sizes_for(len(clips)):
                        setup = rk[d] < SIZES[i]
                        cal, te = v[setup], v[~setup]
                        if not len(cal) or not len(te):
                            continue
                        if d == 0 and (np.intersect1d(clip_of[cal], clip_of[te]).size or
                                       len(np.unique(clip_of[cal])) != len(cal)):                    # check 3
                            raise SystemExit("check 3 (B.3): setup and test share a clip: stop and paste this")
                        T["n"][i, d] += 1
                        T["ncal"][i, d] += len(cal)
                        for y, s in enumerate(names):
                            ltt_stream(A[s], W[s], grids[s], cal, te, T["risk"], T["valid"], T["ans"], (y, i, d))
        print(f"  B.3 {DATASETS[ds]} fold {fold} done")
    del lie, systems
    gc.collect()
    return acc, stored, names


def check_b3(P, ds, stored, names):
    ref = pd.read_csv(P["RES"] / "iotj_ltt_per_unit.csv")
    ref = ref[ref.dataset == ds]
    worst, n = 0.0, 0
    for u, S in stored.items():
        for c, calib in enumerate(("enroll_n50", "enroll_half")):
            for y, s in enumerate(names):
                for ei, eps in enumerate(EPS):
                    r = ref[(ref.unit.astype(str) == u) & (ref.system == s) & (ref.calib == calib) & np.isclose(ref.eps, eps)]
                    if len(r) != 1 or int(r.n_draws.iloc[0]) != int(S["n"][c]):
                        raise SystemExit(f"check 1 (B.3): {ds} {u} {s} {calib} eps={eps}: stored row missing or a "
                                         f"different number of draws: stop and paste this")
                    for k, col in (("risk", "risk"), ("valid", "valid"), ("ans", "answered")):
                        worst = max(worst, abs(S[k][y, c, ei] / S["n"][c] - r[col].iloc[0]))
                    worst = max(worst, abs(S["ncal"][c] / S["n"][c] - r.n_cal.iloc[0]))
                    n += 1
    if worst > 1e-9:
        raise SystemExit(f"check 1 (B.3): differs from iotj_ltt_per_unit.csv by {worst:.2e}: stop and paste this")
    print(f"check 1 (B.3, {DATASETS[ds]}): {n} stored enroll cells reproduced (largest difference {worst:.1e})")


# ---------------------------------------------------------------- tables
def long_rows(ds, a1, a2, a3, names3, R):
    rows = []
    for (u, s), A in a1.items():
        for i, n_e in enumerate(SIZES):
            for d in range(R):
                n0, n1 = A["n"][0, i, d], A["n"][1, i, d]
                if n0 == 0:
                    continue
                for ai, a in enumerate(ALPHAS):
                    rows.append(dict(part="B1", dataset=ds, unit=u, name=s, n_E=n_e, level=a, draw=d,
                                     fa=A["al"][0, i, ai, d] / n0, det=A["al"][1, i, ai, d] / n1 if n1 else np.nan,
                                     n_clean=n0, n_lie=n1))
    for u, A in a2.items():
        for i, n_e in enumerate(SIZES):
            for d in range(R):
                n0, n1 = A["n0"][i, d], A["n1"][i, d]
                if n0 == 0 or n1 == 0:
                    continue
                for ai, a in enumerate(ALPHAS):
                    for ri, rule in enumerate(RULES):
                        rows.append(dict(part="B2", dataset=ds, unit=u, name=rule, n_E=n_e, level=a, draw=d,
                                         right=A["right"][i, ai, d, ri] / n1, wrong=A["wrong"][i, ai, d, ri] / n1,
                                         none=A["none"][i, ai, d, ri] / n1, any_named=A["named_clean"][i, ai, d, ri] / n0,
                                         n_clean=n0, n_lie=n1))
    for u, A in a3.items():
        for i, n_e in enumerate(SIZES):
            for d in range(R):
                ns = A["n"][i, d]
                if ns == 0:
                    continue
                for y, s in enumerate(names3):
                    for ei, eps in enumerate(EPS):
                        rows.append(dict(part="B3", dataset=ds, unit=u, name=s, n_E=n_e, level=eps, draw=d,
                                         risk=A["risk"][y, i, d, ei] / ns, valid=A["valid"][y, i, d, ei] / ns,
                                         answered=A["ans"][y, i, d, ei] / ns, n_cal=A["ncal"][i, d] / ns, n_streams=ns))
    return rows


def check_floor_cells(Dr, fl):
    bad = []
    q = Dr[Dr.part == "B1"]
    for a, n0 in fl["alarm"].items():
        k = q[np.isclose(q.level, a) & (q.n_E < n0)]
        if (k.fa > 0).any() or (k.det > 0).any():
            bad.append(f"B.1 alarm below {n0} clips at alpha {a}")
    q = Dr[Dr.part == "B2"]
    for rule, key in (("unadjusted", "alarm"), ("holm", "holm")):
        for a, n0 in fl[key].items():
            k = q[(q.name == rule) & np.isclose(q.level, a) & (q.n_E < n0)]
            if (k.right > 0).any() or (k.wrong > 0).any() or (k.any_named > 0).any():
                bad.append(f"B.2 {rule} named a sensor below {n0} clips at alpha {a}")
    q = Dr[Dr.part == "B3"]
    for e, n0 in fl["ltt"].items():
        k = q[np.isclose(q.level, e) & (q.n_cal < n0)]
        if (k.answered > 0).any():
            bad.append(f"B.3 answered below {n0} setup clips at eps {e}")
    if bad:
        raise SystemExit("check 2: " + "; ".join(bad) + ": stop and paste this")
    print("check 2b: below every floor nothing alarms, nothing is named and LTT answers nothing")


def summarise(Dr, worst_rows, qual):
    keys = ["part", "dataset", "unit", "name", "n_E", "level"]
    S = Dr.drop(columns="draw").groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    S = S.merge(qual, on=["dataset", "n_E"], how="left")
    if len(worst_rows):
        S = S.merge(worst_rows, on=["part", "dataset", "name", "n_E", "level"], how="left")
    return S


def dsm(S, ds, part, name, n_e, level, col):
    q = S[(S.dataset == ds) & (S.part == part) & (S.name == name) & (S.n_E == n_e) & np.isclose(S.level, level)]
    return q[col].mean() if len(q) else np.nan


def report(S):
    print("\n=== Item 6: guarantees against setup size (mean over units; REV3 for B.1 / B.3; alpha = eps = 0.10)")
    for ds in S.dataset.unique():
        rep = S[(S.dataset == ds) & S.reported]
        print(f"\n{DATASETS[ds]}   (reported sizes: {sorted(rep.n_E.unique())}; share of people qualifying per size: "
              + ", ".join(f"{n}: {100 * v:.0f}%" for n, v in S[S.dataset == ds].groupby('n_E').share_persons.first().items()) + ")")
        print("   n_E | B.1 false alarm  detect | B.2 unadj right  blame | B.2 Holm right  blame | B.3 within-eps  answered  risk")
        for n in sorted(rep.n_E.unique()):
            v = lambda part, name, col, lvl=0.10: 100 * dsm(S, ds, part, name, n, lvl, col)
            print(f"  {n:4d} | {v('B1', 'REV3', 'fa'):13.1f} {v('B1', 'REV3', 'det'):7.1f} | "
                  f"{v('B2', 'unadjusted', 'right'):14.1f} {v('B2', 'unadjusted', 'wrong'):6.1f} | "
                  f"{v('B2', 'holm', 'right'):13.1f} {v('B2', 'holm', 'wrong'):6.1f} | "
                  f"{v('B3', 'REV3', 'valid'):14.1f} {v('B3', 'REV3', 'answered'):9.1f} {v('B3', 'REV3', 'risk'):5.1f}")


def predictions(S):
    print("\n=== Predictions (amendment 6: S1-S4; graded on reported sizes only)")
    R_ = S[S.reported]
    dss = list(R_.dataset.unique())
    ok, cells = True, []
    for ds in dss:
        for n in sorted(R_[R_.dataset == ds].n_E.unique()):
            for a in ALPHAS:
                f = dsm(R_, ds, "B1", "REV3", n, a, "fa")
                if np.isnan(f):
                    continue
                ok &= f <= a + 0.01
                if f > a + 0.01:
                    cells.append(f"{DATASETS[ds]} n={n} a={a:.2f}: {100 * f:.1f}%")
    print("  S1 B.1 REV3 mean clean false alarm <= alpha + 1 point at every reported size: "
          + ("all cells within" if ok else "exceeded at " + "; ".join(cells)) + f"  -> {'HELD' if ok else 'FAILED'}")
    ok, cells = True, []
    for ds in dss:
        d30, d50 = dsm(R_, ds, "B1", "REV3", 30, 0.10, "det"), dsm(R_, ds, "B1", "REV3", 50, 0.10, "det")
        ok &= abs(d50 - d30) <= 0.05
        cells.append(f"{DATASETS[ds]} {100 * d30:.1f} vs {100 * d50:.1f}")
    print("  S2 B.1 REV3 lie detection at alpha 0.10, n_E 30 within 5 points of n_E 50: " + "; ".join(cells)
          + f"  -> {'HELD' if ok else 'FAILED'}")
    ok, cells = True, []
    for ds in dss:
        for n in sorted(R_[R_.dataset == ds].n_E.unique()):
            for a in ALPHAS:
                w = dsm(R_, ds, "B2", "unadjusted", n, a, "wrong")
                if np.isnan(w):
                    continue
                ok &= w <= a + 0.01
                if w > a + 0.01:
                    cells.append(f"{DATASETS[ds]} n={n} a={a:.2f}: {100 * w:.1f}%")
    print("  S3 B.2 unadjusted honest-sensor blame <= alpha + 1 point at every reported size: "
          + ("all cells within" if ok else "exceeded at " + "; ".join(cells)) + f"  -> {'HELD' if ok else 'FAILED'}")
    q = R_[(R_.part == "B3") & (R_.name == "REV3") & np.isclose(R_.level, 0.10)]
    over = q[q.risk > 0.10]
    print(f"  S4 B.3 REV3 eps 0.10, every unit's mean realised risk <= eps at every reported size: worst "
          f"{100 * q.risk.max():.1f}%" + ("" if over.empty else f" ({len(over)} unit-size cells above)")
          + f"  -> {'HELD' if over.empty else 'FAILED'}")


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
    LT.check_feasibility()
    fl = check_floors()
    P = LT.project()
    rows, worst_rows, qual = [], [], []
    for ds in args.datasets.split(","):
        a1, s1, w1, orders, n3 = b1(P, ds, folds, args.draws)
        check_b1(P, ds, s1)
        print(f"  B.1 {DATASETS[ds]} done ({time.time() - t0:.0f} s); check 3: setup and test disjoint in {n3} streams")
        a2, s2 = b2(P, ds, folds, args.draws, orders)
        check_b2(P, ds, s2)
        print(f"  B.2 {DATASETS[ds]} done ({time.time() - t0:.0f} s)")
        a3, s3, names3 = b3(P, ds, folds, args.draws, orders)
        check_b3(P, ds, s3, names3)
        print(f"  B.3 {DATASETS[ds]} done ({time.time() - t0:.0f} s)")
        rows += long_rows(ds, a1, a2, a3, names3, args.draws)
        npers = len(orders)
        for i, n in enumerate(SIZES):
            share = np.mean([n <= len(c) // 2 for c, _ in orders.values()]) if npers else 0.0
            qual.append(dict(dataset=ds, n_E=n, share_persons=share, reported=share >= REPORT_SHARE))
        for (person, s), W in w1.items():
            for i, n in enumerate(SIZES):
                if W["n"][i] > 0:
                    for ai, a in enumerate(ALPHAS):
                        worst_rows.append(dict(part="B1", dataset=ds, name=s, n_E=n, level=a, person=str(person),
                                               fa_person=W["al"][i, ai] / W["n"][i]))
        gc.collect()
    Dr = pd.DataFrame(rows)
    check_floor_cells(Dr, fl)
    W = pd.DataFrame(worst_rows)
    W = W.groupby(["part", "dataset", "name", "n_E", "level"]).fa_person.max().rename("fa_worst_person").reset_index()
    S = summarise(Dr, W, pd.DataFrame(qual))
    if folds is not None or args.tag or args.draws != 100:
        print("\nCODE CHECK (subset of folds or draws): not the paper's numbers")
    report(S)
    predictions(S)
    suf = f"_{args.tag}" if args.tag else ""
    S.to_csv(P["RES"] / f"iotj_setup_summary{suf}.csv", index=False)
    Dr.to_parquet(P["RES"] / f"iotj_setup_draws{suf}.parquet", index=False)
    print(f"\nsaved: results/certificate/iotj_setup_summary{suf}.csv (commit), iotj_setup_draws{suf}.parquet "
          f"(git-ignored, rebuilt by this script)   total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
