"""IoTJ amendment 11 (docs/plan_iotj_amend11_2026-12-04.md; POST HOC): does spacing the monitored clips apart remove
item 7's recording-order limit (M4) on WearGait-PD?

Everything is item 7's (scripts/iotj_monitor.py, imported unchanged): scores frozen as in B.1 (REV3, confidence, TMC,
ECML), the item-6 setup shuffles (key 800, R draws, n_E = 50), online smoothed conformal p-values, the composite jumper
martingale (J = 0.01), the per-clip baseline, alpha 0.05 and 0.10. Only the stream changes:
  recording|g<g>       the recording-order stream (file, start, clip) thinned so that, within each recording file,
                       consecutive kept clips start at least g s apart (g x 50 samples at 50 Hz); g = 1 keeps every
                       clip (= item 7's recording order); g in {1, 2, 4, 8}
  random-matched|g<g>  item 7's random-order stream truncated to the thinned stream's length (same person, draw, g):
                       separates "fewer clips" from "less dependent clips"
Scenarios: clean; lie (s_swap, persistent from tau ~ U{10..T-20}; keyed as item 7, plus g for g > 1). Streams shorter
than 30 clips are left out (counted). Theta of the smoothed p-values: item 7's draw for the full stream, first T used.
CHECKS (stop on failure): 1 g = 1 reproduces item 7's stored recording-order results (clean false alarm; lie detected,
within 10, early) for every unit, system, method and alpha (1e-12); 2 every thinned stream keeps the spacing; 3 every
clip found with the same person in weargait_v1_clips.parquet.
Outputs: results/certificate/iotj_monitor_spacing_summary[_<tag>].csv
  python scripts/iotj_monitor_spacing.py --folds 0 --draws 5 --tag f0     code check (check 1 skipped: subset)
  python scripts/iotj_monitor_spacing.py                                  full run
"""
import argparse, gc, sys, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import iotj_monitor as IM
import iotj_ltt as LT
import iotj_setup_size as SS

DS = "d3"
GAPS = (1, 2, 4, 8)                          # seconds
SAMPLES_PER_S = 50                           # WearGait-PD clips: 50 Hz, 2 s long, 1 s step (build_weargait.py)
SCEN = ("clean", "lie")


def thin(stream, files, starts, g):
    """Keep, within each recording file, clips starting >= g s after the last kept clip of that file (stream is
    already in recording order)."""
    if g == 1:
        return stream
    keep, last = [], {}
    for j in stream:
        f, s = files[j], starts[j]
        if f not in last or s - last[f] >= g * SAMPLES_PER_S:
            keep.append(j)
            last[f] = s
    return np.asarray(keep, dtype=int)


def check_spacing(idx, files, starts, g):
    """Check 2: consecutive kept clips of the same file start >= g s apart."""
    if g == 1 or len(idx) < 2:
        return
    f, s = files[idx], starts[idx]
    same = f[1:] == f[:-1]
    if (same & (np.diff(s) < g * SAMPLES_PER_S)).any() or (same & (np.diff(s) < 0)).any():
        raise SystemExit(f"check 2: a thinned stream breaks the {g} s spacing: stop and paste this")


def run(P, folds, R):
    CF, unit = P["CF"], P["unit"]
    IM.BENCHES = ("lies",)                   # this analysis needs the lie bench only (clean and s_swap columns)
    data = IM.load_all(P, DS, folds)
    lie_ex = data["lies"][0]
    tc = lie_ex[(lie_ex.part == "test") & (lie_ex.condition == "clean")]
    orders = SS.make_orders(DS, tc, R, CF.person_key)
    SYS = CF.systems_for(DS)
    names = list(SYS)
    dkey = zlib.crc32(DS.encode())
    C = pd.read_parquet(IM.WG_CLIPS, columns=["clip", "person", "file", "start"]).set_index("clip")       # check 3
    bench = lie_ex[lie_ex.part == "test"].drop_duplicates("clip")
    if (~bench["clip"].isin(C.index)).any() or \
            (C.loc[bench["clip"], "person"].astype(str).to_numpy() != bench.subject.astype(str).to_numpy()).any():
        raise SystemExit("check 3: WearGait-PD bench clips not found with the same person: stop and paste this")
    print(f"check 3 (WearGait-PD): all {len(bench)} test clips found with the same person in weargait_v1_clips.parquet")
    acc, lens, skipped, nchk = {}, {}, {}, 0
    for fold in sorted(lie_ex.fold.unique()):
        t0 = time.time()
        wides = IM.fold_wide(P, DS, data, fold, SYS)
        u = str(unit(lie_ex[(lie_ex.fold == fold) & (lie_ex.part == "test")]))
        cols = list(wides[names[0]].columns)
        ci = {c: i for i, c in enumerate(cols)}
        clean_c = ci["clean"]
        scen = {sc: {s: ci[c] for s, c in sens.items()} for sc, sens in IM.scenarios_of(cols).items() if sc == "lie"}
        subj_of = tc[tc.fold == fold].drop_duplicates("clip").set_index("clip").subject
        for seed in sorted({k[0] for k in wides[names[0]].index}):
            W = {s: w.loc[seed] for s, w in wides.items()}
            clip_ids = W[names[0]].index.to_numpy()
            Warr = {s: W[s].to_numpy() for s in names}
            has_clean = ~np.isnan(Warr[names[0]][:, clean_c])
            subj = subj_of.reindex(clip_ids).to_numpy()
            for person in sorted(pd.unique(subj[has_clean & pd.notna(subj)]), key=str):
                if person not in orders or len(orders[person][0]) // 2 < IM.N_SETUP:
                    continue
                rows_p = np.nonzero(has_clean & (subj == person))[0]
                cp = clip_ids[rows_p]
                rk = SS.row_ranks(orders[person][0], orders[person][1], cp)
                pk = CF.person_key(person)
                rkey = C.loc[cp]
                files, starts = rkey.file.astype(str).to_numpy(), rkey.start.to_numpy()
                rec_order = np.lexsort((cp, starts, files))
                pos = np.empty(len(cp), int)
                pos[rec_order] = np.arange(len(cp))
                groups = {}
                for d in range(R):
                    setup = rk[d] < IM.N_SETUP
                    rest = np.nonzero(~setup)[0]
                    rec = rest[np.argsort(pos[rest], kind="stable")]
                    rnd = rest[np.argsort(rk[d][rest], kind="stable")]
                    if len(rec) < 30:                                     # as item 7 (it skipped these too)
                        skipped[("all", 1)] = skipped.get(("all", 1), 0) + 1
                        continue
                    th_full = 1 - np.random.default_rng([901, dkey, pk, int(seed), d]).random(len(rec))
                    for g in GAPS:
                        srt = thin(rec, files, starts, g)
                        check_spacing(srt, files, starts, g)
                        nchk += 1
                        T = len(srt)
                        variants = [("recording", srt)] + ([("random-matched", rnd[:T])] if g > 1 else [])
                        for kind, s_idx in variants:
                            if T < 30:
                                skipped[(kind, g)] = skipped.get((kind, g), 0) + 1
                                continue
                            lens.setdefault((kind, g), []).append(T)
                            for sc in SCEN:
                                cols_t = np.full(T, clean_c)
                                tau = None
                                if sc != "clean":
                                    key = [900, dkey, pk, int(seed), d, zlib.crc32(sc.encode())] + ([] if g == 1 else [g])
                                    gen = np.random.default_rng(key)
                                    tau = int(gen.integers(10, T - 19))
                                    sens = sorted(scen[sc])
                                    cols_t[tau:] = scen[sc][sens[int(gen.integers(len(sens)))]]
                                groups.setdefault((f"{kind}|g{g}", int(setup.sum())), []).append(
                                    (d, sc, tau, rows_p[s_idx], cols_t, rows_p[setup], th_full[:T]))
                for (kind, nb), items in groups.items():
                    # streams of different lengths, padded to the longest: a padded step comes after the stream's
                    # end, and neither the p-values nor the capital at time t look at later steps, so hits at or
                    # after a stream's own length are simply discarded (exact, not an approximation)
                    Ts = np.array([len(it[3]) for it in items])
                    Tm = int(Ts.max())
                    pad = lambda a, v: np.concatenate([a, np.full(Tm - len(a), v, dtype=a.dtype)])
                    ROWS = np.stack([pad(it[3], it[3][-1]) for it in items])
                    COLS = np.stack([pad(it[4], clean_c) for it in items])
                    BAG = np.stack([it[5] for it in items])
                    TH = np.stack([pad(it[6], 1.0) for it in items])
                    taus = np.array([-1 if it[2] is None else it[2] for it in items])
                    sc_of = np.array([it[1] for it in items])
                    t_idx = np.arange(Tm)[None, :]
                    inside = t_idx < Ts[:, None]
                    ref = Warr[names[0]][ROWS, COLS]
                    attacked = ~np.isnan(ref) & (COLS != clean_c) & inside
                    post = (t_idx >= np.where(taus < 0, Tm, taus)[:, None]) & inside
                    att_share = np.where(taus >= 0, (attacked & post).sum(1) / np.maximum(post.sum(1), 1), 0.0)
                    for s in names:
                        Ws = Warr[s]
                        S = Ws[ROWS, COLS]
                        S = np.where(np.isnan(S), Ws[ROWS, clean_c], S)
                        bag = Ws[BAG, clean_c]
                        fm = IM.martingale_first(IM.online_pvalues(bag, S, TH))
                        fm = {a: np.where(f < Ts, f, -1) for a, f in fm.items()}
                        pf = IM.fixed_pvalues(bag, S)
                        for sc in SCEN:
                            k = sc_of == sc
                            if not k.any():
                                continue
                            tau = None if sc == "clean" else taus[k]
                            for a in IM.ALPHAS:
                                IM.add_outcomes(acc, (u, s, "martingale", kind, sc, a), fm[a][k], tau, att_share[k])
                                IM.add_outcomes(acc, (u, s, "per-clip", kind, sc, a),
                                                IM.first_true((pf[k] <= a) & inside[k]), tau, att_share[k])
        print(f"  WearGait-PD fold {fold} done ({time.time() - t0:.0f} s)")
    print(f"check 2: spacing held in all {nchk} thinned streams")
    del data
    gc.collect()
    return acc, lens, skipped


def check_item7(S, RES):
    """Check 1: g = 1 equals item 7's stored recording-order results."""
    ref = pd.read_csv(RES / "iotj_monitor_summary.csv")
    ref = ref[(ref.dataset == DS) & (ref.order == "recording") & ref.scenario.isin(SCEN)]
    ref = ref.assign(unit=ref.unit.astype(str))
    got = S[S.order == "recording|g1"]
    k = ["unit", "system", "method", "scenario", "alpha"]
    m = got.merge(ref, on=k, suffixes=("", "_ref"), how="left", validate="one_to_one")
    cols = ["false_alarm", "detected", "within10", "early", "n_streams"]
    worst = 0.0
    for c in cols:
        x, y = m[c].to_numpy(float), m[f"{c}_ref"].to_numpy(float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            raise SystemExit(f"check 1: {c} present in one file and not the other: stop and paste this")
        if (~np.isnan(x)).any():
            worst = max(worst, float(np.nanmax(np.abs(x - y))))
    if len(m) != len(ref) or worst > 1e-12:
        raise SystemExit(f"check 1: g = 1 differs from item 7's stored recording-order results by {worst:.2e} "
                         f"({len(m)} vs {len(ref)} rows): stop and paste this")
    print(f"check 1: g = 1 reproduces item 7's stored recording-order results in {len(m)} cells "
          f"(largest difference {worst:.1e})")


def report(S, H, lens, skipped):
    print("\n=== Amendment 11 (post hoc): WearGait-PD, clips spaced apart; martingale, mean over folds")
    for system in ("REV3", "confidence", "TMC_W", "ECML_W"):
        print(f"\n  {system}")
        print(f"    {'stream':22s} {'mean T':>6s} {'FA a=.05':>8s} {'FA a=.10':>8s} {'lie det<=10':>11s} "
              f"{'median delay':>12s} {'early FA':>8s}")
        for g in GAPS:
            for kind in ("recording", "random-matched"):
                o = f"{kind}|g{g}"
                if (kind, g) not in lens:
                    continue
                fa5 = IM.m(S, DS, system, "martingale", o, "clean", 0.05, "false_alarm")
                fa10 = IM.m(S, DS, system, "martingale", o, "clean", 0.10, "false_alarm")
                w10 = IM.m(S, DS, system, "martingale", o, "lie", 0.05, "within10")
                early = IM.m(S, DS, system, "martingale", o, "lie", 0.05, "early")
                med = IM.ds_median(H, DS, system, "martingale", o, "lie", 0.05)
                print(f"    {o:22s} {np.mean(lens[(kind, g)]):6.1f} {100 * fa5:7.1f}% {100 * fa10:7.1f}% "
                      f"{100 * w10:10.1f}% {med:12.1f} {100 * early:7.1f}%")
    if skipped:
        print("\n  streams shorter than 30 clips, left out: " + ", ".join(f"{k}|g{g}: {v}" for (k, g), v in sorted(skipped.items())))


def verdicts(S):
    print("\n=== Expectations and decision rule (amendment 11, written before any result; post hoc analysis)")
    f = lambda o, a=0.05: IM.m(S, DS, "REV3", "martingale", o, "clean", a, "false_alarm")
    g1, g2 = f("recording|g1"), f("recording|g2")
    print(f"  S1 REV3 recording order, false alarms lower at g = 2 than at g = 1: {100 * g2:.1f}% vs {100 * g1:.1f}%  -> "
          f"{'HELD' if g2 < g1 else 'FAILED'}")
    ctrl = {g: f(f"random-matched|g{g}") for g in GAPS[1:]}
    ok = all(v <= 0.06 for v in ctrl.values())
    print("  S2 REV3 random order, length-matched, false alarms <= 6% at every g: "
          + ", ".join(f"g={g}: {100 * v:.1f}%" for g, v in ctrl.items()) + f"  -> {'HELD' if ok else 'FAILED'}")
    rec = {g: f(f"recording|g{g}") for g in GAPS[1:]}
    rule = next((g for g in GAPS[1:] if rec[g] <= 0.06), None)
    print("  DECISION RULE (smallest g with REV3 recording-order false alarms <= 6%): "
          + ", ".join(f"g={g}: {100 * v:.1f}%" for g, v in rec.items())
          + (f"  -> guideline: space monitored clips >= {rule} s apart" if rule else
             "  -> no spacing reaches 6%: the limit stays; spacing removes part of it"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=None, help="comma list (code check only)")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    folds = None if args.folds is None else [int(f) for f in args.folds.split(",")]
    pd.set_option("display.width", 220)
    t0 = time.time()
    P = LT.project()
    from cert_fault_score import check_clean
    P["check_clean"] = check_clean
    acc, lens, skipped = run(P, folds, args.draws)
    rows, hist = IM.summarise(acc, DS)
    S, H = pd.DataFrame(rows), pd.DataFrame(hist)
    subset = folds is not None or args.draws != 100
    if subset:
        print("\nCODE CHECK (subset of folds or draws): check 1 skipped; not the paper's numbers")
    else:
        check_item7(S, P["RES"])
    report(S, H, lens, skipped)
    verdicts(S)
    suf = f"_{args.tag}" if args.tag else ""
    S.to_csv(P["RES"] / f"iotj_monitor_spacing_summary{suf}.csv", index=False)
    print(f"\nsaved: results/certificate/iotj_monitor_spacing_summary{suf}.csv   total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
