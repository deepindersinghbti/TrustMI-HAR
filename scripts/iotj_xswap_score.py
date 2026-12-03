"""IoTJ plan (docs/plan_iotj_2026-12-03.md), Part A.3: score the cross-person bench (--conditions xswap).

  x_swap:<sensor>       another person's recording, DIFFERENT activity   (device sharing / mis-pairing / faking)
  x_swap_same:<sensor>  another person's recording, SAME activity

FROZEN transfer: every certificate is fitted exactly as in the paper (each fold's validation person, stored lie
bench, all seeds; positives s_swap, negatives clean / c_swap_same / h_all) and applied unchanged to the new clips.

CHECKS FIRST (the script stops on any failure):
  1. REV3 lie AUROC, naming and lie-clip accuracy after use / drop (revision 1), and TMC / ECML lie AUROC, recomputed
     here on the stored lie bench, equal the stored mi_<ds>_per_subject.csv to 1e-9.
  2. The clean rows of the new bench equal the clean test rows of the stored lie bench (same fold, seed, clip):
     fused answer, msp, every witness column, s4; evidential answers and u.

Measures per unit (UTD-MHAD / MMAct: test person; WearGait-PD: fold), test part, all vs CLEAN clips only:
  auroc_<k>         REV3, for k in xdiff, xsame (cross-person) and sdiff, ssame (same-person, stored lie bench)
  auroc_<k>_msp     confidence alone; auroc_<k>_<tmc>, _<ecml>: their combined score fitted like ours
  avail_<k>, changed_<k>, wrong_<k>   share of clips with a donor; answer changed vs the clean answer; answer wrong
  naming_xdiff      REV3 names the swapped sensor (rule chosen on validation, as in the paper)
  acc_main_xdiff, acc_policy_xdiff    accuracy on x_swap clips: main model alone; after REV3's use / drop (rev. 1)
Predictions (plan A.6; like for like: both against clean clips only, same units; fixed before any result):
  X1  mean auroc_xdiff >= mean auroc_sdiff on every dataset
  X2  mean auroc_xsame - mean auroc_ssame >= 0.05 on at least 2 of 3 datasets

  python scripts/iotj_xswap_score.py                  full run (xswap files all_s0-1-2)
  python scripts/iotj_xswap_score.py --tag f0_s0      smoke run (code check only; never the paper's numbers)
Writes results/certificate/iotj_xswap_per_unit[_<tag>].csv and iotj_xswap_per_sensor[_<tag>].csv
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cert_policy as CP
import cert_mi_score as MS
from cert_evidential_score import fit_apply, is_lie, name, ev_feats, ci
from cert_score import auroc, fmt, unit

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
REV3, RULES = MS.SYSTEMS[MS.MAIN]
KEYS = MS.KEYS
KINDS = {"xdiff": "x_swap", "xsame": "x_swap_same", "sdiff": "s_swap", "ssame": "c_swap_same"}
RES = MS.RES


def load_x(ds, tag):
    ex = pd.read_parquet(RES / f"experts_{ds}_{tag}_xswap.parquet")
    ex = ex.assign(pred=ex.pred_fused)
    mi = pd.read_parquet(RES / f"mi_{ds}_own_{tag}_xswap.parquet")
    cols = [c for c in mi.columns if c.startswith(("pmi_", "mi_", "s4"))]
    n = len(ex)
    ex = ex.merge(mi[KEYS + cols], on=KEYS, how="inner", validate="one_to_one")
    if len(ex) != n:
        raise SystemExit(f"{ds}: {n - len(ex)} xswap rows have no MI row: stop and paste this")
    ev = pd.read_parquet(RES / f"evidential_{ds}_{tag}_xswap.parquet")
    return ex, ev


def check_clean(lie, x, ev_lie, ev_x, ds):
    """Check 2: the new bench's clean rows equal the stored lie bench's clean test rows."""
    k = ["fold", "seed", "clip"]
    a = lie[(lie.part == "test") & (lie.condition == "clean")]
    b = x[x.condition == "clean"]
    m = b.merge(a, on=k, suffixes=("_x", "_l"), how="left", validate="one_to_one")
    cols = ["pred", "msp", "s4", "exp_js"] + [c for c in x.columns if c.startswith(("exp_support_", "exp_div_"))]
    if m[[f"{c}_l" for c in cols]].isna().any().any():
        raise SystemExit(f"{ds}: clean xswap rows missing from the lie bench: stop and paste this")
    worst = max(float(np.max(np.abs(m[f"{c}_x"].to_numpy(float) - m[f"{c}_l"].to_numpy(float)))) for c in cols)
    ea = ev_lie[(ev_lie.part == "test") & (ev_lie.condition == "clean")]
    eb = ev_x[ev_x.condition == "clean"]
    em = eb.merge(ea, on=k + ["method"], suffixes=("_x", "_l"), how="left", validate="one_to_one")
    worst = max(worst, *(float(np.max(np.abs(em[f"{c}_x"].to_numpy(float) - em[f"{c}_l"].to_numpy(float))))
                         for c in ("pred", "u", "msp")))
    if worst > 1e-9:
        raise SystemExit(f"{ds}: clean rows differ from the stored lie bench by {worst:.2e}: stop and paste this")
    print(f"check 2 ({DATASETS[ds]}): {len(b)} clean xswap rows equal the stored lie bench "
          f"(largest difference {worst:.1e})")


def changed_wrong(te, cond_prefix):
    key = ["fold", "seed", "clip"]
    clean = te[te.condition == "clean"][key + ["pred"]].rename(columns={"pred": "pred_clean"})
    r = te[te.condition.str.startswith(cond_prefix + ":")].merge(clean, on=key, how="left", validate="many_to_one")
    return r, (r.pred != r.pred_clean).to_numpy(), (r.pred != r.y).to_numpy()


def vs_clean(d, score, prefix):
    """AUROC of the swapped rows vs the clean versions of THE SAME clips (same seed and clip id). Paired, so a clip
    that found no donor (e.g. a scene the donor person never recorded) is left out of both groups, not only one.
    (Fixed 3 Dec after the smoke run, before any full-run result: an unpaired version compared the available
    swaps with ALL clean clips and gave MMAct an AUROC below 0.5 by selection alone.)"""
    sw = d.condition.str.startswith(prefix + ":").to_numpy()
    keys = pd.MultiIndex.from_arrays([d["seed"].to_numpy()[sw], d["clip"].to_numpy()[sw]])
    cl = (d.condition == "clean").to_numpy() & pd.MultiIndex.from_arrays([d["seed"].to_numpy(), d["clip"].to_numpy()]).isin(keys)
    k = cl | sw
    return auroc(np.asarray(score)[k], sw[k])


def score_dataset(ds, tag):
    MS.journal_files(ds)
    lie_all = MS.add_mi(CP.load(ds), ds)
    lie = lie_all[lie_all.available]
    x, evx = load_x(ds, tag)
    ev_lie = pd.read_parquet(RES / f"{MS.EVFILE[ds]}.parquet")
    check_clean(lie, x, ev_lie, evx, ds)
    feats = MS.signals(REV3)
    stored = pd.read_csv(RES / f"mi_{ds}_per_subject.csv").query("revision == 1")
    rows, srows, chk, skipped = [], [], 0.0, []
    for fold, g in lie.groupby("fold"):
        xt = x[(x.fold == fold) & x.available]
        if xt.empty:
            if (x.fold == fold).any():                  # the fold ran, but no clip found a donor
                skipped.append(str(unit(g[g.part == "test"])))
            continue
        va, te = g[g.part == "val"], g[g.part == "test"]
        lv = is_lie(va)
        Dv, Dt, Dx = fit_apply(feats(va, ds), lv, feats(te, ds), feats(xt, ds))      # frozen REV3
        u = str(unit(te))
        # naming rule and use / drop threshold: exactly as cert_evidential_score.per_subject, revision 1
        L = va[lv]
        acc = {q: np.mean(name(L, ds, RULES, q) == L.attacked.to_numpy()) for q in RULES}
        rule = max(acc, key=acc.get)
        fv, yv = va.pred.to_numpy(), va.y.to_numpy()
        bv = CP.backup_answer(va, ds, name(va, ds, RULES, rule))
        cand = np.r_[np.inf, np.quantile(Dv, np.linspace(1, 0, 101))]
        t = cand[int(np.argmax([np.mean(np.where(Dv >= c, bv, fv) == yv) for c in cand]))]
        # check 1: the stored REV3 numbers
        lt = is_lie(te)
        final_t = np.where(Dt >= t, CP.backup_answer(te, ds, name(te, ds, RULES, rule)), te.pred.to_numpy())
        s = stored[(stored.system == MS.MAIN) & (stored.subject.astype(str) == u)].iloc[0]
        got = dict(lie_auroc=auroc(Dt, lt), naming=np.mean(name(te[lt], ds, RULES, rule) == te[lt].attacked.to_numpy()),
                   acc_policy_lie=np.mean(final_t[lt] == te.y.to_numpy()[lt]))
        chk = max(chk, *(abs(got[c] - s[c]) for c in got))
        r = dict(dataset=ds, fold=fold, unit=u, rule=rule)
        xa = xt.assign(D=Dx)
        both = pd.concat([te.assign(D=Dt), xa[xa.condition != "clean"]], ignore_index=True)   # clean rows once
        conf = 1 - both.msp.to_numpy()
        for kname, pre in KINDS.items():
            r[f"auroc_{kname}"] = vs_clean(both, both.D, pre)
            r[f"auroc_{kname}_msp"] = vs_clean(both, conf, pre)
            rr, ch, wr = changed_wrong(both, pre)
            src = x[x.fold == fold] if kname.startswith("x") else lie_all[(lie_all.fold == fold) & (lie_all.part == "test")]
            r[f"avail_{kname}"] = src[src.condition.str.startswith(pre + ":")].available.mean()
            r[f"changed_{kname}"] = ch.mean() if len(ch) else np.nan
            r[f"wrong_{kname}"] = wr.mean() if len(wr) else np.nan
            for sen in CP.EXP[ds]:
                sub = both[(both.condition == "clean") | (both.condition == f"{pre}:{sen}")]
                m = (rr.attacked == sen).to_numpy()
                srows.append(dict(dataset=ds, fold=fold, unit=u, kind=kname, sensor=sen, n=int(m.sum()),
                                  auroc=vs_clean(sub, sub.D, pre), changed=ch[m].mean() if m.any() else np.nan))
        # naming and use / drop on the cross-person different-activity clips
        X = xt[xt.condition.str.startswith("x_swap:")]
        Dxx = Dx[xt.condition.str.startswith("x_swap:").to_numpy()]
        r["naming_xdiff"] = np.mean(name(X, ds, RULES, rule) == X.attacked.to_numpy()) if len(X) else np.nan
        fin = np.where(Dxx >= t, CP.backup_answer(X, ds, name(X, ds, RULES, rule)), X.pred.to_numpy())
        r["acc_main_xdiff"] = np.mean(X.pred.to_numpy() == X.y.to_numpy()) if len(X) else np.nan
        r["acc_policy_xdiff"] = np.mean(fin == X.y.to_numpy()) if len(X) else np.nan
        # TMC / ECML alone: their combined score fitted on the same validation lie bench
        for mth in MS.MAIN_EV[ds]:
            ev_l = ev_lie[(ev_lie.method == mth) & (ev_lie.fold == fold) & ev_lie.available]
            ev_v, ev_t = ev_l[ev_l.part == "val"], ev_l[ev_l.part == "test"]
            ex_ = evx[(evx.method == mth) & (evx.fold == fold) & evx.available]
            _, Et, Ex = fit_apply(ev_feats(ev_v, ds), is_lie(ev_v), ev_feats(ev_t, ds), ev_feats(ex_, ds))
            sm = stored[(stored.system == f"{mth.upper()} alone") & (stored.subject.astype(str) == u)].iloc[0]
            chk = max(chk, abs(auroc(Et, is_lie(ev_t)) - sm.lie_auroc))
            eb = pd.concat([ev_t.assign(D=Et), ex_[ex_.condition != "clean"].assign(D=Ex[(ex_.condition != "clean").to_numpy()])])
            for kname, pre in KINDS.items():
                r[f"auroc_{kname}_{mth}"] = vs_clean(eb, eb.D, pre)
        rows.append(r)
    if chk > 1e-9:
        raise SystemExit(f"{ds}: recomputed numbers differ from the stored paper file by {chk:.2e}: stop and paste this")
    print(f"check 1 ({DATASETS[ds]}): REV3 lie AUROC, naming, lie-clip accuracy and TMC / ECML lie AUROC reproduce "
          f"the stored numbers (largest difference {chk:.1e}, {len(rows)} units)")
    if skipped:
        print(f"  {DATASETS[ds]}: units with NO cross-person donor at all (left out, reported): {', '.join(skipped)}")
    return pd.DataFrame(rows), pd.DataFrame(srows)


def report(per, sen):
    print("\n=== Cross-person substitution (frozen certificate; test part; vs clean clips; mean [95% CI] over units)")
    for ds, p in per.groupby("dataset", sort=False):
        print(f"\n{DATASETS[ds]} ({len(p)} units)")
        evs = MS.MAIN_EV[ds]
        for kname, label in (("xdiff", "cross-person, different activity"), ("sdiff", "same-person, different activity"),
                             ("xsame", "cross-person, same activity"), ("ssame", "same-person, same activity")):
            print(f"  {label:34s} REV3 {fmt(p[f'auroc_{kname}'])}  conf {p[f'auroc_{kname}_msp'].mean():.3f}  "
                  + "  ".join(f"{m.upper()} {p[f'auroc_{kname}_{m}'].mean():.3f}" for m in evs)
                  + f"  | changed {100 * p[f'changed_{kname}'].mean():5.1f}%  available {100 * p[f'avail_{kname}'].mean():5.1f}%")
        print(f"  REV3 cross minus same person, different activity: {ci(p.auroc_xdiff - p.auroc_sdiff, 1, 3)}")
        print(f"  REV3 cross minus same person, same activity:      {ci(p.auroc_xsame - p.auroc_ssame, 1, 3)}")
        print(f"  x_swap clips: names the swapped sensor {fmt(p.naming_xdiff, 100, 1)}; accuracy main model "
              f"{100 * p.acc_main_xdiff.mean():.1f}% -> after REV3 use / drop {100 * p.acc_policy_xdiff.mean():.1f}%")
        low = p[p.avail_xdiff < 0.5]
        if len(low):
            print(f"  units with < 50% of clips available: {', '.join(f'{a} ({100 * b:.0f}%)' for a, b in zip(low.unit, low.avail_xdiff))}")
        s = sen[(sen.dataset == ds) & sen.kind.isin(["xdiff", "xsame"])]
        print("  by sensor (REV3 AUROC / changed %): " + "; ".join(
            f"{k} {sn} {q.auroc.mean():.3f}/{100 * q.changed.mean():.1f}" for (k, sn), q in s.groupby(["kind", "sensor"], sort=False)))
    m = per.groupby("dataset", sort=False)[["auroc_xdiff", "auroc_sdiff", "auroc_xsame", "auroc_ssame"]].mean()
    x1 = all(m.auroc_xdiff >= m.auroc_sdiff)
    d2 = m.auroc_xsame - m.auroc_ssame
    x2 = int((d2 >= 0.05).sum()) >= 2
    print("\n=== Predictions (plan A.6; like for like, vs clean clips, mean over units)")
    print("  X1 cross >= same person, different activity, every dataset: "
          + ", ".join(f"{DATASETS[d]} {a:.3f} vs {b:.3f}" for d, a, b in zip(m.index, m.auroc_xdiff, m.auroc_sdiff))
          + f"  -> {'HELD' if x1 else 'FAILED'}")
    print("  X2 cross - same person, same activity >= 0.05 on >= 2 datasets: "
          + ", ".join(f"{DATASETS[d]} {v:+.3f}" for d, v in d2.items()) + f"  -> {'HELD' if x2 else 'FAILED'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="all_s0-1-2", help="xswap file tag (f0_s0 = smoke run, code check only)")
    tag = ap.parse_args().tag
    pd.set_option("display.width", 220)
    parts = [score_dataset(ds, tag) for ds in DATASETS]
    per = pd.concat([p for p, _ in parts], ignore_index=True)
    sen = pd.concat([s for _, s in parts], ignore_index=True)
    if tag != "all_s0-1-2":
        print(f"\nSMOKE RUN ({tag}): a code check only; these are not the paper's numbers")
    report(per, sen)
    suf = "" if tag == "all_s0-1-2" else f"_{tag}"
    per.to_csv(RES / f"iotj_xswap_per_unit{suf}.csv", index=False)
    sen.to_csv(RES / f"iotj_xswap_per_sensor{suf}.csv", index=False)
    print(f"\nsaved: results/certificate/iotj_xswap_per_unit{suf}.csv, iotj_xswap_per_sensor{suf}.csv")


if __name__ == "__main__":
    main()
