"""IoTJ plan (docs/plan_iotj_2026-12-03.md), Part A.4: score the adaptive attacker (--conditions adapt).

The attacker holds K = 10 candidate recordings per clip and sensor (same person, same group, different activity;
candidate c0 = the stored s_swap = the "random attacker"), knows the fitted certificate (white box) and the main
model's clean answer, and uploads, per clip and sensor:
    the candidate with the LOWEST suspicion score among those that CHANGE the main model's answer;
    if none changes it, the candidate with the lowest score.
Each system faces its own attacker: REV3 is attacked through REV3's score; TMC and ECML through their own score and
their own answers. Everything is frozen: fitted on each fold's validation person (stored lie bench, all seeds), as
in the paper.

Alarm (the conformal rule of plan B.1, used here at alpha = 0.05; fixed before any A.4 or B.1 result):
    p = (1 + number of the validation person's CLEAN clips, same seed, with score >= the clip's score) / (n + 1)
    alarm when p <= alpha
Attack SUCCESS = the main model's answer changed AND no alarm.

CHECKS FIRST (the script stops on any failure):
  1. REV3 lie AUROC / naming / lie-clip accuracy and TMC / ECML lie AUROC equal the stored paper file (1e-9).
  2. The clean rows of the new bench equal the stored lie bench's clean test rows.
  3. Every candidate-0 row equals the stored s_swap row of the same clip and sensor (experts, MI, evidential).

Measures per unit (UTD-MHAD / MMAct: test person; WearGait-PD: fold), test part:
  auroc_rand / auroc_adapt     paired AUROC vs the clean versions of the same clips (as iotj_xswap_score.py)
  changed_*, success_*         answer changed; changed and no alarm
  fa_clean                     false-alarm rate of the alpha = 0.05 alarm on the test person's clean clips
  acc_main_* / acc_policy_*    (REV3 only) accuracy on those clips: main model alone; after REV3's use / drop (rev. 1)
Predictions (plan A.6, verdict on the mean over units):
  A1  REV3: auroc_adapt <= auroc_rand - 0.10 on every dataset
  A2  REV3: success_adapt > success_rand on every dataset

  python scripts/iotj_adapt_score.py                 full run (adapt files all_s0-1-2)
  python scripts/iotj_adapt_score.py --tag f0_s0     smoke run (code check only; never the paper's numbers)
Writes results/certificate/iotj_adapt_per_unit[_<tag>].csv and iotj_adapt_per_sensor[_<tag>].csv
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cert_policy as CP
import cert_mi_score as MS
import iotj_xswap_score as XS
from cert_evidential_score import fit_apply, is_lie, name, ev_feats, ci
from cert_score import auroc, fmt, unit

DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
REV3, RULES = MS.SYSTEMS[MS.MAIN]
KEYS = MS.KEYS
RES = MS.RES
ALPHA = 0.05


def load_a(ds, tag):
    ex = pd.read_parquet(RES / f"experts_{ds}_{tag}_adapt.parquet")
    ex = ex.assign(pred=ex.pred_fused)
    mi = pd.read_parquet(RES / f"mi_{ds}_own_{tag}_adapt.parquet")
    cols = [c for c in mi.columns if c.startswith(("pmi_", "mi_", "s4"))]
    n = len(ex)
    ex = ex.merge(mi[KEYS + cols], on=KEYS, how="inner", validate="one_to_one")
    if len(ex) != n:
        raise SystemExit(f"{ds}: {n - len(ex)} adapt rows have no MI row: stop and paste this")
    ev = pd.read_parquet(RES / f"evidential_{ds}_{tag}_adapt.parquet")
    return ex, ev


def check_c0(lie, a, ev_lie, ev_a, ds):
    """Check 3: candidate 0 is the stored s_swap, row for row."""
    k = ["fold", "seed", "clip", "attacked"]
    c0 = a[a.condition.str.endswith(":c0") & a.available]
    sw = lie[(lie.part == "test") & lie.condition.str.startswith("s_swap:")]
    m = c0.merge(sw, on=k, suffixes=("_a", "_l"), how="left", validate="one_to_one")
    cols = ["pred", "msp", "s4", "exp_js"] + [c for c in a.columns if c.startswith(("exp_support_", "exp_div_"))]
    if m[[f"{c}_l" for c in cols]].isna().any().any():
        raise SystemExit(f"{ds}: candidate-0 rows missing from the stored lie bench: stop and paste this")
    worst = max(float(np.max(np.abs(m[f"{c}_a"].to_numpy(float) - m[f"{c}_l"].to_numpy(float)))) for c in cols)
    e0 = ev_a[ev_a.condition.str.endswith(":c0") & ev_a.available]
    es = ev_lie[(ev_lie.part == "test") & ev_lie.condition.str.startswith("s_swap:")]
    em = e0.merge(es, on=k + ["method"], suffixes=("_a", "_l"), how="left", validate="one_to_one")
    worst = max(worst, *(float(np.max(np.abs(em[f"{c}_a"].to_numpy(float) - em[f"{c}_l"].to_numpy(float))))
                         for c in ("pred", "u", "msp")))
    if worst > 1e-9:
        raise SystemExit(f"{ds}: candidate 0 differs from the stored s_swap by {worst:.2e}: stop and paste this")
    print(f"check 3 ({DATASETS[ds]}): {len(c0)} candidate-0 rows equal the stored s_swap rows "
          f"(largest difference {worst:.1e})")


def check_clean(lie, a, ev_lie, ev_a, ds):
    """Check 2: the new bench's clean rows equal the stored lie bench's clean test rows (as iotj_xswap_score.py)."""
    k = ["fold", "seed", "clip"]
    b = a[a.condition == "clean"]
    m = b.merge(lie[(lie.part == "test") & (lie.condition == "clean")], on=k, suffixes=("_x", "_l"), how="left",
                validate="one_to_one")
    cols = ["pred", "msp", "s4", "exp_js"] + [c for c in a.columns if c.startswith(("exp_support_", "exp_div_"))]
    if m[[f"{c}_l" for c in cols]].isna().any().any():
        raise SystemExit(f"{ds}: clean adapt rows missing from the lie bench: stop and paste this")
    worst = max(float(np.max(np.abs(m[f"{c}_x"].to_numpy(float) - m[f"{c}_l"].to_numpy(float)))) for c in cols)
    eb = ev_a[ev_a.condition == "clean"]
    em = eb.merge(ev_lie[(ev_lie.part == "test") & (ev_lie.condition == "clean")], on=k + ["method"],
                  suffixes=("_x", "_l"), how="left", validate="one_to_one")
    worst = max(worst, *(float(np.max(np.abs(em[f"{c}_x"].to_numpy(float) - em[f"{c}_l"].to_numpy(float))))
                         for c in ("pred", "u", "msp")))
    if worst > 1e-9:
        raise SystemExit(f"{ds}: clean rows differ from the stored lie bench by {worst:.2e}: stop and paste this")
    print(f"check 2 ({DATASETS[ds]}): {len(b)} clean adapt rows equal the stored lie bench (largest difference {worst:.1e})")


def alarm(cal_scores, cal_seed, scores, seeds):
    """Conformal alarm per seed: p = (1 + #{calibration clean >= score}) / (n + 1) <= ALPHA."""
    out = np.zeros(len(scores), bool)
    for s in np.unique(seeds):
        cal = np.sort(cal_scores[cal_seed == s])
        k = seeds == s
        ge = len(cal) - np.searchsorted(cal, scores[k], side="left")
        out[k] = (1 + ge) / (len(cal) + 1) <= ALPHA
    return out


def attack(rows, D, clean_pred):
    """rows: candidate rows (available) with columns fold, seed, clip, attacked, cand, pred. For each (seed, clip,
    sensor) pick the lowest-D candidate among those that change the answer, else the lowest-D one. Returns the
    picked rows (with D, changed) and the candidate-0 rows (the random attacker)."""
    r = rows.assign(D=D)
    r = r.merge(clean_pred, on=["fold", "seed", "clip"], how="left", validate="many_to_one")
    if r.pred_clean.isna().any():
        raise SystemExit("candidate rows without a clean twin: stop and paste this")
    r["changed"] = r.pred.to_numpy() != r.pred_clean.to_numpy()
    r["_nc"] = ~r.changed
    picked = r.sort_values(["seed", "clip", "attacked", "_nc", "D", "cand"]).drop_duplicates(
        ["seed", "clip", "attacked"], keep="first")
    return picked, r[r.cand == 0]


def measures(prefix, te_clean, Dc, picked, rand, cal, cal_seed, out, y_col="y"):
    """Paired AUROC, changed, success for the random and the adaptive attacker; false alarms on clean clips."""
    fa = alarm(cal, cal_seed, Dc, te_clean.seed.to_numpy())
    out[f"{prefix}fa_clean"] = fa.mean()
    for tag, r in (("rand", rand), ("adapt", picked)):
        both = pd.concat([te_clean.assign(D=Dc)[["seed", "clip", "condition", "D"]],
                          r.assign(condition="att:" + r.attacked)[["seed", "clip", "condition", "D"]]],
                         ignore_index=True)
        out[f"{prefix}auroc_{tag}"] = XS.vs_clean(both, both.D, "att")
        al = alarm(cal, cal_seed, r.D.to_numpy(), r.seed.to_numpy())
        out[f"{prefix}changed_{tag}"] = r.changed.mean()
        out[f"{prefix}success_{tag}"] = np.mean(r.changed.to_numpy() & ~al)
        out[f"{prefix}caught_harmful_{tag}"] = al[r.changed.to_numpy()].mean() if r.changed.any() else np.nan


def score_dataset(ds, tag):
    MS.journal_files(ds)
    lie_all = MS.add_mi(CP.load(ds), ds)
    lie = lie_all[lie_all.available]
    a, eva = load_a(ds, tag)
    ev_lie = pd.read_parquet(RES / f"{MS.EVFILE[ds]}.parquet")
    check_clean(lie, a, ev_lie, eva, ds)
    check_c0(lie, a, ev_lie, eva, ds)
    feats = MS.signals(REV3)
    stored = pd.read_csv(RES / f"mi_{ds}_per_subject.csv").query("revision == 1")
    rows, srows, chk = [], [], 0.0
    for fold, g in lie.groupby("fold"):
        at = a[(a.fold == fold) & a.available & (a.condition != "clean")]
        if at.empty:
            continue
        at = at.assign(cand=at.condition.str.split(":c").str[-1].astype(int))
        va, te = g[g.part == "val"], g[g.part == "test"]
        lv = is_lie(va)
        Dv, Dt, Da = fit_apply(feats(va, ds), lv, feats(te, ds), feats(at, ds))       # frozen REV3
        u = str(unit(te))
        L = va[lv]                                                                     # as per_subject, revision 1
        acc = {q: np.mean(name(L, ds, RULES, q) == L.attacked.to_numpy()) for q in RULES}
        rule = max(acc, key=acc.get)
        fv, yv = va.pred.to_numpy(), va.y.to_numpy()
        bv = CP.backup_answer(va, ds, name(va, ds, RULES, rule))
        cand = np.r_[np.inf, np.quantile(Dv, np.linspace(1, 0, 101))]
        t = cand[int(np.argmax([np.mean(np.where(Dv >= c, bv, fv) == yv) for c in cand]))]
        lt = is_lie(te)                                                                # check 1
        final_t = np.where(Dt >= t, CP.backup_answer(te, ds, name(te, ds, RULES, rule)), te.pred.to_numpy())
        s = stored[(stored.system == MS.MAIN) & (stored.subject.astype(str) == u)].iloc[0]
        got = dict(lie_auroc=auroc(Dt, lt), naming=np.mean(name(te[lt], ds, RULES, rule) == te[lt].attacked.to_numpy()),
                   acc_policy_lie=np.mean(final_t[lt] == te.y.to_numpy()[lt]))
        chk = max(chk, *(abs(got[c] - s[c]) for c in got))

        r = dict(dataset=ds, fold=fold, unit=u)
        cv = (va.condition == "clean").to_numpy()
        tc = te[te.condition == "clean"]
        Dc = Dt[(te.condition == "clean").to_numpy()]
        clean_pred = tc[["fold", "seed", "clip", "pred"]].rename(columns={"pred": "pred_clean"})
        picked, rand = attack(at, Da, clean_pred)
        measures("", tc, Dc, picked, rand, Dv[cv], va.seed.to_numpy()[cv], r)
        for tg, rr in (("rand", rand), ("adapt", picked)):                             # use / drop on those clips
            X = rr
            fin = np.where(X.D.to_numpy() >= t, CP.backup_answer(X, ds, name(X, ds, RULES, rule)), X.pred.to_numpy())
            r[f"acc_main_{tg}"] = np.mean(X.pred.to_numpy() == X.y.to_numpy())
            r[f"acc_policy_{tg}"] = np.mean(fin == X.y.to_numpy())
        r["mean_cand_adapt"] = picked.cand.mean()
        for sen, q in picked.groupby("attacked"):
            q0 = rand[rand.attacked == sen]
            srows.append(dict(dataset=ds, fold=fold, unit=u, sensor=sen,
                              changed_rand=q0.changed.mean(), changed_adapt=q.changed.mean(),
                              D_rand=q0.D.mean(), D_adapt=q.D.mean()))

        for mth in MS.MAIN_EV[ds]:                                                     # TMC / ECML, own attacker
            el = ev_lie[(ev_lie.method == mth) & (ev_lie.fold == fold) & ev_lie.available]
            ev_v, ev_t = el[el.part == "val"], el[el.part == "test"]
            ea = eva[(eva.method == mth) & (eva.fold == fold) & eva.available & (eva.condition != "clean")]
            ea = ea.assign(cand=ea.condition.str.split(":c").str[-1].astype(int))
            Ev, Et, Ea = fit_apply(ev_feats(ev_v, ds), is_lie(ev_v), ev_feats(ev_t, ds), ev_feats(ea, ds))
            sm = stored[(stored.system == f"{mth.upper()} alone") & (stored.subject.astype(str) == u)].iloc[0]
            chk = max(chk, abs(auroc(Et, is_lie(ev_t)) - sm.lie_auroc))
            ec = ev_t[ev_t.condition == "clean"]
            Ec = Et[(ev_t.condition == "clean").to_numpy()]
            cp = ec[["fold", "seed", "clip", "pred"]].rename(columns={"pred": "pred_clean"})
            pk, rd = attack(ea, Ea, cp)
            evc = (ev_v.condition == "clean").to_numpy()
            measures(f"{mth}_", ec, Ec, pk, rd, Ev[evc], ev_v.seed.to_numpy()[evc], r)
        rows.append(r)
    if chk > 1e-9:
        raise SystemExit(f"{ds}: recomputed numbers differ from the stored paper file by {chk:.2e}: stop and paste this")
    print(f"check 1 ({DATASETS[ds]}): stored REV3 and TMC / ECML numbers reproduced "
          f"(largest difference {chk:.1e}, {len(rows)} units)")
    return pd.DataFrame(rows), pd.DataFrame(srows)


def report(per, sen):
    print(f"\n=== Adaptive attacker (K = 10 candidates; frozen certificates; alarm at alpha = {ALPHA}; "
          "mean [95% CI] over units)")
    for ds, p in per.groupby("dataset", sort=False):
        print(f"\n{DATASETS[ds]} ({len(p)} units)")
        systems = [("REV3", "")] + [(m.upper(), f"{m}_") for m in MS.MAIN_EV[ds]]
        for label, pre in systems:
            print(f"  {label:8s} AUROC random {p[f'{pre}auroc_rand'].mean():.3f} -> adaptive {fmt(p[f'{pre}auroc_adapt'])}"
                  f" | changed {100 * p[f'{pre}changed_rand'].mean():4.1f}% -> {100 * p[f'{pre}changed_adapt'].mean():4.1f}%"
                  f" | attack success {100 * p[f'{pre}success_rand'].mean():4.1f}% -> {100 * p[f'{pre}success_adapt'].mean():4.1f}%"
                  f" | harmful caught {100 * p[f'{pre}caught_harmful_rand'].mean():4.1f}% -> {100 * p[f'{pre}caught_harmful_adapt'].mean():4.1f}%"
                  f" | clean false alarms {100 * p[f'{pre}fa_clean'].mean():.1f}%")
        print(f"  REV3 adaptive minus random AUROC: {ci(p.auroc_adapt - p.auroc_rand, 1, 3)}")
        print(f"  REV3 adaptive minus random success (points): {ci(p.success_adapt - p.success_rand, 100)}")
        print(f"  REV3 use / drop on attacked clips: random {100 * p.acc_main_rand.mean():.1f}% -> "
              f"{100 * p.acc_policy_rand.mean():.1f}%; adaptive {100 * p.acc_main_adapt.mean():.1f}% -> "
              f"{100 * p.acc_policy_adapt.mean():.1f}%   (mean chosen candidate {p.mean_cand_adapt.mean():.1f})")
        s = sen[sen.dataset == ds].groupby("sensor", sort=False)[["changed_rand", "changed_adapt"]].mean()
        print("  answer changed by sensor, random -> adaptive: "
              + "; ".join(f"{k} {100 * v.changed_rand:.1f}% -> {100 * v.changed_adapt:.1f}%" for k, v in s.iterrows()))
    m = per.groupby("dataset", sort=False)[["auroc_rand", "auroc_adapt", "success_rand", "success_adapt"]].mean()
    a1 = all(m.auroc_adapt <= m.auroc_rand - 0.10)
    a2 = all(m.success_adapt > m.success_rand)
    print("\n=== Predictions (plan A.6, REV3, mean over units)")
    print("  A1 adaptive AUROC <= random - 0.10 on every dataset: "
          + ", ".join(f"{DATASETS[d]} {r:.3f} -> {x:.3f}" for d, r, x in zip(m.index, m.auroc_rand, m.auroc_adapt))
          + f"  -> {'HELD' if a1 else 'FAILED'}")
    print("  A2 adaptive success > random on every dataset: "
          + ", ".join(f"{DATASETS[d]} {100 * r:.1f}% -> {100 * x:.1f}%" for d, r, x in zip(m.index, m.success_rand, m.success_adapt))
          + f"  -> {'HELD' if a2 else 'FAILED'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="all_s0-1-2", help="adapt file tag (f0_s0 = smoke run, code check only)")
    tag = ap.parse_args().tag
    pd.set_option("display.width", 220)
    parts = [score_dataset(ds, tag) for ds in DATASETS]
    per = pd.concat([p for p, _ in parts], ignore_index=True)
    sen = pd.concat([s for _, s in parts], ignore_index=True)
    if tag != "all_s0-1-2":
        print(f"\nSMOKE RUN ({tag}): a code check only; these are not the paper's numbers")
    report(per, sen)
    suf = "" if tag == "all_s0-1-2" else f"_{tag}"
    per.to_csv(RES / f"iotj_adapt_per_unit{suf}.csv", index=False)
    sen.to_csv(RES / f"iotj_adapt_per_sensor{suf}.csv", index=False)
    print(f"\nsaved: results/certificate/iotj_adapt_per_unit{suf}.csv, iotj_adapt_per_sensor{suf}.csv")


if __name__ == "__main__":
    main()
