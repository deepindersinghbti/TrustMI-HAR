"""Freeze plan F2 (docs/plan_iotj_freeze_2026-12-04.md): every IoTJ table and figure, built by script from the stored
result files. No number is typed by hand.

  python scripts/make_iotj_tables.py               -> paper/iotj/{tables,figures}/, paper/iotj/NUMBERS.md, checks.txt
  python scripts/make_iotj_tables.py --out /tmp/x  -> the same, somewhere else (reproducibility check)

Inputs (read only): results/certificate/iotj_*.csv, iotj_monitor_streams.parquet, mi_<ds>_per_subject.csv and
mi_<ds>_on_<tmc>_per_subject.csv (journal files, for the REV3 / TMC / ECML rows of T13 and T14), and the scorers'
logs (for check (a) and for T15). Nothing is re-scored here.

Statistics exactly as the scorers: unit = test person (UTD-MHAD 8, MMAct 20) or fold (WearGait-PD 10); mean over
units; 95% interval = mean +/- t(0.975, n-1) * sd / sqrt(n) (cert_score.tq); "k/n" = units with a paired difference
above 0. Every table filters and averages the result rows the same way the scorer that printed them does.

Checks, written to checks.txt (problems are listed for review; the script does not stop):
 (a) every number printed in a table is looked for, at its printed precision, as a whole number in the log of the
     scorer that printed it, inside that dataset's part of the log (plus the log's lines that belong to no dataset,
     such as the prediction lines). A miss means the scorer never printed that number or printed another one.
     This is a presence check, not a position check. Numbers that no scorer prints (stored values the scorers did
     not print, or sums made here) are listed as "not printed by a scorer" and are not searched for.
 (b) T15 is parsed from the scorers' prediction lines; the number of graded lines per log, and in total, must equal
     EXPECTED_LINES (50 predictions in the plan and amendments 1-11; L3 and L4 are graded once per enrolment size,
     so 52 graded lines).
 (c) every input file is listed with its SHA-256. If results/FROZEN_MANIFEST_IOTJ.sha256 exists, each input must
     have exactly the checksum recorded there.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from cert_score import tq                 # the scorers' own t quantile, so intervals are computed identically
import freeze_manifest as FM              # sha() and read_manifest() of the journal freeze
import iotj_monitor as IM                 # ds_median(): the monitoring scorer's own median delay

RES, LOGS = ROOT / "results/certificate", ROOT / "logs"
MANIFEST = ROOT / "results/FROZEN_MANIFEST_IOTJ.sha256"
DS = ("d1v2", "d2v", "d3")
DSNAME = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
EV = {"d1v2": ("tmc", "ecml"), "d2v": ("tmc_s3", "ecml_s3"), "d3": ("tmc_w", "ecml_w")}   # cert_mi_score.MAIN_EV
DYN = {"d1v2": ("qmf", "pdf"), "d2v": ("qmf_s3", "pdf_s3"), "d3": ("qmf_w", "pdf_w")}
MAIN = "REV3 = C3 + MI (main)"
ALPHAS = (0.01, 0.02, 0.05, 0.10, 0.20)
FAMILY = [("s_swap", "Lie: same person, other activity"), ("c_swap_same", "Replay: same person, same activity"),
          ("h_all", "Harmless change (should not alarm)"), ("x_swap", "Cross-person, other activity"),
          ("x_swap_same", "Cross-person, same activity"), ("adapt_random", "Adaptive bench: random candidate"),
          ("adapt_best", "Adaptive bench: attacker's best")]
FAULT = {"f_drift": "Fault: drift", "f_gap": "Fault: gap", "f_sat": "Fault: saturation", "f_shift": "Fault: time shift",
         "f_stuck": "Fault: stuck"}
EXPECTED_LINES = {"iotj_replay_score.log": 2, "iotj_xswap_score.log": 2, "iotj_adapt_score.log": 2,
                  "iotj_conformal.log": 6, "iotj_adapt_on_tmc.log": 3, "iotj_naming.log": 4,
                  "iotj_naming_unadj.log": 2, "iotj_ltt.log": 7, "iotj_setup.log": 4, "iotj_monitor.log": 4,
                  "iotj_cost.log": 3, "iotj_dynfusion_score.log": 5, "iotj_on_dynfusion_score.log": 6,
                  "iotj_monitor_spacing.log": 2}
COL = {"REV3": "#D55E00", "TMC": "#0072B2", "ECML": "#009E73", "confidence": "#7F7F7F"}   # Okabe-Ito, colour-blind safe

CHECKS, UNPRINTED, INPUTS = [], [], set()


def fam(m):
    return m.split("_")[0].upper() if m not in ("REV3", "confidence") else m      # tmc_s3 / TMC_S3 -> TMC


def rd(name):
    p = RES / name
    INPUTS.add(p)
    # round_trip: the default CSV parser can be off by one bit in the last digit, which flips a mean that sits on a
    # rounding boundary (found by check (a): 5.8 vs the scorer's 5.9); round_trip reads back exactly what was written
    return pd.read_parquet(p) if name.endswith(".parquet") else pd.read_csv(p, float_precision="round_trip")


def str_index(df):
    df = df.copy()
    df.index = df.index.map(str)
    return df


# ----------------------------------------------------------------- number formatting + check (a) registry
class Cell:
    """Formats the numbers of one table; every number printed is registered for check (a)."""

    def __init__(self, table, log):
        self.table, self.log, self.ds = table, log, None

    def _reg(self, s, log, check):
        if check:
            CHECKS.append((self.table, self.ds, log or self.log, s))
        else:
            UNPRINTED.append((self.table, self.ds, s))

    def __call__(self, v, d=1, k=100.0, sign=False, log=None, check=True):
        if v is None or not np.isfinite(v):
            return "--"
        s = f"{k * v:+.{d}f}" if sign else f"{k * v:.{d}f}"
        self._reg(s, log, check)
        return s

    def ci(self, v, d=1, k=100.0, log=None):
        """mean [low, high], as cert_score.fmt (without the "(n=...)")."""
        v = np.asarray(v, float); v = v[~np.isnan(v)]; n = len(v)
        m = v.mean(); h = tq(n - 1) * v.std(ddof=1) / np.sqrt(n)
        return f"{self(m, d, k, log=log)} [{self(m - h, d, k, log=log)}, {self(m + h, d, k, log=log)}]"

    def diff(self, v, d=1, k=100.0, log=None):
        """+mean [+low, +high] k/n, as cert_evidential_score.ci."""
        v = np.asarray(v, float); v = v[~np.isnan(v)]; n = len(v)
        m = v.mean(); h = tq(n - 1) * v.std(ddof=1) / np.sqrt(n)
        return (f"{self(m, d, k, True, log)} [{self(m - h, d, k, True, log)}, {self(m + h, d, k, True, log)}] "
                f"{int((v > 0).sum())}/{n}")


def log_scopes(fname):
    """{dataset: text of that dataset's part of the log + the lines that belong to no dataset}."""
    p = LOGS / fname
    INPUTS.add(p)
    parts, cur = {d: [] for d in DS}, None
    shared = []
    for line in p.read_text().splitlines():
        s = line.strip().lstrip("#").strip()
        if line.startswith("==="):
            cur = None
        for d, nm in DSNAME.items():
            if s.startswith(nm) and (len(s) == len(nm) or not (s[len(nm)].isalnum() or s[len(nm)] == "-")):
                cur = d
        (parts[cur] if cur else shared).append(line)
    return {d: "\n".join(parts[d] + shared) for d in DS}


def run_checks():
    scopes, out = {}, []
    for table, ds, log, tok in CHECKS:
        if log not in scopes:
            scopes[log] = log_scopes(log)
        text = scopes[log][ds] if ds else "\n".join(scopes[log].values())
        ok = re.search(r"(?<![\d.])" + re.escape(tok) + r"(?!\d)", text) is not None
        out.append((table, ds, log, tok, ok))
    return out


# ----------------------------------------------------------------- output
def md_table(df):
    cells = [[str(c) for c in df.columns]] + [[str(v) for v in r] for r in df.itertuples(index=False)]
    w = [max(len(r[j]) for r in cells) for j in range(len(cells[0]))]
    line = lambda r: "| " + " | ".join(c.ljust(k) for c, k in zip(r, w)) + " |"
    return "\n".join([line(cells[0]), "|" + "|".join("-" * (k + 2) for k in w) + "|"] + [line(r) for r in cells[1:]])


def esc(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("%", r"\%"), ("_", r"\_"), ("&", r"\&"), ("#", r"\#"),
                 ("->", r"$\to$"), ("<=", r"$\le$"), (">=", r"$\ge$"), ("|", r"$|$")):
        s = s.replace(a, b)
    s = re.sub(r"(?<!\$)<(?!\$)", r"$<$", s)
    return re.sub(r"(?<![\\$])>(?!\$)", r"$>$", s)


class Out:
    def __init__(self, base):
        self.base = Path(base)
        for sub in ("tables", "figures"):
            (self.base / sub).mkdir(parents=True, exist_ok=True)
        self.md = ["# IoTJ numbers (built by scripts/make_iotj_tables.py from the stored results; do not edit by hand)", "",
                   "Mean over test units (UTD-MHAD and MMAct: test person; WearGait-PD: fold). 95% interval over units in "
                   "brackets. k/n = units where the paired difference is above 0. Percentages unless the column says "
                   "AUROC. Revision 1 unless labelled. Post hoc results are labelled.", ""]
        self.n_tables = 0

    def table(self, name, title, df, note="", col_format=None):
        self.n_tables += 1
        df.to_csv(self.base / "tables" / f"{name}.csv", index=False)
        cols = list(df.columns)
        lead = 2 if cols[0] == "Dataset" and len(cols) > 2 else 1
        spec = col_format or ("l" * lead + "c" * (len(cols) - lead))
        tex = [f"% {name}: {title}", "% built by scripts/make_iotj_tables.py from the frozen IoTJ results; do not edit by hand"]
        if note:
            tex += [f"% note: {note}"]
        tex += [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
        prev = None
        for _, r in df.iterrows():
            cells = [esc(v) for v in r.values]
            if cols[0] == "Dataset":
                if prev is not None and r.iloc[0] != prev:
                    tex.append(r"\midrule")
                if r.iloc[0] == prev:
                    cells[0] = ""
                prev = r.iloc[0]
            tex.append(" & ".join(cells) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}"]
        (self.base / "tables" / f"{name}.tex").write_text("\n".join(tex) + "\n")
        self.md += [f"## {name}: {title}", ""] + ([note, ""] if note else []) + [md_table(df), ""]


# ----------------------------------------------------------------- T1 same-person replay (plan A.2)
def t1(o):
    p = rd("iotj_replay_per_unit.csv"); c = Cell("T1", "iotj_replay_score.log")
    rows, wrong = [], []
    for ds in DS:
        q = p[p.dataset == ds]; c.ds = ds
        wrong.append(f"{DSNAME[ds]} {c(q.clean_wrong.mean())}%")
        for tag, lab in (("diff", "Other activity (the stored lie)"), ("same", "Same activity")):
            rows.append([DSNAME[ds], lab, c.ci(q[f"auroc_{tag}"], 3, 1), c.ci(q[f"auroc_{tag}_msp"], 3, 1),
                         c.ci(q[f"changed_{tag}"]), c.ci(q[f"wrong_{tag}"])])
    o.table("T01_replay", "Same-person replay: a sensor's own earlier clip replayed (plan A.2)",
            pd.DataFrame(rows, columns=["Dataset", "Replayed clip", "REV3 AUROC", "Confidence AUROC",
                                        "Answer changed %", "Answer wrong %"]),
            "AUROC against clean clips. Main model wrong on clean clips: " + ", ".join(wrong) + ".")


# ----------------------------------------------------------------- T2 cross-person substitution (plan A.3)
def t2(o):
    p = rd("iotj_xswap_per_unit.csv"); c = Cell("T2", "iotj_xswap_score.log")
    rows, rows_b = [], []
    for ds in DS:
        q = p[p.dataset == ds]; c.ds = ds
        for k, lab in (("xdiff", "Cross-person, other activity"), ("sdiff", "Same person, other activity"),
                       ("xsame", "Cross-person, same activity"), ("ssame", "Same person, same activity")):
            rows.append([DSNAME[ds], lab, c.ci(q[f"auroc_{k}"], 3, 1), c(q[f"auroc_{k}_msp"].mean(), 3, 1)]
                        + [c(q[f"auroc_{k}_{e}"].mean(), 3, 1) for e in EV[ds]]
                        + [c(q[f"changed_{k}"].mean()), c(q[f"avail_{k}"].mean())])
        rows_b.append([DSNAME[ds], c.diff(q.auroc_xdiff - q.auroc_sdiff, 3, 1), c.diff(q.auroc_xsame - q.auroc_ssame, 3, 1),
                       c.ci(q.naming_xdiff), c(q.acc_main_xdiff.mean()), c(q.acc_policy_xdiff.mean())])
    o.table("T02_cross_person", "Cross-person substitution: another person's clip of the same sensor (plan A.3)",
            pd.DataFrame(rows, columns=["Dataset", "Substituted clip", "REV3 AUROC", "Confidence", "TMC", "ECML",
                                        "Answer changed %", "Available %"]),
            "AUROC against clean clips; TMC and ECML are each dataset's journal versions (MMAct: _S3, WearGait-PD: _W). "
            "Available = share of clips for which a donor clip existed.")
    o.table("T02b_cross_person_extra", "Cross-person minus same-person AUROC, naming and use / drop on cross-person lies",
            pd.DataFrame(rows_b, columns=["Dataset", "REV3 cross - same, other activity", "REV3 cross - same, same activity",
                                          "Names the swapped sensor %", "Accuracy: main model %", "Accuracy: after REV3 use / drop %"]))


# ----------------------------------------------------------------- T3 adaptive attacker (plan A.4)
def t3(o):
    p = rd("iotj_adapt_per_unit.csv"); c = Cell("T3", "iotj_adapt_score.log")
    rows, rows_b = [], []
    for ds in DS:
        q = p[p.dataset == ds]; c.ds = ds
        for lab, pre in [("REV3", "")] + [(fam(e), f"{e}_") for e in EV[ds]]:
            g = lambda col: q[f"{pre}{col}"].mean()
            rows.append([DSNAME[ds], lab, c(g("auroc_rand"), 3, 1), c.ci(q[f"{pre}auroc_adapt"], 3, 1),
                         c(g("changed_rand")), c(g("changed_adapt")), c(g("success_rand")), c(g("success_adapt")),
                         c(g("caught_harmful_rand")), c(g("caught_harmful_adapt")), c(g("fa_clean"))])
        rows_b.append([DSNAME[ds], c.diff(q.auroc_adapt - q.auroc_rand, 3, 1), c.diff(q.success_adapt - q.success_rand),
                       c(q.acc_main_rand.mean()), c(q.acc_policy_rand.mean()), c(q.acc_main_adapt.mean()),
                       c(q.acc_policy_adapt.mean())])
    o.table("T03_adaptive", "Adaptive attacker: picks, among 10 candidate clips, the one its target system scores lowest (plan A.4)",
            pd.DataFrame(rows, columns=["Dataset", "System", "AUROC random", "AUROC adaptive", "Changed random %",
                                        "Changed adaptive %", "Success random %", "Success adaptive %",
                                        "Harmful caught random %", "Harmful caught adaptive %", "Clean false alarms %"]),
            "Each system is attacked against its own score; alarm at alpha = 0.05 (validation-calibrated). Success = the "
            "answer changed and no alarm. Harmful caught = share of answer-changing clips that raised the alarm.")
    o.table("T03b_adaptive_extra", "REV3: adaptive minus random candidate, and use / drop accuracy on attacked clips",
            pd.DataFrame(rows_b, columns=["Dataset", "AUROC change", "Success change (points)", "Random: main model %",
                                          "Random: after use / drop %", "Adaptive: main model %", "Adaptive: after use / drop %"]))


# ----------------------------------------------------------------- T4 / T5 conformal alarm (plan B.1, amendment 1)
def t4_t5(o):
    R = rd("iotj_conformal_rates.csv"); FP = rd("iotj_conformal_fa_person.csv")
    c = Cell("T4", "iotj_conformal.log")
    rows = []
    for ds in DS:
        c.ds = ds
        for s in R[R.dataset == ds].system.unique():
            for calib in ("val", "enroll"):
                q = R[(R.dataset == ds) & (R.system == s) & (R.calib == calib) & (R.group == "clean")]
                f = FP[(FP.dataset == ds) & (FP.system == s) & (FP.calib == calib)]
                rows.append([DSNAME[ds], fam(s), {"val": "validation", "enroll": "enrolment (up to 50 clips)"}[calib]]
                            + [f"{c(q[q.alpha == a].alarm.mean())} ({c(f[f.alpha == a].fa.max())})" for a in ALPHAS])
    o.table("T04_alarm_validity", "Conformal alarm: false-alarm rate on clean clips against the nominal level (plan B.1)",
            pd.DataFrame(rows, columns=["Dataset", "System", "Calibration"] + [f"alpha {a:.2f}" for a in ALPHAS]),
            "Mean over units; worst single person in brackets. Enrolment: calibrated on the same person's own clean clips (n_E = min(50, half of that person's clean clips)), evaluated on that person's other clips.",
            col_format="lll" + "c" * len(ALPHAS))

    c = Cell("T5", "iotj_conformal.log")
    rows, rows_b = [], []
    for ds in DS:
        c.ds = ds
        d = R[(R.dataset == ds) & (R.alpha == 0.05)]
        systems = list(d.system.unique())
        groups = [g for g, _ in FAMILY if g in set(d.group)]
        groups += sorted(set(d.group) - set(groups) - {"clean"})
        for g in groups:
            cells = []
            for s in systems:
                x = d[(d.group == g) & (d.system == s)]
                cells.append(" / ".join(c(x[x.calib == cal].alarm.mean(), 0) for cal in ("val", "enroll", "matched")))
            rows.append([DSNAME[ds], dict(FAMILY).get(g, FAULT.get(g, g))] + cells)
        for g, lab in (("adapt_random", "random candidate"), ("adapt_best", "attacker's best")):
            x = d[(d.group == g) & (d.calib == "matched")]
            rows_b.append([DSNAME[ds], lab] + [c(x[x.system == s].success.mean()) for s in systems])
    names = [fam(s) for s in R[R.dataset == "d1v2"].system.unique()]
    o.table("T05_detection", "Share of clips that raise the alarm at alpha = 0.05: validation / enrolment / matched 5% false alarms",
            pd.DataFrame(rows, columns=["Dataset", "Clips"] + names),
            "Cells: validation-calibrated / enrolment-calibrated / threshold set so that every system has 5% false alarms "
            "on clean clips (matched; a like-for-like comparison, not deployable). Rows whose name is a code (io_*, nw_*, r_*, rd_*) are the journal's missing-sensor "
            "benches, kept under the scorer's names.")
    o.table("T05b_attack_success", "Attack success at matched 5% false alarms (answer changed and no alarm)",
            pd.DataFrame(rows_b, columns=["Dataset", "Adaptive bench"] + names))


# ----------------------------------------------------------------- T6 REV3 on TMC (amendment 2)
def t6(o):
    R = pd.concat([rd("iotj_on_tmc_rates.csv"), rd("iotj_conformal_rates.csv")], ignore_index=True)
    A = rd("iotj_on_tmc_acc.csv")
    c = Cell("T6", "iotj_adapt_on_tmc.log")
    rows = []
    for ds in DS:
        c.ds = ds
        for s in ("REV3 on TMC", "REV3", EV[ds][0].upper()):
            q = R[(R.dataset == ds) & (R.system == s) & (R.alpha == 0.05)]
            f = lambda g, cal, col="alarm": q[(q.group == g) & (q.calib == cal)][col].mean()
            acc = ["--"] * 4
            if s == "REV3 on TMC":
                a = A[A.dataset == ds]
                acc = [c(a[a.group == g][col].mean()) for g in ("adapt_random", "adapt_best") for col in ("acc_tmc", "acc_policy")]
            rows.append([DSNAME[ds], s if s.startswith("REV3") else "TMC alone", c(f("clean", "enroll")),
                         c(f("s_swap", "enroll")), c(f("s_swap", "matched")), c(f("adapt_best", "matched")),
                         c(f("adapt_best", "matched", "success")), c(f("adapt_best", "enroll", "success"))] + acc)
    o.table("T06_rev3_on_tmc", "REV3 fitted on TMC's answers, against REV3 on B4 and TMC alone (amendment 2)",
            pd.DataFrame(rows, columns=["Dataset", "System", "Clean false alarms (enrol) %", "Lies caught (enrol) %",
                                        "Lies caught (matched) %", "Alarms on attacker's picks %", "Attack success %",
                                        "Attack success (enrol) %", "Random pick: TMC %", "Random pick: after use / drop %",
                                        "Best pick: TMC %", "Best pick: after use / drop %"]),
            "Alarm at alpha = 0.05. Matched = 5% false alarms on clean clips (comparison only, not deployable). The attacker picks against the system shown. "
            "Last four columns: accuracy on attacked clips, TMC alone and after REV3 use / drop.")


# ----------------------------------------------------------------- T7 naming (plan B.2; amendments 3, 4)
def t7(o):
    rows = []
    for fname, log, rule in (("iotj_naming_rates.csv", "iotj_naming.log", "Holm"),
                             ("iotj_naming_rates_unadj.csv", "iotj_naming_unadj.log", "unadjusted (post hoc)")):
        R = rd(fname); c = Cell("T7", log)
        for ds in DS:
            c.ds = ds
            for calib in ("val", "enroll"):
                for a in (0.05, 0.10, 0.20):
                    q = R[(R.dataset == ds) & (R.calib == calib) & (R.alpha == a)]
                    cl = q[(q.bench == "lies") & (q.group == "clean")]
                    li = q[(q.bench == "lies") & (q.group == "s_swap")]
                    xs = q[(q.bench == "xswap") & (q.group == "x_swap")]
                    rows.append([DSNAME[ds], rule, {"val": "validation", "enroll": "enrolment"}[calib], f"{a:.2f}",
                                 c(cl.any_named.mean()), c(li.right.mean()), c(li.wrong.mean()), c(li.none.mean()),
                                 c(xs.right.mean()), c(xs.wrong.mean())])
    st = []
    c = Cell("T7", "iotj_naming.log")
    for ds in DS:
        s = rd(f"mi_{ds}_per_subject.csv").query("revision == 1"); c.ds = ds
        st.append(f"{DSNAME[ds]} {c(s[s.system == MAIN].naming.mean())}%")
    o.table("T07_naming", "Naming the tampered sensor with a guarantee: pair tests on the sensors (plan B.2)",
            pd.DataFrame(rows, columns=["Dataset", "Pair-test rule", "Calibration", "alpha", "Clean: any sensor named %",
                                        "Lies: right %", "Lies: wrong (honest sensor blamed) %", "Lies: none named %",
                                        "Cross-person: right %", "Cross-person: wrong %"]),
            "Holm over the sensor pairs is the planned rule; the unadjusted rule is post hoc (amendment 4). REV3's "
            "forced naming (always names one sensor), for comparison: " + ", ".join(st) + ".",
            col_format="llll" + "c" * 6)


# ----------------------------------------------------------------- T8 certified use / drop / abstain (plan B.3, amendment 5)
def t8(o):
    U = rd("iotj_ltt_per_unit.csv"); c = Cell("T8", "iotj_ltt.log")
    dm = lambda ds, s, cal, e, col: U[(U.dataset == ds) & (U.system == s) & (U.calib == cal) & np.isclose(U.eps, e)][col].mean()
    rows = []
    for ds in DS:
        c.ds = ds
        sy = list(U[U.dataset == ds].system.unique())
        others = [s for s in sy if s != "REV3"]
        for e in (0.05, 0.10, 0.15):
            for cal in ("val", "enroll_n50", "enroll_half"):
                rows.append([DSNAME[ds], f"{e:.2f}", {"val": "validation", "enroll_n50": "enrolment, 50 clips",
                                                    "enroll_half": "enrolment, half"}[cal],
                             c(dm(ds, "REV3", cal, e, "valid")), c(dm(ds, "REV3", cal, e, "answered")),
                             c(dm(ds, "REV3", cal, e, "risk"))]
                            + [c(dm(ds, s, cal, e, col)) for s in others for col in ("valid", "answered")])
    o.table("T08_certified_abstain", "Learn-then-Test: use / drop / abstain with a certified error rate (plan B.3)",
            pd.DataFrame(rows, columns=["Dataset", "eps", "Calibration", "REV3 valid %", "REV3 answered %", "REV3 risk %",
                                        "Confidence valid %", "Confidence answered %", "TMC valid %", "TMC answered %",
                                        "ECML valid %", "ECML answered %"]),
            "Valid = share of random calibration / test draws whose test error among answered clips is at most eps. "
            "Risk = mean test error among answered clips (REV3).", col_format="lll" + "c" * 9)


# ----------------------------------------------------------------- T9 setup size (amendment 6)
def t9(o):
    S = rd("iotj_setup_summary.csv"); c = Cell("T9", "iotj_setup.log")

    def dsm(ds, part, name, n, col, level=0.10):
        q = S[(S.dataset == ds) & (S.part == part) & (S.name == name) & (S.n_E == n) & np.isclose(S.level, level)]
        return q[col].mean() if len(q) else np.nan
    rows = []
    for ds in DS:
        c.ds = ds
        for n in sorted(S[(S.dataset == ds) & S.reported].n_E.unique()):
            rows.append([DSNAME[ds], str(int(n)), c(dsm(ds, "B1", "REV3", n, "fa")), c(dsm(ds, "B1", "REV3", n, "det")),
                         c(dsm(ds, "B2", "unadjusted", n, "right")), c(dsm(ds, "B2", "unadjusted", n, "wrong")),
                         c(dsm(ds, "B2", "holm", n, "right")), c(dsm(ds, "B2", "holm", n, "wrong")),
                         c(dsm(ds, "B3", "REV3", n, "valid")), c(dsm(ds, "B3", "REV3", n, "answered")),
                         c(dsm(ds, "B3", "REV3", n, "risk"))])
    o.table("T09_setup_size", "The three guarantees against the number of clean setup clips per person, n_E (amendment 6)",
            pd.DataFrame(rows, columns=["Dataset", "n_E", "B.1 false alarms %", "B.1 lies detected %",
                                        "B.2 unadjusted: right %", "B.2 unadjusted: wrong %", "B.2 Holm: right %",
                                        "B.2 Holm: wrong %", "B.3 within eps %", "B.3 answered %", "B.3 risk %"]),
            "REV3; alpha = eps = 0.10. Only sizes at which enough people have that many clips are reported (as graded).")


# ----------------------------------------------------------------- T10 continuous monitoring (amendment 7)
def t10(o):
    S = rd("iotj_monitor_summary.csv"); H = rd("iotj_monitor_streams.parquet")
    c = Cell("T10", "iotj_monitor.log")
    m = lambda ds, s, meth, kind, sc, col: IM.m(S, ds, s, meth, kind, sc, 0.05, col)
    rows = []
    for ds in DS:
        c.ds = ds
        for s in S[S.dataset == ds].system.unique():
            row = [DSNAME[ds], fam(s), c(m(ds, s, "martingale", "random", "clean", "false_alarm")),
                   c(m(ds, s, "per-clip", "random", "clean", "false_alarm")),
                   c(m(ds, s, "martingale", "recording", "clean", "false_alarm")) if ds == "d3" else "--"]
            for sc in ("lie", "cross-person", "f_stuck:L3"):
                md = IM.ds_median(H, ds, s, "martingale", "random", sc, 0.05)
                row += [c(m(ds, s, "martingale", "random", sc, "within10")), "never" if np.isinf(md) else c(md, 0, 1)]
            rows.append(row)
    o.table("T10_monitoring", "Continuous monitoring with a conformal test martingale, alpha = 0.05 (amendment 7)",
            pd.DataFrame(rows, columns=["Dataset", "System", "Clean: any false alarm %", "Per-clip alarm: any false alarm %",
                                        "Clean, recording order: any false alarm %", "Lie: detected within 10 clips %",
                                        "Lie: median delay (clips)", "Cross-person: within 10 %", "Cross-person: median delay",
                                        "Stuck sensor (level 3): within 10 %", "Stuck: median delay"]),
            "Streams of a person's clips in random order unless stated; the attack starts at a random point. Per-clip "
            "alarm = the B.1 alarm at alpha 0.05 applied to every clip of the stream. Median delay counts undetected "
            "streams as never detected ('never' when half or more are not detected).")


# ----------------------------------------------------------------- T11 spaced-apart monitoring (amendment 11, post hoc)
def t11(o):
    S = rd("iotj_monitor_spacing_summary.csv"); c = Cell("T11", "iotj_monitor_spacing.log")
    rows = []
    c.ds = "d3"
    for s in ("REV3", "confidence", "TMC_W", "ECML_W"):
        for g in (1, 2, 4, 8):
            for kind in ("recording", "random-matched"):
                o_ = f"{kind}|g{g}"
                if not ((S.system == s) & (S.order == o_)).any():
                    continue
                m = lambda sc, a, col: IM.m(S, "d3", s, "martingale", o_, sc, a, col)
                n = int(S[(S.system == s) & (S.order == o_) & (S.scenario == "clean") & np.isclose(S.alpha, 0.05)].n_streams.sum())
                UNPRINTED.append(("T11", "d3", str(n)))
                rows.append([fam(s), f"{g} s", "recording order" if kind == "recording" else "random order, same length",
                             str(n), c(m("clean", 0.05, "false_alarm")), c(m("clean", 0.10, "false_alarm")),
                             c(m("lie", 0.05, "within10")), c(m("lie", 0.05, "early"))])
    o.table("T11_spacing", "WearGait-PD monitoring with clips spaced g seconds apart (amendment 11, post hoc)",
            pd.DataFrame(rows, columns=["System", "Spacing g", "Stream", "Clean streams", "False alarms alpha 0.05 %",
                                        "False alarms alpha 0.10 %", "Lie detected within 10 clips %", "Early false alarm on lie streams %"]),
            "Post hoc: chosen after the recording-order result of T10. Random order, same length = the same streams "
            "shuffled, as a control. Streams shorter than 30 clips are left out. Clean streams = number of streams "
            "summed over folds (stored, not printed by the scorer). Guideline from the pre-set decision rule: space "
            "monitored clips at least 4 s apart.", col_format="llll" + "c" * 4)


# ----------------------------------------------------------------- T12 deployment cost (Part C, amendment 9)
def t12(o):
    C = rd("iotj_cost.csv"); D = rd("iotj_cost_dynfusion.csv")
    C["threads"], D["threads"] = C.threads.astype(str), D.threads.astype(str)
    c = Cell("T12", "iotj_cost.log")
    rows = []
    for ds in DS:
        c.ds = ds
        g = lambda f, comp, col="median_ms": f[(f.dataset == ds) & (f.component == comp) & (f.threads == "1")][col]
        one = lambda f, comp, col="median_ms": float(g(f, comp, col).iloc[0]) if len(g(f, comp, col)) else np.nan

        def size(f, comps):
            p = sum(one(f, k, "params") for k in comps); mac = sum(one(f, k, "gmacs") for k in comps)
            return [c(p / 1e6, 2, 1, check=False), c(mac, 4, 1, check=False)]
        parts = [k for k in C[C.dataset == ds].component.unique() if k.startswith("witness_")] + ["mi"]
        items = [("Main fused model (B4)", c(one(C, "TOTAL main model"), 2, 1), size(C, ["main"])),
                 ("Certificate additions (witnesses, MI, arithmetic)", c(one(C, "TOTAL certificate additions"), 2, 1), size(C, parts)),
                 ("REV3 certificate (main model + additions)", c(one(C, "TOTAL REV3 certificate"), 2, 1), ["--", "--"]),
                 ("REV3 certificate + backup models", c(one(C, "TOTAL REV3 certificate + backup"), 2, 1), ["--", "--"]),
                 ("TMC alone", c(one(C, "TOTAL TMC alone"), 2, 1), size(C, ["tmc"])),
                 ("QMF alone", c(one(D, "qmf"), 2, 1, log="iotj_cost_dynfusion.log"), size(D, ["qmf"])),
                 ("PDF alone", c(one(D, "pdf"), 2, 1, log="iotj_cost_dynfusion.log"), size(D, ["pdf"]))]
        if ds == "d2v":
            items.insert(2, ("Certificate additions, MI cache miss", c(one(C, "TOTAL certificate additions (MI cache miss)"), 2, 1),
                             ["--", "--"]))
        if ds != "d3":
            items += [("Video network, per clip", c(one(C, "TOTAL video per clip"), 2, 1), size(C, ["video"])),
                      ("REV3 certificate + video network", c(one(C, "TOTAL REV3 certificate + video"), 2, 1), ["--", "--"])]
        rows += [[DSNAME[ds], lab, ms] + sz for lab, ms, sz in items]
    o.table("T12_cost", "Cost per clip on the CPU, one thread (Part C; QMF and PDF from amendment 9)",
            pd.DataFrame(rows, columns=["Dataset", "Component", "Median ms per clip", "Parameters (millions)", "GMACs per clip"]),
            "Median of 1000 timed calls, one CPU thread (all-thread timings were not stable and are not reported). "
            "Video network: R(2+1)D-18 features, one view per clip on UTD-MHAD, 3.92 views per clip on MMAct (time per clip; "
            "parameters and GMACs per view). WearGait-PD has no video. Parameters and GMACs are stored by the cost "
            "scripts but not printed in their logs; the additions' sizes are the sums of their parts, made here.")


# ----------------------------------------------------------------- T13 QMF and PDF as baselines (amendment 9)
def t13(o):
    J = rd("iotj_dynfusion_journal_per_unit.csv").query("table == 'journal'")
    B = rd("iotj_dynfusion_benches_per_unit.csv"); X = rd("iotj_xswap_per_unit.csv"); A = rd("iotj_adapt_per_unit.csv")
    R = pd.concat([rd("iotj_conformal_rates.csv"), rd("iotj_dynfusion_conformal_rates.csv")], ignore_index=True)
    R = R[(R.calib == "matched") & (R.group == "s_swap") & (R.alpha == 0.05)]
    c = Cell("T13", "iotj_dynfusion_score.log")
    rows, rows_b = [], []
    for ds in DS:
        c.ds = ds
        st = rd(f"mi_{ds}_per_subject.csv").query("revision == 1")
        per = {"REV3": str_index(st[st.system == MAIN].set_index("subject"))}
        for e in EV[ds]:
            per[fam(e)] = str_index(st[st.system == f"{e.upper()} alone"].set_index("subject"))
        for mn in DYN[ds]:
            per[fam(mn)] = str_index(J[(J.dataset == ds) & (J.version == mn) & (J.revision == 1)].set_index("subject"))
        units = per["REV3"].index
        per = {k: v.loc[units] for k, v in per.items()}
        x, a, b = X[X.dataset == ds], A[A.dataset == ds], B[B.dataset == ds]
        cross = {"REV3": x.auroc_xdiff.mean(), **{fam(e): x[f"auroc_xdiff_{e}"].mean() for e in EV[ds]},
                 "QMF": b.QMF_auroc_xdiff.mean(), "PDF": b.PDF_auroc_xdiff.mean()}
        adapt = {"REV3": a, **{fam(e): a.rename(columns=lambda k, e=e: k[len(e) + 1:] if k.startswith(e + "_") else "_" + k)
                               for e in EV[ds]},
                 "QMF": b.rename(columns=lambda k: k[4:] if k.startswith("QMF_") else "_" + k),
                 "PDF": b.rename(columns=lambda k: k[4:] if k.startswith("PDF_") else "_" + k)}
        match = R[R.dataset == ds].assign(f=lambda r: r.system.map(fam)).groupby("f").alarm.mean()
        for s in ("REV3", "TMC", "ECML", "QMF", "PDF"):
            q = per[s]
            mlog = "iotj_conformal.log" if s in ("TMC", "ECML") else None
            rows.append([DSNAME[ds], s, c(q.acc_main_normal.mean()), c(q.lie_auroc.mean(), 3, 1), c(cross[s], 3, 1),
                         c(q.naming.mean()), c(q.acc_main_lie.mean()), c(q.acc_policy_lie.mean()),
                         c(q.acc_policy_normal.mean()), c(match[s], log=mlog),
                         c(adapt[s].auroc_adapt.mean(), 3, 1), c(adapt[s].success_adapt.mean())])
        o_ = per["REV3"]
        for s in ("QMF", "PDF"):
            q = per[s]
            rows_b.append([DSNAME[ds], f"REV3 minus {s}", c.diff(o_.lie_auroc - q.lie_auroc, 3, 1),
                           c.diff(o_.naming - q.naming), c.diff(o_.acc_policy_lie - q.acc_policy_lie),
                           c.diff(o_.acc_policy_normal - q.acc_policy_normal),
                           c.diff(o_.all_cov80_cert_policy - q.all_cov80_cert_policy)])
    o.table("T13_qmf_pdf", "QMF and PDF (dynamic late fusion, re-implemented) as baselines (amendment 9)",
            pd.DataFrame(rows, columns=["Dataset", "System", "Clean accuracy %", "Lie AUROC", "Cross-person AUROC",
                                        "Names the tampered sensor %", "Lie clips: system alone %",
                                        "Lie clips: after use / drop %", "Clean clips: after use / drop %",
                                        "Lies caught at matched 5% false alarms %", "Adaptive AUROC", "Adaptive success %"]),
            "REV3 row: the certificate on B4, so its 'alone' columns are B4's. Use / drop: each system's own naming rule "
            "and drop (QMF, PDF: drop the sensor that least supports the answer). Adaptive: each system attacked "
            "against its own score, alarm at alpha 0.05 (validation-calibrated).")
    o.table("T13b_qmf_pdf_differences", "REV3 minus QMF and PDF, paired over units",
            pd.DataFrame(rows_b, columns=["Dataset", "Comparison", "Lie AUROC", "Naming (points)",
                                          "Lie clips after use / drop (points)", "Clean clips after use / drop (points)",
                                          "Accuracy at 80% coverage (points)"]))


# ----------------------------------------------------------------- T14 the certificate on QMF and PDF (amendment 10)
def t14(o):
    J = rd("iotj_dynfusion_journal_per_unit.csv").query("table == 'journal'")
    O = rd("iotj_on_dynfusion_per_unit.csv"); Acc = rd("iotj_on_dynfusion_acc.csv"); At = rd("iotj_on_tmc_acc.csv")
    R = pd.concat([rd("iotj_on_dynfusion_rates.csv"), rd("iotj_conformal_rates.csv"), rd("iotj_dynfusion_conformal_rates.csv"),
                   rd("iotj_on_tmc_rates.csv")], ignore_index=True)
    R["system"] = R.system.map(lambda s: s if s.startswith("REV3") or s == "confidence" else fam(s))
    c = Cell("T14", "iotj_on_dynfusion_score.log")
    rows, rows_b, rows_c = [], [], []
    for ds in DS:
        c.ds = ds
        st = rd(f"mi_{ds}_per_subject.csv").query("revision == 1")
        ot = rd(f"mi_{ds}_on_{EV[ds][0]}_per_subject.csv").query("revision == 1")
        per = {"REV3 on B4": str_index(st[st.system == MAIN].set_index("subject")),
               "REV3 on TMC": str_index(ot[ot.system == MAIN].set_index("subject"))}
        for mn in DYN[ds]:
            f = fam(mn)
            per[f"{f} alone"] = str_index(J[(J.dataset == ds) & (J.version == mn) & (J.revision == 1)].set_index("subject"))
            per[f"REV3 on {f}"] = str_index(O[(O.dataset == ds) & (O.system == f"REV3 on {f}") & (O.revision == 1)].set_index("subject"))
        units = per["REV3 on B4"].index
        per = {k: v.loc[units] for k, v in per.items()}
        for s in ("REV3 on B4", "REV3 on TMC", "QMF alone", "REV3 on QMF", "PDF alone", "REV3 on PDF"):
            q = per[s]
            rows.append([DSNAME[ds], s, c(q.acc_main_normal.mean()), c(q.lie_auroc.mean(), 3, 1), c(q.naming.mean()),
                         c(q.acc_main_lie.mean()), c(q.acc_policy_lie.mean()), c(q.acc_policy_normal.mean()),
                         c(q.all_cov80_cert_policy.mean())])
        for f in ("QMF", "PDF"):
            on = per[f"REV3 on {f}"]
            for ref in (f"{f} alone", "REV3 on B4"):
                q = per[ref]
                rows_b.append([DSNAME[ds], f"REV3 on {f} minus {ref}", c.diff(on.lie_auroc - q.lie_auroc, 3, 1),
                               c.diff(on.naming - q.naming), c.diff(on.acc_policy_lie - q.acc_policy_lie),
                               c.diff(on.acc_policy_normal - q.acc_policy_normal),
                               c.diff(on.all_cov80_cert_policy - q.all_cov80_cert_policy)])
        rate = lambda s, g, cal, col="alarm": R[(R.dataset == ds) & (R.system == s) & (R.group == g) & (R.calib == cal)
                                                 & (R.alpha == 0.05)][col].mean()
        for s in ("REV3 on QMF", "QMF", "REV3 on PDF", "PDF", "REV3", "REV3 on TMC", "TMC"):
            acc = ["--"] * 4
            if s in ("REV3 on QMF", "REV3 on PDF"):
                a = Acc[(Acc.dataset == ds) & (Acc.system == s)]
                acc = [c(a[a.group == g][col].mean()) for g in ("adapt_random", "adapt_best") for col in ("acc_alone", "acc_policy")]
            elif s == "REV3 on TMC":
                a = At[At.dataset == ds]
                acc = [c(a[a.group == g][col].mean(), log="iotj_adapt_on_tmc.log")
                       for g in ("adapt_random", "adapt_best") for col in ("acc_tmc", "acc_policy")]
            label = s if s.startswith("REV3") else f"{s} alone"
            rows_c.append([DSNAME[ds], "REV3 on B4" if s == "REV3" else label, c(rate(s, "clean", "enroll")),
                           c(rate(s, "s_swap", "enroll")), c(rate(s, "s_swap", "matched")), c(rate(s, "adapt_best", "matched")),
                           c(rate(s, "adapt_best", "matched", "success")), c(rate(s, "adapt_best", "enroll", "success"))] + acc)
    o.table("T14_rev3_on_qmf_pdf", "The certificate fitted on QMF's and PDF's answers (amendment 10): lie bench",
            pd.DataFrame(rows, columns=["Dataset", "System", "Clean accuracy %", "Lie AUROC", "Names the tampered sensor %",
                                        "Lie clips: judged model alone %", "Lie clips: after use / drop %",
                                        "Clean clips: after use / drop %", "Accuracy at 80% coverage %"]),
            "'REV3 on X' = the REV3 certificate fitted on model X's answers; its 'alone' column is X's accuracy.")
    o.table("T14b_rev3_on_qmf_pdf_differences", "REV3 on QMF and on PDF, paired differences over units",
            pd.DataFrame(rows_b, columns=["Dataset", "Comparison", "Lie AUROC", "Naming (points)",
                                          "Lie clips after use / drop (points)", "Clean clips after use / drop (points)",
                                          "Accuracy at 80% coverage (points)"]))
    o.table("T14c_rev3_on_qmf_pdf_alarm", "The certificate on QMF and PDF: conformal alarm and the adaptive attacker",
            pd.DataFrame(rows_c, columns=["Dataset", "System", "Clean false alarms (enrol) %", "Lies caught (enrol) %",
                                          "Lies caught (matched) %", "Alarms on attacker's picks %", "Attack success %",
                                          "Attack success (enrol) %", "Random pick: alone %", "Random pick: after use / drop %",
                                          "Best pick: alone %", "Best pick: after use / drop %"]),
            "Alarm at alpha = 0.05; matched = 5% false alarms on clean clips (comparison only, not deployable); the attacker picks against the system shown. "
            "Last four columns: accuracy on attacked clips, judged model alone and after REV3 use / drop.")


# ----------------------------------------------------------------- T15 every graded prediction
def source_of(pid, header):
    """'=== Predictions (plan C1, C2; amendment 1: E1, E2, M1, M2)' -> 'plan' for C1, 'amendment 1' for E1.
    A prediction not listed by name takes the first part of the brackets (e.g. 'plan A.6', 'amendment 2')."""
    inside = re.search(r"\((.*)\)", header).group(1)
    parts = [x.strip() for x in inside.split(";")]
    for part in parts:
        ids = set()
        for a, i, j in re.findall(r"\b([A-Z])(\d)(?:-[A-Z]?(\d))?\b", part):
            ids.update(f"{a}{k}" for k in range(int(i), int(j or i) + 1))
        if pid in ids:
            return re.split(r"\b[A-Z]\d\b", part)[0].rstrip(" :,")
    return parts[0]


def t15(o):
    rows, counts = [], {}
    pat = re.compile(r"^\s+([A-Z]{1,2}\d+[a-z]?) (.*?)\s+->\s+(HELD|FAILED)\s*$")
    for log in EXPECTED_LINES:
        p = LOGS / log
        INPUTS.add(p)
        src, n = None, 0
        for line in p.read_text().splitlines():
            if line.startswith("=== Predictions") or line.startswith("=== Expectations"):
                src = line.strip("= ").strip()
                continue
            if line.startswith("==="):
                src = None
            m = pat.match(line) if src else None
            if m:
                n += 1
                rows.append([m.group(1), source_of(m.group(1), src), "yes" if "post hoc" in src.lower() else "no",
                             m.group(2), m.group(3), log])
        counts[log] = n
    df = pd.DataFrame(rows, columns=["ID", "Source", "Post hoc", "Prediction and result", "Verdict", "Log"])
    held = int((df.Verdict == "HELD").sum())
    o.table("T15_predictions", "Every graded prediction, with its verdict, parsed from the scorers' logs", df,
            f"{len(df)} graded lines: {held} held, {len(df) - held} failed. Failed predictions stay in the paper as failed.",
            col_format="lllp{0.5\\linewidth}ll")
    return counts


# ----------------------------------------------------------------- figures
def figures(o):
    import fig_common as FC
    import matplotlib.pyplot as plt
    FC.set_style()
    FULL_IN = 7.16                                    # IEEE two-column page width
    figdir = o.base / "figures"

    def frame(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # F1 alarm validity (B.1): per-unit clean false alarms against alpha, REV3
    R = rd("iotj_conformal_rates.csv")
    q = R[(R.system == "REV3") & (R.group == "clean")]
    fig, axs = plt.subplots(1, 3, figsize=(FULL_IN, 2.35), sharey=True, layout="constrained")
    for ax, ds in zip(axs, DS):
        u = q[q.dataset == ds].groupby(["calib", "alpha", "unit"]).alarm.mean().reset_index()
        for calib, col, mk, dx, lab in (("val", "#E69F00", "o", -0.003, "validation-calibrated"),
                                        ("enroll", "#0072B2", "s", 0.003, "enrolment-calibrated (own clips, up to 50)")):
            v = u[u.calib == calib]
            ax.scatter(v.alpha + dx, v.alarm, s=6, marker=mk, facecolor="none", edgecolor=col, linewidth=0.5, alpha=0.7)
            mm = v.groupby("alpha").alarm.mean()
            ax.plot(mm.index + dx, mm.values, color=col, marker=mk, ms=3.5, lw=1.0, label=lab)
        ax.plot([0, 0.21], [0, 0.21], color="black", lw=0.6, ls="--", label="false alarms = alpha")
        ax.set_xlim(0, 0.215); ax.set_xticks((0, 0.05, 0.10, 0.15, 0.20))
        ax.set_xticklabels(["0", "0.05", "0.10", "0.15", "0.20"])
        ax.set_title(f"{DSNAME[ds]} ({q[q.dataset == ds].unit.nunique()} {'folds' if ds == 'd3' else 'people'})", loc="left")
        ax.set_xlabel("Nominal level alpha"); frame(ax)
    axs[0].set_ylabel("Clean clips with an alarm")
    axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], ls="none", marker="o", mfc="none", mec="#7F7F7F", ms=3)],
               l + ["one unit (small open markers); lines: mean over units"], loc="outside upper center", ncol=4,
               frameon=False, handlelength=1.6)
    FC.save(fig, figdir / "F1_alarm_validity"); plt.close(fig)

    # F2 setup size (item 6): REV3 false alarms and lie detection against n_E, alpha 0.10
    S = rd("iotj_setup_summary.csv")
    fig, axs = plt.subplots(1, 3, figsize=(FULL_IN, 2.2), sharey=True, layout="constrained")
    for ax, ds in zip(axs, DS):
        b = S[(S.dataset == ds) & (S.part == "B1") & (S.name == "REV3") & np.isclose(S.level, 0.10) & S.reported]
        g = b.groupby("n_E")[["fa", "det"]].mean()
        ax.plot(g.index, g.det, color=COL["REV3"], marker="o", ms=3, lw=1.0, label="lies detected")
        ax.plot(g.index, g.fa, color="black", marker="s", ms=3, lw=1.0, label="clean false alarms")
        ax.axhline(0.10, color="black", lw=0.6, ls="--", label="alpha = 0.10")
        ax.set_ylim(0, 1.02); ax.set_xlabel("Clean setup clips per person, $n_E$"); frame(ax)
        ax.set_title(DSNAME[ds], loc="left")
    axs[0].set_ylabel("Share of clips"); axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False, handlelength=1.6)
    FC.save(fig, figdir / "F2_setup_size"); plt.close(fig)

    # F3 monitoring delays (item 7): share of lie streams detected within k clips, martingale, random order, alpha 0.05
    H = rd("iotj_monitor_streams.parquet")
    fig, axs = plt.subplots(1, 3, figsize=(FULL_IN, 2.2), sharey=True, layout="constrained")
    K = 30
    for ax, ds in zip(axs, DS):
        for s in [x for x in H[H.dataset == ds].system.unique()]:
            q = H[(H.dataset == ds) & (H.system == s) & (H.method == "martingale") & (H.order == "random")
                  & (H.scenario == "lie") & np.isclose(H.alpha, 0.05)]
            mix = np.zeros(IM.MAXD + 1)
            for u in q.unit.unique():
                gq = q[q.unit == u]
                h = np.zeros(IM.MAXD + 1); h[gq.delay.to_numpy()] = gq["count"].to_numpy()
                mix += h / h.sum()
            mix /= max(q.unit.nunique(), 1)
            ax.step(np.arange(1, K + 1), np.cumsum(mix[1:K + 1]), where="post", color=COL[fam(s)], lw=1.2 if s == "REV3" else 0.9,
                    label=fam(s) if fam(s) != "confidence" else "confidence (MSP)")
        ax.axvline(10, color="black", lw=0.5, ls=":")
        ax.set_xlim(1, K); ax.set_ylim(0, 1.02); ax.set_xlabel("Clips since the attack began"); frame(ax)
        ax.set_title(DSNAME[ds], loc="left")
    axs[0].set_ylabel("Lie streams detected"); axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False, handlelength=1.6)
    FC.save(fig, figdir / "F3_monitoring_delay"); plt.close(fig)

    # F4 spacing (amendment 11, post hoc): WearGait-PD clean-stream false alarms against the spacing g, alpha 0.05
    Sp = rd("iotj_monitor_spacing_summary.csv")
    fig, ax = plt.subplots(figsize=(FC.COLUMN_IN, 2.4), layout="constrained")
    gaps = (1, 2, 4, 8)
    for s in ("REV3", "TMC_W", "ECML_W", "confidence"):
        rec = [IM.m(Sp, "d3", s, "martingale", f"recording|g{g}", "clean", 0.05, "false_alarm") for g in gaps]
        ax.plot(gaps, rec, color=COL[fam(s)], marker="o", ms=3, lw=1.2 if s == "REV3" else 0.9,
                label=f"{fam(s) if fam(s) != 'confidence' else 'confidence (MSP)'}, recording order")
    ctrl = [IM.m(Sp, "d3", "REV3", "martingale", f"random-matched|g{g}", "clean", 0.05, "false_alarm") for g in gaps[1:]]
    ax.plot(gaps[1:], ctrl, color=COL["REV3"], marker="o", ms=3, lw=0.9, ls="--", mfc="white",
            label="REV3, same streams shuffled")
    ax.axhline(0.05, color="black", lw=0.6, ls=":", label="alpha = 0.05")
    ax.set_xscale("log", base=2); ax.set_xticks(gaps); ax.set_xticklabels([f"{g}" for g in gaps])
    ax.set_xlabel("Spacing between monitored clips, g (s)"); ax.set_ylabel("Clean streams with a false alarm")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{100 * y:.0f}%")); ax.set_ylim(0, None); frame(ax)
    ax.legend(loc="upper right", frameon=False, handlelength=1.8)
    FC.save(fig, figdir / "F4_spacing"); plt.close(fig)
    o.md += ["## Figures (figures/*.pdf for LaTeX, *.png at 600 dpi)", "",
             "- F1_alarm_validity (full page width): REV3's clean false-alarm rate against the nominal level alpha, "
             "validation- and enrolment-calibrated; small open markers = one unit, lines = mean over units (T4).",
             "- F2_setup_size (full page width): REV3 lie detection and clean false alarms at alpha = 0.10 against the "
             "number of clean setup clips per person (T9).",
             "- F3_monitoring_delay (full page width): share of lie streams detected within k clips of the attack's "
             "start; martingale, random order, alpha = 0.05; value at 10 clips = T10's 'within 10 clips'.",
             "- F4_spacing (one column, post hoc): WearGait-PD clean streams with a false alarm against the spacing g "
             "between monitored clips; recording order, and REV3 on the same streams shuffled (T11).", ""]
    return 4


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper/iotj"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    o = Out(a.out)
    for f in (t1, t2, t3, t4_t5, t6, t7, t8, t9, t10, t11, t12, t13, t14):
        f(o)
    counts = t15(o)
    nfig = 0 if a.no_figures else figures(o)

    res = run_checks()
    bad = [r for r in res if not r[4]]
    lines = ["# Check (a): every number printed in a table, looked for in its scorer's log (dataset part + shared lines)",
             f"# {len(res)} numbers looked for; {len(res) - len(bad)} found; {len(bad)} not found (listed first, for review)"]
    lines += [f"NOT FOUND {t} {DSNAME.get(d, '-')}: '{tok}' in {lg}" for t, d, lg, tok, ok in bad]
    lines += [f"found     {t} {DSNAME.get(d, '-')}: '{tok}' in {lg}" for t, d, lg, tok, ok in res if ok]
    lines += ["", f"# numbers not printed by any scorer (stored values or sums made here; not searched): {len(UNPRINTED)}"]
    lines += [f"unprinted {t} {DSNAME.get(d, '-')}: {tok}" for t, d, tok in UNPRINTED]
    total = sum(counts.values())
    ok_b = total == sum(EXPECTED_LINES.values()) and all(counts[k] == v for k, v in EXPECTED_LINES.items())
    lines += ["", f"# Check (b): graded prediction lines {total} (expected {sum(EXPECTED_LINES.values())}) -> "
                  f"{'OK' if ok_b else 'BAD'}"]
    lines += [f"{'ok ' if counts[k] == v else 'BAD'} {k}: {counts[k]} (expected {v})" for k, v in EXPECTED_LINES.items()]
    ref = FM.read_manifest(MANIFEST) if MANIFEST.exists() else None
    lines += ["", f"# Check (c): {len(INPUTS)} input files; manifest "
                  + (MANIFEST.relative_to(ROOT).as_posix() if ref is not None else "not written yet (re-run after freeze step F3)")]
    n_c = 0
    for p in sorted(INPUTS):
        rel = p.relative_to(ROOT).as_posix(); h = FM.sha(p)
        st = "" if ref is None else ("ok " if ref.get(rel, ("",))[0] == h else "BAD")
        n_c += st == "BAD"
        lines.append(f"{st} {h}  {rel}".strip())
    (Path(a.out) / "checks.txt").write_text("\n".join(lines) + "\n")
    o.md += ["## Checks", "", f"(a) {len(res)} printed numbers looked for in the scorers' logs: {len(bad)} not found. "
             f"{len(UNPRINTED)} numbers are not printed by any scorer.",
             f"(b) {total} graded prediction lines (expected {sum(EXPECTED_LINES.values())}): {'OK' if ok_b else 'BAD'}.",
             f"(c) {len(INPUTS)} input files; " + ("manifest not written yet." if ref is None else f"{n_c} differ from the manifest."), ""]
    (Path(a.out) / "NUMBERS.md").write_text("\n".join(o.md) + "\n")
    print(f"tables: {o.n_tables} | figures: {nfig} | check (a): {len(res)} looked for, {len(bad)} not found, "
          f"{len(UNPRINTED)} not printed by a scorer | check (b): {total} prediction lines, {'OK' if ok_b else 'BAD'} | "
          f"check (c): {len(INPUTS)} inputs, " + ("no manifest yet" if ref is None else f"{n_c} differ from the manifest"))
    for t, d, lg, tok, ok in bad[:40]:
        print(f"  NOT FOUND {t} {DSNAME.get(d, '-')}: '{tok}' in {lg}")
    if len(bad) > 40:
        print(f"  ... {len(bad) - 40} more in checks.txt")


if __name__ == "__main__":
    main()
