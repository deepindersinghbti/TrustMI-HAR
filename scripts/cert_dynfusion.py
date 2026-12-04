"""IoTJ amendment 9, scoring step 1: QMF and PDF on exactly the same clips and conditions as REV3, TMC and ECML.

No training. Same folds, parts (val / test), seeds and conditions as cert_evidential.py: the benches are built by
cert_conditions.conditions_for (the operators are deterministic, so every input is identical). Clean
log-probabilities are checked against each run's stored predictions (preds_<part>.parquet) before anything else.
One row per (method, seed, clip, condition); every signal is label-free (docs/plan_iotj_amend9_2026-12-03.md, s. 6):
  pred, msp        the method's fused answer and its probability
  conflict         mean pairwise 0.5 x L1 distance between the sensors' own softmax outputs
  spread           largest minus smallest fusion weight
  dw_w_<m>         sensor m's fusion weight (QMF: c_m / sum c, c = 0.1 x logsumexp; PDF: final softmax weight)
  dw_conf_<m>, dw_pred_<m>, dw_supp_<m>
                   sensor m's own confidence, answer, and probability for the fused answer
  dw_raw_<m>       QMF: c_m itself; PDF: predicted probability of the true class (Mono-Confidence)
  drop_pred_<m>    the fused answer with sensor m left out of the method's own fusion (QMF: the other sensors'
                   c_j f_j summed; PDF: Holo-Confidence, calibration and softmax recomputed over the others)
Labels (y, correct, donor_y) are stored only for scoring.

  python scripts/cert_dynfusion.py --dataset d1v2 [--conditions lies|xswap|adapt|faults|faults2] [--paper-settings]
Output: results/certificate/dynfusion_<dataset>_<folds>_s<seeds>[_paper][_<conditions>].parquet
"""
import argparse, itertools, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from cert_signals import CFG, run_dir, repro
from cert_score import auroc
from eval_operators import dataset_cls
from cert_conditions import conditions_for, conditions_suffix, parts_for, dataset_for, folds_for
from trustmi.models import dynfusion as DF
from trustmi.device import DEVICE, autocast

# run name -> (method, sensors in the order train.py used)
METHODS = dict(d1v2=dict(qmf=("qmf", ["video", "skel", "imu"]), pdf=("pdf", ["video", "skel", "imu"])),
               d2v=dict(qmf_s3=("qmf", ["watch", "phone", "video"]), pdf_s3=("pdf", ["watch", "phone", "video"])),
               d3=dict(qmf_w=("qmf", ["arms", "trunk", "legs"]), pdf_w=("pdf", ["arms", "trunk", "legs"])))
PAPER = dict(qmf="qmf_p", pdf="pdf_p")       # --paper-settings run names (UTD-MHAD only, plan section 2)
KINDS = ("lies", "xswap", "adapt", "faults", "faults2")


def load_dyn(run, method, mods, K):
    cfg = json.loads((run / "config.json").read_text())
    model = DF.DynamicLateFusion(mods, method, n_classes=K, d=cfg.get("d", 128), layers=cfg.get("layers", 2))
    ck = torch.load(run / "ckpt_best.pt", map_location="cpu", weights_only=False)
    sd = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    model.load_state_dict(sd)                    # strict: any mismatch stops here
    model.calibrate = True                       # PDF: the calibrated test-time fusion, as stored by train.py
    return model.to(DEVICE).eval()


@torch.no_grad()
def parts(model, x, lens=None, bs=256):
    """Each sensor's logits and (PDF) predicted true-class probability, in the same precision as train.py's
    evaluation (bf16 autocast; PDF's confidence predictor in float32, as in the model)."""
    n = len(next(iter(x.values())))
    lg, tc = [[] for _ in model.mods], []
    for a in range(0, n, bs):
        b = {m: v[a:a + bs].to(DEVICE) for m, v in x.items()}
        if lens is not None:
            b["len"] = lens[a:a + bs].to(DEVICE)
        with autocast():
            logits, feats = model.parts(b)
            if model.method == "pdf":
                tc.append(model.tcp_hat(feats, detach=False).float().cpu())
        for i, f in enumerate(logits):
            lg[i].append(f.float().cpu())
    return [torch.cat(o).double() for o in lg], (torch.cat(tc).double() if tc else None)


def fuse(method, logits, tcp, keep):
    """Fused logits and weights over the sensors in keep (indices); weights sum to 1."""
    f = [logits[i] for i in keep]
    if method == "qmf":
        c = torch.stack([DF.qmf_confidence(x) for x in f], 1)
        return DF.qmf_fuse(f, list(c.T)), c / c.sum(1, keepdim=True), c
    out, w = DF.pdf_fuse(f, tcp[:, keep], calibrate=True)
    return out, w, tcp[:, keep]


def signals(method, logits, tcp, mods):
    V = len(mods)
    out, w, raw = fuse(method, logits, tcp, list(range(V)))
    p = out.softmax(1).numpy()
    pred, ar = p.argmax(1), np.arange(len(p))
    P = [f.softmax(1).numpy() for f in logits]
    cols = dict(pred=pred, msp=p.max(1),
                conflict=np.mean([0.5 * np.abs(P[i] - P[j]).sum(1) for i, j in itertools.combinations(range(V), 2)], 0),
                spread=(w.max(1).values - w.min(1).values).numpy())
    for i, m in enumerate(mods):
        cols[f"dw_w_{m}"] = w[:, i].numpy()
        cols[f"dw_raw_{m}"] = raw[:, i].numpy()
        cols[f"dw_conf_{m}"] = P[i].max(1)
        cols[f"dw_pred_{m}"] = P[i].argmax(1)
        cols[f"dw_supp_{m}"] = P[i][ar, pred]
        cols[f"drop_pred_{m}"] = fuse(method, logits, tcp, [j for j in range(V) if j != i])[0].numpy().argmax(1)
    return cols, torch.log_softmax(out, 1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=METHODS, required=True)
    ap.add_argument("--folds", default="all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--conditions", choices=KINDS, default="lies")
    ap.add_argument("--paper-settings", action="store_true", help="read the _p runs (UTD-MHAD only)")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    C, dname = CFG[args.dataset], args.dataset
    K, M = C["n_classes"], METHODS[dname]
    if args.paper_settings:
        if dname != "d1v2":
            raise SystemExit("--paper-settings: the papers' settings were trained on UTD-MHAD (d1v2) only")
        M = {PAPER[k]: v for k, v in M.items()}
    folds = list(range(C["n_folds"])) if args.folds == "all" else [int(f) for f in args.folds.split(",")]
    folds = folds_for(args.conditions, dname, folds)
    seeds = [int(s) for s in args.seeds.split(",")]
    DS = dataset_cls(dname)
    attack = C.get("attack", C["sensors"])
    out_dir = ROOT / "results/certificate"; out_dir.mkdir(parents=True, exist_ok=True)
    tag = "all" if args.folds == "all" else "f" + "-".join(map(str, folds))
    suffix = ("_paper" if args.paper_settings else "") + conditions_suffix(args.conditions, True)
    out = out_dir / f"dynfusion_{dname}_{tag}_s{'-'.join(map(str, seeds))}{suffix}.parquet"
    rows, t0, nonpos = [], time.time(), 0

    for fold in folds:
        tr = DS(fold, "train")
        models = {(name, s): load_dyn(run_dir(dname, name, fold, s), meth, mods, K)
                  for name, (meth, mods) in M.items() for s in seeds}
        worst = 0.0
        for part in parts_for(args.conditions):
            ds = dataset_for(args.conditions, DS, dname, fold, part)
            base = {m: ds.x[m] for m in next(iter(M.values()))[1]}
            lens = ds.x["len"] if "len" in ds.x else None
            y = np.asarray(ds.y).astype(int)
            conds, gidx = conditions_for(args.conditions, dname, ds, tr, fold, attack, C["sensors"], True)
            subj = np.asarray(ds.subject)
            for cname, (repl, donor_y, avail, attacked) in conds.items():
                inp = dict(base); inp.update({k: torch.from_numpy(v) for k, v in repl.items()})
                for (name, s), mdl in models.items():
                    meth, mods = M[name]
                    logits, tcp = parts(mdl, inp, lens)
                    cols, logp = signals(meth, logits, tcp, mods)
                    if meth == "qmf":
                        nonpos += int((np.column_stack([cols[f"dw_raw_{m}"] for m in mods]).sum(1) <= 0).sum())
                    if cname == "clean":
                        ok, msg = repro(run_dir(dname, name, fold, s), part, logp, y)
                        if not ok:
                            print(f"fold {fold} {part} {name} seed {s}: {msg}")
                            raise SystemExit("clean outputs do not match the stored run: stop and paste this")
                        worst = max(worst, float(msg.split()[-1]))
                    rows.append(pd.DataFrame(dict(
                        fold=fold, part=part, seed=s, method=name, clip=gidx, condition=cname, y=y,
                        subject=subj, attacked=attacked, donor_y=donor_y, available=avail,
                        correct=cols["pred"] == y, **cols)))
        print(f"fold {fold:2d}: stored runs reproduced (worst |log-prob diff| {worst:.4f}) | {time.time() - t0:.0f} s")

    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(out, index=False)
    if nonpos:
        print(f"note: {nonpos} QMF rows have a total confidence <= 0, so their weights c_m / sum c are not shares")
    t = df[(df.part == "test") & df.available].copy()
    t["group"] = np.where(t.condition == "clean", "normal",
                          np.where(t.condition.str.startswith(("s_swap", "x_swap:")), "lie",
                                   np.where(t.condition.str.startswith("f_"), "fault", "other")))
    pd.set_option("display.width", 160)
    print(f"\nSANITY ({dname}, test part) -> {out.relative_to(ROOT)}")
    print(t.groupby(["method", "group"])[["correct", "msp", "conflict", "spread"]].mean().round(3).to_string())
    for name, g in t.groupby("method"):
        mods = np.array(M[name][1])
        lie = (g.group != "normal").to_numpy()
        a = {k: round(auroc(v.to_numpy(), lie), 3) for k, v in
             (("1-msp", 1 - g.msp), ("conflict", g.conflict), ("spread", g.spread))}
        L = g[lie & (g.attacked != "").to_numpy()]
        nm = round(float((mods[L[[f"dw_w_{m}" for m in mods]].to_numpy().argmin(1)] == L.attacked.to_numpy()).mean()), 3) \
            if len(L) else float("nan")
        print(f"{name}: rough pooled AUROC (all non-clean vs clean) {a} | naming by lowest weight {nm}")


if __name__ == "__main__":
    main()
