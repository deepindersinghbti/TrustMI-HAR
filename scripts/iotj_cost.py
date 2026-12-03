"""IoTJ Part C (docs/plan_iotj_amend8_2026-12-03.md, incl. section 6): deployment cost per clip on the CPU.

Components (fold 0, seed 0 checkpoints; float32; batch 1; no gradients):
  video        frozen R(2+1)D-18 (Kinetics-400) as in scripts/extract_video_features_v2.py, one camera view;
               MMAct per clip = one view x the mean number of views (n_views in mmact_video_r2plus1d18_v2.npz)
  main         b4 / b4s3 / b4w            witness_<s>  b1_<s>            backup_<s>  configs/backups.json
  mi           MI_<ds>_own matcher + 64-clip bank (scripts/cert_mi.py); MMAct also mi_miss (bank re-embedded)
  arith        REV3 signals + logistic + conformal p-value + martingale step + pair naming (numpy)
  tmc, ecml    the literature baselines
Each component is timed in its own fresh Python process (--child) with 1 thread and with all threads: 50 warm-up +
1,000 timed calls (video 5 + 100), cycling through 64 fold-0 test clips. Memory: after imports and inputs the child
resets its peak resident memory (Linux /proc/self/clear_refs, 5) and reports the growth of the peak (peak_mb) and of
the resident memory left after the run (rss_mb). (The quick run of 3 Dec showed that the lifetime peak, ru_maxrss,
was set by the imports and hid small models; check 3 now guards against that.)
CHECKS (stop on failure): 1 strict checkpoint loads; float32 CPU answers agree with preds_test.parquet on >= 99% of
fold-0 test clips; MI matcher's pointwise MI on fold-0 seed-0 clean test clips has Spearman >= 0.99 with the stored
file; 2 GFLOPs / 2 of R(2+1)D-18 at 16 x 112 x 112 within 5% of torchvision's listed "_ops" (multiply-adds);
3 every component's peak memory growth is at least half of its weight size (the measurement works).
Outputs: results/certificate/iotj_cost[_<tag>].csv, iotj_cost_env[_<tag>].json. Grades K1-K3.
  TRUSTMI_DEVICE=cpu python scripts/iotj_cost.py --quick --tag quick     smoke run (code check)
  TRUSTMI_DEVICE=cpu python scripts/iotj_cost.py                         full run (machine otherwise idle)
"""
import os
os.environ["TRUSTMI_DEVICE"] = "cpu"                  # the CPU, in float32, whatever the caller set
os.environ["TRUSTMI_AUTOCAST"] = "0"
import argparse, json, platform, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
RES = ROOT / "results/certificate"
DATASETS = {"d1v2": "UTD-MHAD", "d2v": "MMAct", "d3": "WearGait-PD"}
MAIN = {"d1v2": "b4", "d2v": "b4s3", "d3": "b4w"}
EVM = {"d1v2": ("tmc", "ecml"), "d2v": ("tmc_s3", "ecml_s3"), "d3": ("tmc_w", "ecml_w")}
VIDEO_W = {"d1v2": 149, "d2v": 199}
MM_VIDEO = ROOT / "data/features/mmact_video_r2plus1d18_v2.npz"
K_CLIPS = 64
FULL_MI = "all_s0-1-2"


# ---------------------------------------------------------------- components
def run_dir(ds, model):
    return ROOT / "runs" / f"BASE_{ds}_{model}_loso_f00_s0"


def load_classifier(ds, model):
    import train
    from trustmi.models.fusion import FusionTransformer
    from trustmi.models.evidential import EvidentialLateFusion
    mods, n_cls = train.MODELS[model], train.DATASETS[ds]["n_classes"]
    method = model.split("_")[0]
    if method in train.EVIDENTIAL:
        m = EvidentialLateFusion(mods, method, n_classes=n_cls, d=128, layers=2, anneal_epochs=1)
    else:
        m = FusionTransformer(mods, n_classes=n_cls, d=128, layers=2)
    m.load_state_dict(torch.load(run_dir(ds, model) / "ckpt_best.pt", map_location="cpu"))      # strict
    return m.eval(), mods


def load_mi(ds):
    from train_mi import build_model, run_name, MODS
    mods = MODS[ds]
    m = build_model(ds, "own", 0, 0, mods, torch.device("cpu"))
    m.load_state_dict(torch.load(ROOT / "runs" / run_name(ds, "own", 0, 0) / "ckpt_best.pt", map_location="cpu"))
    return m.eval(), mods


def load_video():
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18
    w = R2Plus1D_18_Weights.KINETICS400_V1
    return r2plus1d_18(weights=w).eval(), w


def video_tokens(net, x):
    """Exactly the extraction's forward: stem, layer1-4, spatial mean -> (B, T', 512) tokens and pooled."""
    y = net.layer4(net.layer3(net.layer2(net.layer1(net.stem(x)))))
    t = y.mean(dim=(3, 4)).transpose(1, 2)
    return t, t.mean(dim=1)


def batch_of(inp, mods, i, n=1):
    b = {m: inp["X"][m][i:i + n] for m in mods}
    if inp["len"] is not None:
        b["len"] = inp["len"][i:i + n]
    return b


class Arith:
    """REV3's per-clip arithmetic with numpy, on inputs of the real sizes (values do not change the cost)."""
    def __init__(self, n_cls, seed=0):
        r = np.random.default_rng(seed)
        self.logits = r.normal(size=(K_CLIPS, 4, n_cls))           # main + three witnesses
        self.pmi = r.normal(size=(K_CLIPS, 3))
        self.setup = np.sort(r.normal(size=50))
        self.pair_setup = np.sort(r.normal(size=(3, 50)), axis=1)
        self.w, self.mu, self.sd = r.normal(size=5), r.normal(size=4), r.random(4) + 0.5
        self.pw = r.normal(size=(3, 4))
        self.kap = np.array([0.05, 0.1, 0.2, 0.5, 1.0])
        self.C = np.full(5, 0.2)
        self.th = r.random(K_CLIPS)

    def __call__(self, i):
        z = self.logits[i]
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        main, wit = p[0], p[1:]
        pred = int(main.argmax())
        msp = main[pred]
        mix = wit.mean(0)
        js = float(np.mean([(w * np.log((w + 1e-12) / (mix + 1e-12))).sum() for w in wit]))
        support = wit[:, pred]
        s4 = -self.pmi[i].min()
        x = (np.array([1 - msp, js, 1 - support.min(), s4]) - self.mu) / self.sd
        score = self.w[0] + self.w[1:] @ x                                       # REV3 lie score
        ge = 50 - np.searchsorted(self.setup, score, side="left")
        pval = (1 + ge) / 51                                                     # conformal alarm
        self.C = (1 - 0.01) * self.C + 0.01 * self.C.sum() / 5                   # martingale step
        self.C = self.C * self.kap * max(pval * self.th[i], 1e-12) ** (self.kap - 1)
        preds = wit.argmax(1)
        conf = wit.max(1)
        pv = []
        for k, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):                     # pair scores for naming
            dis = float(preds[a] != preds[b])
            f = np.array([1.0, -self.pmi[i, k], dis, dis * min(conf[a], conf[b])])
            s = self.pw[k] @ f
            pv.append((1 + 50 - np.searchsorted(self.pair_setup[k], s, side="left")) / 51)
        rej = np.array(pv) <= 0.05
        named = [m for m, mine, other in ((0, (0, 1), 2), (1, (0, 2), 1), (2, (1, 2), 0))
                 if rej[list(mine)].all() and not rej[other]]
        return score, pval, self.C.sum(), named


def build(comp, ds, inp):
    """(call(i), n_params) for one component; models stay in eval mode."""
    if comp == "video":
        net, _ = load_video()
        g = torch.Generator().manual_seed(0)
        x = torch.randn(1, 3, 32, 112, VIDEO_W[ds], generator=g)
        return (lambda i: video_tokens(net, x)), sum(p.numel() for p in net.parameters())
    if comp == "arith":
        import train
        a = Arith(train.DATASETS[ds]["n_classes"])
        return a, 0
    if comp in ("mi", "mi_miss"):
        import cert_mi
        m, mods = load_mi(ds)
        bank = cert_mi.Bank(m, inp["Xb"], mods, inp["lens_b"])
        if inp["len"] is not None and comp == "mi":
            for L in inp["len"].tolist():
                bank.at_length(int(L))                                          # cache hit for every clip

        def call(i):
            if comp == "mi_miss":
                bank.cache.clear()                                              # a length not seen before
            lens = inp["len"][i:i + 1] if inp["len"] is not None else None
            return cert_mi.clip_mi(m, {k: inp["X"][k][i:i + 1] for k in mods}, mods, bank, lens)
        return call, sum(p.numel() for p in m.parameters())
    model = {"main": MAIN[ds], "tmc": EVM[ds][0], "ecml": EVM[ds][1]}.get(comp)
    if model is None:
        kind, sensor = comp.split("_", 1)
        model = f"b1_{sensor}" if kind == "witness" else json.load(open(ROOT / "configs/backups.json"))[ds][sensor]
    m, mods = load_classifier(ds, model)
    return (lambda i: m(batch_of(inp, mods, i))), sum(p.numel() for p in m.parameters())


def components(ds):
    import train
    sens = [m for m in train.MODELS[MAIN[ds]]]
    out = ["main"] + [f"witness_{s}" for s in sens] + ["mi"] + (["mi_miss"] if ds == "d2v" else []) + \
          ["arith"] + [f"backup_{s}" for s in sens] + ["tmc", "ecml"]
    return (["video"] if ds in VIDEO_W else []) + out


# ---------------------------------------------------------------- child process: time one component
def _status_kb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return int(line.split()[1])
    return None


def _reset_peak():
    """Reset this process's peak resident memory (VmHWM) to its current value (Linux: clear_refs 5)."""
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


def child(spec):
    torch.set_grad_enabled(False)
    if spec["threads"] > 0:
        torch.set_num_threads(spec["threads"])
    import importlib                                    # every import before the memory baseline
    for name in ("train", "cert_mi", "train_mi", "trustmi.models.fusion", "trustmi.models.evidential",
                 "torchvision.models.video"):
        importlib.import_module(name)
    inp = torch.load(spec["inputs"], weights_only=False)
    import gc
    gc.collect()
    reset_ok = _reset_peak()
    base = _status_kb("VmRSS")
    call, n_params = build(spec["comp"], spec["ds"], inp)
    with torch.inference_mode():
        for i in range(spec["warmup"]):
            call(i % K_CLIPS)
        ts = []
        for i in range(spec["calls"]):
            t = time.perf_counter()
            call(i % K_CLIPS)
            ts.append(time.perf_counter() - t)
    peak, rss = _status_kb("VmHWM"), _status_kb("VmRSS")
    ts = np.array(ts) * 1000
    print("RESULT " + json.dumps(dict(median_ms=float(np.median(ts)), p90_ms=float(np.percentile(ts, 90)),
                                      peak_mb=(peak - base) / 1024 if reset_ok else float("nan"),
                                      rss_mb=(rss - base) / 1024, threads_used=torch.get_num_threads(),
                                      n_params=int(n_params), calls=spec["calls"])))


def time_component(ds, comp, threads, inputs, quick):
    heavy = comp == "video"
    spec = dict(ds=ds, comp=comp, threads=threads, inputs=str(inputs),
                warmup=(1 if heavy else 5) if quick else (5 if heavy else 50),
                calls=(2 if heavy else 20) if quick else (100 if heavy else 1000))
    r = subprocess.run([sys.executable, __file__, "--child", json.dumps(spec)], capture_output=True, text=True,
                       env=os.environ.copy())
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if r.returncode != 0 or not line:
        raise SystemExit(f"child failed for {ds} {comp} threads={threads}:\n{r.stderr[-3000:]}\nstop and paste this")
    return json.loads(line[0][7:])


# ---------------------------------------------------------------- checks and FLOPs (parent)
def gflops(fn):
    from torch.utils.flop_counter import FlopCounterMode
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


def check_flop_counter():
    net, w = load_video()
    ops = w.meta.get("_ops")
    if ops is None:
        raise SystemExit("check 2: torchvision lists no '_ops' for R(2+1)D-18 here: stop and paste this")
    g = gflops(lambda: video_tokens(net, torch.zeros(1, 3, 16, 112, 112)))
    if abs(g / 2 - ops) / ops > 0.05:
        raise SystemExit(f"check 2: counted {g / 2:.2f} GMACs vs torchvision's {ops:.2f}: stop and paste this")
    print(f"check 2: R(2+1)D-18 at 16 x 112 x 112: {g / 2:.2f} GMACs counted vs {ops:.2f} listed by torchvision")


def prepare(ds):
    """Fold-0 test data, check 1, FLOPs, and the inputs file for the children."""
    import train, cert_mi
    from eval_operators import dataset_cls
    from scipy.stats import spearmanr
    te = train.DATASETS[ds]["cls"](0, "test")
    X = {k: v for k, v in te.x.items() if k != "len"}
    lens = te.x.get("len")
    n = len(te.y)
    worst = 1.0
    flops = {}
    for comp in components(ds):
        if comp in ("video", "arith", "mi", "mi_miss"):
            continue
        model = {"main": MAIN[ds], "tmc": EVM[ds][0], "ecml": EVM[ds][1]}.get(comp)
        if model is None:
            kind, sensor = comp.split("_", 1)
            model = f"b1_{sensor}" if kind == "witness" else json.load(open(ROOT / "configs/backups.json"))[ds][sensor]
        m, mods = load_classifier(ds, model)
        inp = dict(X=X, len=lens)
        with torch.inference_mode():
            pred = torch.cat([m(batch_of(inp, mods, a, 256)).argmax(-1) for a in range(0, n, 256)]).numpy()
        stored = pd.read_parquet(run_dir(ds, model) / "preds_test.parquet", columns=["pred"]).pred.to_numpy()
        if len(stored) != n:
            raise SystemExit(f"check 1: {ds} {model}: {n} test clips vs {len(stored)} stored: stop and paste this")
        agree = float(np.mean(pred == stored))
        worst = min(worst, agree)
        if agree < 0.99:
            raise SystemExit(f"check 1: {ds} {model} agrees with the stored answers on {100 * agree:.1f}% < 99%: "
                             "stop and paste this")
        flops[comp] = gflops(lambda: m(batch_of(inp, mods, 0)))
    print(f"check 1 ({DATASETS[ds]}): every classifier loads strictly and agrees with its stored test answers on "
          f">= {100 * worst:.1f}% of {n} clips")
    # MI matcher: bank exactly as cert_mi.main, then compare with the stored clean pointwise MI
    tr = dataset_cls(ds)(0, "train")
    m, mods = load_mi(ds)
    bidx = torch.as_tensor(np.random.default_rng(cert_mi.BANK_SEED + 0).choice(len(tr.y), cert_mi.BANK_K, replace=False))
    Xb = {k: tr.x[k][bidx] for k in mods}
    lens_b = tr.x["len"][bidx] if "len" in tr.x else None
    bank = cert_mi.Bank(m, Xb, mods, lens_b)
    with torch.inference_mode():
        cols = cert_mi.clip_mi(m, {k: X[k] for k in mods}, mods, bank, lens)
    ref = pd.read_parquet(RES / f"mi_{ds}_own_{FULL_MI}.parquet",
                          filters=[("fold", "==", 0), ("seed", "==", 0), ("part", "==", "test"),
                                   ("condition", "==", "clean")])
    ref = ref.set_index("clip").reindex(np.asarray(te.idx))
    pcols = [c for c in cols if c.startswith("pmi_")]
    if ref[pcols].isna().any().any():
        raise SystemExit(f"check 1: {ds}: stored MI rows do not match the fold-0 test clips: stop and paste this")
    rho = min(spearmanr(cols[c], ref[c].to_numpy()).statistic for c in pcols)
    if rho < 0.99:
        raise SystemExit(f"check 1: {ds}: MI matcher Spearman {rho:.4f} < 0.99 with the stored values: stop and paste this")
    print(f"check 1 ({DATASETS[ds]}): MI matcher loads strictly; pointwise MI Spearman >= {rho:.4f} with the stored values")
    inp = dict(X={k: v[:K_CLIPS].clone() for k, v in X.items()}, len=None if lens is None else lens[:K_CLIPS].clone(),
               Xb=Xb, lens_b=lens_b)
    bank_k = cert_mi.Bank(m, Xb, mods, lens_b)
    if lens is not None:
        bank_k.at_length(int(inp["len"][0]))                                    # cache hit, as timed
    flops["mi"] = gflops(lambda: cert_mi.clip_mi(m, {k: inp["X"][k][:1] for k in mods}, mods, bank_k,
                                                 None if lens is None else inp["len"][:1]))
    if ds == "d2v":
        flops["mi_miss"] = gflops(lambda: (bank_k.cache.clear(), cert_mi.clip_mi(
            m, {k: inp["X"][k][:1] for k in mods}, mods, bank_k, inp["len"][:1])))
    if ds in VIDEO_W:
        net, _ = load_video()
        flops["video"] = gflops(lambda: video_tokens(net, torch.zeros(1, 3, 32, 112, VIDEO_W[ds])))
    flops["arith"] = 0.0
    views = float(np.load(MM_VIDEO)["n_views"].mean()) if ds == "d2v" else 1.0
    return inp, flops, views


# ---------------------------------------------------------------- totals and predictions
def totals(df, ds, views):
    rows = []
    for th in df.threads.unique():
        q = df[(df.dataset == ds) & (df.threads == th)].set_index("component")
        g = lambda c: float(q.loc[c, "median_ms"]) if c in q.index else 0.0
        wit = sum(g(c) for c in q.index if c.startswith("witness_"))
        backup = max([g(c) for c in q.index if c.startswith("backup_")], default=0.0)
        cert_add = wit + g("mi") + g("arith")
        video = g("video") * views
        for name, v in (("main model", g("main")), ("certificate additions", cert_add),
                        ("REV3 certificate", g("main") + cert_add), ("REV3 certificate + backup", g("main") + cert_add + backup),
                        ("TMC alone", g("tmc")), ("video per clip", video),
                        ("REV3 certificate + video", g("main") + cert_add + video), ("TMC + video", g("tmc") + video)):
            rows.append(dict(dataset=ds, component=f"TOTAL {name}", threads=th, median_ms=v))
        if "mi_miss" in q.index:
            rows.append(dict(dataset=ds, component="TOTAL certificate additions (MI cache miss)", threads=th,
                             median_ms=wit + g("mi_miss") + g("arith")))
    return rows


def predictions(T):
    def v(ds, name, th="1"):
        q = T[(T.dataset == ds) & (T.component == f"TOTAL {name}") & (T.threads == th)]
        return float(q.median_ms.iloc[0]) if len(q) else np.nan
    print("\n=== Predictions (amendment 8: K1-K3; one thread)")
    cells, ok = [], True
    for ds in ("d1v2", "d2v"):
        if ds in T.dataset.unique():
            share = v(ds, "video per clip") / v(ds, "REV3 certificate + video")
            ok &= share > 0.8
            cells.append(f"{DATASETS[ds]} {100 * share:.1f}%")
    print("  K1 video network > 80% of the REV3 pipeline: " + ", ".join(cells) + f"  -> {'HELD' if ok else 'FAILED'}")
    cells, ok = [], True
    for ds in T.dataset.unique():
        r = v(ds, "certificate additions") / v(ds, "main model")
        ok &= r <= 3
        cells.append(f"{DATASETS[ds]} {r:.2f}x")
    print("  K2 certificate additions <= 3x the main model: " + ", ".join(cells) + f"  -> {'HELD' if ok else 'FAILED'}")
    if "d3" in T.dataset.unique():
        x = v("d3", "REV3 certificate + backup")
        print(f"  K3 WearGait-PD whole pipeline < 50 ms per clip: {x:.1f} ms  -> {'HELD' if x < 50 else 'FAILED'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--datasets", default="d1v2,d2v,d3")
    ap.add_argument("--quick", action="store_true", help="smoke run: 20 timed calls (video 2)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.child:
        return child(json.loads(args.child))
    torch.set_grad_enabled(False)
    t0 = time.time()
    check_flop_counter()
    rows, tot = [], []
    tmp = Path(tempfile.mkdtemp(prefix="iotj_cost_"))
    for ds in args.datasets.split(","):
        inp, flops, views = prepare(ds)
        f = tmp / f"inputs_{ds}.pt"
        torch.save(inp, f)
        for comp in components(ds):
            for th, label in ((1, "1"), (0, "all")):
                r = time_component(ds, comp, th, f, args.quick)
                wmb = r["n_params"] * 4 / 2 ** 20
                if not np.isfinite(r["peak_mb"]) or (wmb >= 1 and r["peak_mb"] < 0.5 * wmb):     # check 3
                    raise SystemExit(f"check 3: {ds} {comp}: peak memory growth {r['peak_mb']:.1f} MB is below half "
                                     f"of its {wmb:.1f} MB of weights; the memory measurement is not working: "
                                     "stop and paste this")
                rows.append(dict(dataset=ds, component=comp, threads=label, threads_used=r["threads_used"],
                                 params=r["n_params"], weight_mb=r["n_params"] * 4 / 2 ** 20,
                                 gflops=flops.get(comp, np.nan), gmacs=flops.get(comp, np.nan) / 2,
                                 median_ms=r["median_ms"], p90_ms=r["p90_ms"], peak_mb=r["peak_mb"], rss_mb=r["rss_mb"],
                                 calls=r["calls"],
                                 note=f"one view; {views:.2f} views per clip" if comp == "video" else ""))
                print(f"  {DATASETS[ds]:12s} {comp:16s} threads {label:3s}: median {r['median_ms']:9.2f} ms  "
                      f"p90 {r['p90_ms']:9.2f} ms  peak +{r['peak_mb']:7.1f} MB  ({time.time() - t0:.0f} s)", flush=True)
        df = pd.DataFrame(rows)
        tot += totals(df, ds, views)
    D, T = pd.DataFrame(rows), pd.DataFrame(tot)
    out = pd.concat([D, T], ignore_index=True)
    if args.quick or args.tag:
        print("\nCODE CHECK (quick timings): not the paper's numbers")
    print("\n=== Per-clip totals (median ms; 1 thread | all threads)")
    for ds in T.dataset.unique():
        q = T[T.dataset == ds].pivot(index="component", columns="threads", values="median_ms")
        print(f"\n{DATASETS[ds]}\n" + q.round(2).to_string())
    predictions(T)
    suf = f"_{args.tag}" if args.tag else ""
    out.to_csv(RES / f"iotj_cost{suf}.csv", index=False)
    env = dict(cpu=next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), ""),
               logical_cpus=os.cpu_count(), torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
               torch_threads_default=torch.get_num_threads(), dtype="float32", device="cpu", quick=args.quick)
    (RES / f"iotj_cost_env{suf}.json").write_text(json.dumps(env, indent=2))
    print(f"\nsaved: results/certificate/iotj_cost{suf}.csv, iotj_cost_env{suf}.json   total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
