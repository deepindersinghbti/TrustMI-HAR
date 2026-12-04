"""IoTJ amendment 9, section 6: deployment cost per clip of QMF and PDF, measured exactly as iotj_cost.py (Part C,
amendment 8) measured B4, REV3, TMC and ECML. iotj_cost.py and its stored results are not changed.

Imports iotj_cost's machinery: fold-0 seed-0 checkpoints, CPU, float32, batch 1, no gradients; each component in its
own fresh Python process with 1 thread and with all threads; 50 warm-up + 1,000 timed calls cycling through 64
fold-0 test clips; peak-memory growth after the imports. Components: qmf, pdf, and tmc again as an ANCHOR: its new
median is compared with the stored one, so a machine that runs faster or slower today is visible (reported, not
corrected).
CHECKS (stop on failure): 1 strict checkpoint loads and float32 CPU answers agree with preds_test.parquet on >= 99%
of fold-0 test clips; 3 every component's peak memory growth is at least half of its weight size.
Totals use the stored iotj_cost.csv for the video network and REV3: "QMF / PDF alone", "+ video per clip".
Outputs: results/certificate/iotj_cost_dynfusion[_<tag>].csv
  TRUSTMI_DEVICE=cpu python scripts/iotj_cost_dynfusion.py --quick --tag quick     code check
  TRUSTMI_DEVICE=cpu python scripts/iotj_cost_dynfusion.py                         full run (machine otherwise idle)
"""
import os
os.environ["TRUSTMI_DEVICE"] = "cpu"
os.environ["TRUSTMI_AUTOCAST"] = "0"
import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import iotj_cost as IC

RES = IC.RES
DYN = {"d1v2": ("qmf", "pdf"), "d2v": ("qmf_s3", "pdf_s3"), "d3": ("qmf_w", "pdf_w")}
COMPS = ("qmf", "pdf", "tmc")                   # tmc = anchor against the stored Part C timing


def model_name(ds, comp):
    return dict(zip(("qmf", "pdf"), DYN[ds])).get(comp, IC.EVM[ds][0])


def load(ds, comp):
    import train
    from trustmi.models.dynfusion import DynamicLateFusion
    name = model_name(ds, comp)
    if comp == "tmc":
        return IC.load_classifier(ds, name)
    mods, n_cls = train.MODELS[name], train.DATASETS[ds]["n_classes"]
    m = DynamicLateFusion(mods, comp, n_classes=n_cls, d=128, layers=2)
    m.load_state_dict(torch.load(IC.run_dir(ds, name) / "ckpt_best.pt", map_location="cpu"))     # strict
    m.calibrate = True
    return m.eval(), mods


def child(spec):
    torch.set_grad_enabled(False)
    if spec["threads"] > 0:
        torch.set_num_threads(spec["threads"])
    import importlib, gc
    for name in ("train", "trustmi.models.fusion", "trustmi.models.evidential", "trustmi.models.dynfusion"):
        importlib.import_module(name)
    inp = torch.load(spec["inputs"], weights_only=False)
    gc.collect()
    reset_ok = IC._reset_peak()
    base = IC._status_kb("VmRSS")
    m, mods = load(spec["ds"], spec["comp"])
    n_params = sum(p.numel() for p in m.parameters())
    with torch.inference_mode():
        for i in range(spec["warmup"]):
            m(IC.batch_of(inp, mods, i % IC.K_CLIPS))
        ts = []
        for i in range(spec["calls"]):
            t = time.perf_counter()
            m(IC.batch_of(inp, mods, i % IC.K_CLIPS))
            ts.append(time.perf_counter() - t)
    peak, rss = IC._status_kb("VmHWM"), IC._status_kb("VmRSS")
    ts = np.array(ts) * 1000
    print("RESULT " + json.dumps(dict(median_ms=float(np.median(ts)), p90_ms=float(np.percentile(ts, 90)),
                                      peak_mb=(peak - base) / 1024 if reset_ok else float("nan"),
                                      rss_mb=(rss - base) / 1024, threads_used=torch.get_num_threads(),
                                      n_params=int(n_params), calls=spec["calls"])))


def time_component(ds, comp, threads, inputs, quick):
    spec = dict(ds=ds, comp=comp, threads=threads, inputs=str(inputs),
                warmup=5 if quick else 50, calls=20 if quick else 1000)
    r = subprocess.run([sys.executable, __file__, "--child", json.dumps(spec)], capture_output=True, text=True,
                       env=os.environ.copy())
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if r.returncode != 0 or not line:
        raise SystemExit(f"child failed for {ds} {comp} threads={threads}:\n{r.stderr[-3000:]}\nstop and paste this")
    return json.loads(line[0][7:])


def prepare(ds):
    """Fold-0 test clips, check 1 and FLOPs (as iotj_cost.prepare, for these components only)."""
    import train
    te = train.DATASETS[ds]["cls"](0, "test")
    X = {k: v for k, v in te.x.items() if k != "len"}
    lens = te.x.get("len")
    n, worst, flops = len(te.y), 1.0, {}
    for comp in COMPS:
        m, mods = load(ds, comp)
        inp = dict(X=X, len=lens)
        with torch.inference_mode():
            pred = torch.cat([m(IC.batch_of(inp, mods, a, 256)).argmax(-1) for a in range(0, n, 256)]).numpy()
        stored = pd.read_parquet(IC.run_dir(ds, model_name(ds, comp)) / "preds_test.parquet", columns=["pred"]).pred.to_numpy()
        agree = float(np.mean(pred == stored)) if len(stored) == n else 0.0
        worst = min(worst, agree)
        if agree < 0.99:
            raise SystemExit(f"check 1: {ds} {comp} agrees with the stored answers on {100 * agree:.1f}% < 99%: "
                             "stop and paste this")
        flops[comp] = IC.gflops(lambda: m(IC.batch_of(inp, mods, 0)))
    print(f"check 1 ({IC.DATASETS[ds]}): QMF, PDF and TMC load strictly and agree with their stored test answers on "
          f">= {100 * worst:.1f}% of {n} clips")
    inp = dict(X={k: v[:IC.K_CLIPS].clone() for k, v in X.items()}, len=None if lens is None else lens[:IC.K_CLIPS].clone())
    return inp, flops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--datasets", default="d1v2,d2v,d3")
    ap.add_argument("--quick", action="store_true", help="code check: 20 timed calls")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.child:
        return child(json.loads(args.child))
    torch.set_grad_enabled(False)
    stored = pd.read_csv(RES / "iotj_cost.csv")
    stored["threads"] = stored.threads.astype(str)
    t0, rows = time.time(), []
    tmp = Path(tempfile.mkdtemp(prefix="iotj_cost_dyn_"))
    for ds in args.datasets.split(","):
        inp, flops = prepare(ds)
        f = tmp / f"inputs_{ds}.pt"
        torch.save(inp, f)
        for comp in COMPS:
            for th, label in ((1, "1"), (0, "all")):
                r = time_component(ds, comp, th, f, args.quick)
                wmb = r["n_params"] * 4 / 2 ** 20
                if not np.isfinite(r["peak_mb"]) or (wmb >= 1 and r["peak_mb"] < 0.5 * wmb):          # check 3
                    raise SystemExit(f"check 3: {ds} {comp}: peak memory growth {r['peak_mb']:.1f} MB is below half "
                                     f"of its {wmb:.1f} MB of weights: stop and paste this")
                rows.append(dict(dataset=ds, component=comp if comp != "tmc" else "tmc_anchor", model=model_name(ds, comp),
                                 threads=label, threads_used=r["threads_used"], params=r["n_params"], weight_mb=wmb,
                                 gflops=flops[comp], gmacs=flops[comp] / 2, median_ms=r["median_ms"], p90_ms=r["p90_ms"],
                                 peak_mb=r["peak_mb"], rss_mb=r["rss_mb"], calls=r["calls"]))
                print(f"  {IC.DATASETS[ds]:12s} {comp:5s} threads {label:3s}: median {r['median_ms']:8.2f} ms  "
                      f"p90 {r['p90_ms']:8.2f} ms  peak +{r['peak_mb']:6.1f} MB  params {r['n_params']:,}  "
                      f"({time.time() - t0:.0f} s)", flush=True)
    D = pd.DataFrame(rows)
    if args.quick or args.tag:
        print("\nCODE CHECK (quick timings): not the paper's numbers")
    print("\n=== Per-clip cost (median ms, 1 thread | all threads); stored = iotj_cost.csv (Part C)")
    for ds in D.dataset.unique():
        q = D[D.dataset == ds]
        s = stored[stored.dataset == ds]
        g = lambda frame, c, th: float(frame[(frame.component == c) & (frame.threads == th)].median_ms.iloc[0]) \
            if len(frame[(frame.component == c) & (frame.threads == th)]) else np.nan
        print(f"\n{IC.DATASETS[ds]}")
        for th in ("1", "all"):
            anchor = g(q, "tmc_anchor", th) / g(s, "tmc", th)
            video = g(s, "TOTAL video per clip", th)
            line = [f"QMF {g(q, 'qmf', th):.2f}", f"PDF {g(q, 'pdf', th):.2f}", f"TMC stored {g(s, 'tmc', th):.2f}",
                    f"B4 stored {g(s, 'main', th):.2f}", f"REV3 certificate stored {g(s, 'TOTAL REV3 certificate', th):.2f}"]
            if np.isfinite(video) and video > 0:
                line += [f"QMF + video {g(q, 'qmf', th) + video:.1f}", f"PDF + video {g(q, 'pdf', th) + video:.1f}",
                         f"REV3 + video stored {g(s, 'TOTAL REV3 certificate + video', th):.1f}"]
            print(f"  threads {th:3s}: " + " | ".join(line) + f"   [TMC anchor today / stored = {anchor:.2f}]")
        for c in ("qmf", "pdf"):
            x = q[(q.component == c) & (q.threads == "1")].iloc[0]
            print(f"  {c.upper()}: {int(x.params):,} parameters ({x.weight_mb:.2f} MB), {x.gmacs:.4f} GMACs per clip, "
                  f"peak memory +{x.peak_mb:.1f} MB")
    suf = f"_{args.tag}" if args.tag else ""
    D.to_csv(RES / f"iotj_cost_dynfusion{suf}.csv", index=False)
    print(f"\nsaved: results/certificate/iotj_cost_dynfusion{suf}.csv   total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
