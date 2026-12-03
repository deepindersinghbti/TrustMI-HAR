"""IoTJ amendment 9, check 1: our QMF / PDF (src/trustmi/models/dynfusion.py) against the official code.

The official functions and classes are taken from their source files with ast and run unchanged (their heavy
imports, BERT / torchvision datasets, are never executed); only the sensor networks are replaced by stand-ins
that return given logits and features. Needs the official repos at the pinned commits:
  ~/ext/QMF @ fe6c4c6   RGBD-scene-recognition/models/QMF.py (forward), train_QMF_nyud2.py (rank_loss),
                        utils/crl_utils.py (History)
  ~/ext/PDF @ 8648674   src/models/latefusion_pdf.py (forward, 'pdf_train' and 'pdf_test')
Checks (tolerance 1e-5, float64 where the official code allows):
  Q1  two sensors: confidences and fused logits equal QMF.forward
  Q2  two sensors, three consecutive batches: rank loss and History equal the official ones; on the first batch the
      official loss is NaN with a zero gradient, ours is 0 with the same zero gradient (deviation D1)
  P1  two sensors: 'pdf_train' fused logits and 'pdf_test' fused logits and weights equal the official forward
  P2  three sensors: Holo-Confidence and the calibration factor equal a direct evaluation of Eqs. 5, 26, 27
  L   the model's loss runs on random clips for both methods and gives a finite value with gradients
Usage: python scripts/check_dynfusion_equivalence.py [--ext ~/ext]
"""
import argparse, ast, subprocess, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trustmi.models import dynfusion as DF

PIN = dict(QMF="fe6c4c6", PDF="8648674")
TOL = 1e-5


def grab(path, names, ns):
    """Execute only the named top-level defs / classes of an official file, in namespace ns."""
    tree = ast.parse(Path(path).read_text())
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in keep} == set(names), f"{path}: missing {set(names) - {n.name for n in keep}}"
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return [ns[n] for n in names]


def close(a, b, what):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    err = (a - b).abs().max().item()
    ok = err <= TOL * max(1.0, b.abs().max().item())
    print(f"  {'ok  ' if ok else 'FAIL'} {what}: max abs diff {err:.2e}")
    return ok


class Given(nn.Module):
    """Stand-in sensor network: returns whatever it was given (logits, or (logits, feature) for PDF)."""
    def __init__(self):
        super().__init__()
        self.out = None

    def forward(self, *a):
        return self.out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", default=str(Path.home() / "ext"))
    args = ap.parse_args()
    ext = Path(args.ext).expanduser()
    for name, sha in PIN.items():
        head = subprocess.check_output(["git", "-C", str(ext / name), "rev-parse", "--short=7", "HEAD"], text=True).strip()
        assert head == sha, f"{name} is at {head}, expected {sha}"
    print(f"official repos at the pinned commits: QMF {PIN['QMF']}, PDF {PIN['PDF']}")
    # the official History / rank code calls .cuda() on new tensors; on a CPU-only machine make that a no-op
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *a, **k: self
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(0)
    ok = True
    B, K = 32, 27

    # ------------------------------------------------------------------ QMF
    q = ext / "QMF/RGBD-scene-recognition"
    ns = dict(torch=torch, nn=nn, F=F, np=np)
    QMF, = grab(q / "models/QMF.py", ["QMF"], ns)
    rank_loss_off, = grab(q / "train_QMF_nyud2.py", ["rank_loss"], ns)
    History_off, = grab(q / "utils/crl_utils.py", ["History"], ns)

    print("Q1 QMF fusion, two sensors")
    off = QMF.__new__(QMF)
    nn.Module.__init__(off)
    off.rgbenc, off.depthenc = nn.Identity(), nn.Identity()
    off.clf_rgb, off.clf_depth = nn.ModuleList(), nn.ModuleList()      # empty heads: the inputs ARE the logits
    f_rgb, f_dep = (3 * torch.randn(B, K, generator=g, dtype=torch.float64) for _ in range(2))
    o_fused, o_rgb, o_dep, o_crgb, o_cdep = off(f_rgb, f_dep)
    c = [DF.qmf_confidence(f_rgb), DF.qmf_confidence(f_dep)]
    ok &= close(c[0], o_crgb[:, 0], "confidence, sensor 1")
    ok &= close(c[1], o_cdep[:, 0], "confidence, sensor 2")
    ok &= close(DF.qmf_fuse([f_rgb, f_dep], c), o_fused, "fused logits")

    print("Q2 QMF rank loss and History, three consecutive batches of 32 out of 96 clips")
    n = 96
    h_off, h_our = History_off(n), DF.History(n)
    perm = torch.randperm(n, generator=g)
    for step in range(3):
        idx = perm[step * B:(step + 1) * B]
        conf_o = torch.randn(B, generator=g).to(dev).requires_grad_(True)   # official History puts its tensors on the GPU
        conf_u = conf_o.detach().clone().requires_grad_(True)
        lo = rank_loss_off(conf_o, idx, h_off)
        lu = DF.qmf_rank_loss(conf_u, idx.numpy(), h_our)
        lo.backward(); lu.backward()
        if step == 0:
            first_ok = torch.isnan(lo).item() and lu.item() == 0.0 and conf_o.grad.abs().max().item() == 0.0 \
                and conf_u.grad.abs().max().item() == 0.0
            print(f"  {'ok  ' if first_ok else 'FAIL'} first batch: official loss {lo.item()} (gradient 0), "
                  f"ours {lu.item()} (gradient 0)  [deviation D1]")
            ok &= first_ok
        else:
            ok &= close(lu.detach(), lo.detach(), f"batch {step + 1}: rank loss")
            ok &= close(conf_u.grad, conf_o.grad, f"batch {step + 1}: gradient of the rank loss")
        loss = torch.rand(B, generator=g)
        h_off.correctness_update(idx, loss, conf_o.detach())
        h_our.update(idx.numpy(), loss.numpy())
        ok &= close(h_our.correctness, h_off.correctness, f"batch {step + 1}: History after update")

    # ------------------------------------------------------------------ PDF
    p = ext / "PDF/src/models/latefusion_pdf.py"
    ns = dict(torch=torch, nn=nn, F=F)
    PDFoff, = grab(p, ["MultimodalLateFusionClf_pdf"], ns)
    d = 16
    print("P1 PDF fusion, two sensors ('pdf_train' and 'pdf_test')")
    off = PDFoff.__new__(PDFoff)
    nn.Module.__init__(off)
    off.args = argparse.Namespace(df=True)
    off.txtclf, off.imgclf = Given(), Given()
    our = [DF.ConfidNet(d).double(), DF.ConfidNet(d).double()]
    off.ConfidNet_txt, off.ConfidNet_img = our                             # the same predictor weights on both sides
    f1, f2 = (2 * torch.randn(B, K, generator=g, dtype=torch.float64) for _ in range(2))
    z1, z2 = (torch.randn(B, d, generator=g, dtype=torch.float64) for _ in range(2))
    off.txtclf.out, off.imgclf.out = (f1, z1), (f2, z2)
    o_tr, _, _, o_t1, o_t2 = off(None, None, None, None, "pdf_train")
    o_te, _, _, _, _, o_w1, o_w2 = off(None, None, None, None, "pdf_test")
    tcp = torch.cat([our[0](z1), our[1](z2)], 1)
    ok &= close(tcp, torch.cat([o_t1, o_t2], 1), "predicted true-class probability")
    u_tr, _ = DF.pdf_fuse([f1, f2], tcp, calibrate=False)
    u_te, w = DF.pdf_fuse([f1, f2], tcp, calibrate=True)
    ok &= close(u_tr, o_tr, "fused logits, pdf_train (no calibration)")
    ok &= close(u_te, o_te, "fused logits, pdf_test (calibrated)")
    ok &= close(w, torch.cat([o_w1, o_w2], 1), "fusion weights, pdf_test")

    print("P2 PDF with three sensors: Eqs. 5, 26, 27 evaluated directly")
    f = [2 * torch.randn(B, K, generator=g, dtype=torch.float64) for _ in range(3)]
    t = torch.rand(B, 3, generator=g, dtype=torch.float64) * 0.98 + 0.01
    lp = t.log()
    holo = torch.stack([(lp.sum(1) - lp[:, m]) / (lp.sum(1) + 1e-8) for m in range(3)], 1)
    du = torch.stack([(x.softmax(1) - 1 / K).abs().mean(1) for x in f], 1)
    k = torch.stack([torch.clamp(du[:, m] * 2 / (du.sum(1) - du[:, m]), max=1) for m in range(3)], 1)
    ok &= close(DF.pdf_holo(t), holo, "Holo-Confidence (Eq. 5)")
    ok &= close(DF.pdf_calibration(f), k, "calibration factor k (Eqs. 26-27)")
    ok &= close(DF.pdf_weights(f, t, True), ((t + holo) * k).softmax(1), "weights softmax(Co-Belief x k)")
    two = [f[0], f[1]]
    du2 = du[:, :2]
    k2 = torch.stack([torch.where(du2[:, 0] > du2[:, 1], torch.ones_like(du2[:, 0]), du2[:, 0] / du2[:, 1]),
                      torch.where(du2[:, 0] > du2[:, 1], du2[:, 1] / du2[:, 0], torch.ones_like(du2[:, 0]))], 1)
    ok &= close(DF.pdf_calibration(two), k2, "two sensors: k equals the official rc_t / rc_i rule")

    print("L  model losses on random clips (skeleton + IMU sensors, 8 clips)")
    torch.manual_seed(0)
    batch = dict(skel=torch.randn(8, 40, 20, 3), imu=torch.randn(8, 100, 6), idx=torch.arange(8))
    y = torch.randint(0, K, (8,))
    for method in ("qmf", "pdf"):
        m = DF.DynamicLateFusion(["skel", "imu"], method, n_classes=K)
        m.set_train_size(8)
        for ep in range(2):
            loss = m.loss(batch, y, ep)
            loss.backward()
        grads = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
        out = m(batch)
        fine = torch.isfinite(loss).item() and grads > 0 and torch.allclose(out.exp().sum(1), torch.ones(8))
        print(f"  {'ok  ' if fine else 'FAIL'} {method}: loss {loss.item():.4f}, gradient sum {grads:.3g}, "
              f"output is a log-probability")
        ok &= fine

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
