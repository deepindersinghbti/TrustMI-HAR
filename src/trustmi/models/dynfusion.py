"""Dynamic-fusion literature baselines (IoTJ, plan amendment 9), re-implemented from the papers and official code:
  QMF  Zhang et al., "Provable Dynamic Fusion for Low-Quality Multimodal Data", ICML 2023
       reference: github.com/QingyangZhang/QMF @ fe6c4c6 (MIT), RGBD-scene-recognition/models/QMF.py,
       train_QMF_nyud2.py (rank_loss, loss order), utils/crl_utils.py (History)
  PDF  Cao et al., "Predictive Dynamic Fusion", ICML 2024
       reference: github.com/Yinan-Xia/PDF @ 8648674 (Apache-2.0), src/models/latefusion_pdf.py, train_pdf.py;
       more than two sensors: paper Eq. 5 (Holo-Confidence) and Appendix A.5, Eqs. 26-27 (relative calibration)
Numerical equivalence with the official code is checked by scripts/check_dynfusion_equivalence.py.

Each sensor gets the same network as our single-sensor models (FusionTransformer with one modality), exactly as
TMC / ECML in evidential.py. forward() returns the log-softmax of the fused logits, so train.py's accuracy /
macro-F1 / msp code and the stored predictions work unchanged.

Deviations (docs/plan_iotj_amend9_2026-12-03.md, section 2):
  D1  QMF History: the official 0..1 normalisation divides by (max - min), which is 0 before any loss is stored and
      gives NaN on the first batch (the NaN reaches only the logged loss: the ranking loss's gradient is 0 there).
      Here the normalised value is 0 in that case: same gradient, finite logged loss. Equal otherwise.
  D2  Fusion weights, History, ranks and PDF's confidences are computed in float32 (training runs in bf16 autocast
      like every other model). log of PDF's confidence is taken of max(p, 1e-12) so that p = 0 cannot give NaN;
      equal to the official code for every p >= 1e-12.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from trustmi.models.fusion import FusionTransformer


# ================================================================== QMF
def qmf_confidence(logits):
    """c_m = -0.1 x energy = 0.1 x logsumexp(logits), one value per clip (QMF.py)."""
    return 0.1 * torch.logsumexp(logits, dim=1)


def qmf_fuse(logits, confs):
    """Fused logits = sum_m c_m * f_m over the sensors given (any subset: the 'drop' answer leaves one out)."""
    return sum(c[:, None] * f for c, f in zip(confs, logits))


class History:
    """Per training clip: cumulative per-sample cross-entropy of one sensor (crl_utils.History, 'correctness')."""

    def __init__(self, n):
        self.correctness = np.zeros(n)

    def update(self, idx, loss):
        self.correctness[idx] += loss

    def normalize(self, v):
        lo, hi = self.correctness.min(), float(self.correctness.max())
        if hi == lo:                                     # D1: official gives 0/0 = NaN here
            return np.zeros_like(v, dtype=float)
        return (v - lo) / (hi - lo)

    def target_margin(self, idx1, idx2):
        c1, c2 = self.normalize(self.correctness[idx1]), self.normalize(self.correctness[idx2])
        target = (c1 > c2).astype(float) - (c1 < c2).astype(float)
        return target, np.abs(c1 - c2)


def qmf_rank_loss(conf, idx, hist):
    """Margin ranking between each clip and the next one in the batch (train_QMF_nyud2.rank_loss): a clip whose
    sensor has had the larger cumulative loss should get the lower confidence."""
    target, margin = hist.target_margin(idx, np.roll(idx, -1))
    target = torch.as_tensor(target, dtype=torch.float32, device=conf.device)
    margin = torch.as_tensor(margin, dtype=torch.float32, device=conf.device)
    nz = target.clone()
    nz[nz == 0] = 1
    conf2 = torch.roll(conf, -1) + margin / nz
    return F.margin_ranking_loss(conf, conf2, -target, margin=0.0)


# ================================================================== PDF
class ConfidNet(nn.Sequential):
    """Predicts the probability of the true class from a sensor's feature (latefusion_pdf.py: three linear layers,
    no activation between them, sigmoid)."""

    def __init__(self, d):
        super().__init__(nn.Linear(d, 2 * d), nn.Linear(2 * d, d), nn.Linear(d, 1), nn.Sigmoid())


def pdf_holo(tcp):
    """Holo-Confidence (paper Eq. 5): H_m = sum_{j != m} log p_j / sum_i log p_i. tcp: (B, M)."""
    lp = torch.log(tcp.clamp_min(1e-12))                               # D2
    tot = lp.sum(1, keepdim=True)
    return (tot - lp) / (tot + 1e-8)                                   # + 1e-8 as in the official code


def pdf_calibration(logits):
    """k_m = min(1, DU_m (M - 1) / sum_{i != m} DU_i), DU = mean_c |softmax - 1/C| (Eqs. 7, 26, 27).
    With two sensors this is the official code's rc_t / rc_i."""
    du = torch.stack([(f.softmax(1) - 1.0 / f.shape[1]).abs().mean(1) for f in logits], 1)   # (B, M)
    M = du.shape[1]
    rc = du * (M - 1) / (du.sum(1, keepdim=True) - du)
    return torch.clamp(rc, max=1.0)


def pdf_weights(logits, tcp, calibrate):
    """Fusion weights softmax_m(Co-Belief_m [x k_m]); Co-Belief = Mono (tcp) + Holo. tcp: (B, M)."""
    cb = tcp + pdf_holo(tcp)
    if calibrate:
        cb = cb * pdf_calibration(logits)
    return cb.softmax(1)


def pdf_fuse(logits, tcp, calibrate=True):
    w = pdf_weights(logits, tcp, calibrate)
    return sum(w[:, i:i + 1] * f for i, f in enumerate(logits)), w


# ================================================================== the model
class DynamicLateFusion(nn.Module):
    def __init__(self, modalities, method, n_classes, d=128, layers=2, lamb=0.1):
        super().__init__()
        assert method in ("qmf", "pdf")
        self.mods, self.method, self.K, self.lamb = list(modalities), method, n_classes, lamb
        self.views = nn.ModuleDict({m: FusionTransformer([m], n_classes=n_classes, d=d, layers=layers)
                                    for m in self.mods})
        if method == "pdf":
            self.confid = nn.ModuleDict({m: ConfidNet(d) for m in self.mods})
        self.calibrate = True       # PDF: train.py turns this off while choosing the epoch (official train_pdf.py)
        self.hist = None            # QMF: one History per sensor, made by set_train_size()

    def set_train_size(self, n):
        if self.method == "qmf":
            self.hist = {m: History(n) for m in self.mods}

    def parts(self, batch):
        """Each sensor's logits (float32) and, for PDF, the input of its last layer (the pooled feature)."""
        logits, feats = [], []
        for m in self.mods:
            box = {}
            h = self.views[m].head.register_forward_hook(lambda mod, inp, out: box.setdefault("f", inp[0]))
            try:
                logits.append(self.views[m](batch).float())
            finally:
                h.remove()
            feats.append(box["f"])
        return logits, feats

    def tcp_hat(self, feats, detach):
        """PDF's predicted probability of the true class per sensor, float32 (D2). (B, M)."""
        dev = feats[0].device.type
        with torch.autocast(dev, enabled=False):
            return torch.cat([self.confid[m]((f.detach() if detach else f).float())
                              for m, f in zip(self.mods, feats)], 1)

    def fuse_parts(self, logits, feats, calibrate):
        """Fused logits and the per-sensor quantities the scoring script stores."""
        if self.method == "qmf":
            c = [qmf_confidence(f) for f in logits]
            return qmf_fuse(logits, c), dict(conf=torch.stack(c, 1))
        tcp = self.tcp_hat(feats, detach=False)
        out, w = pdf_fuse(logits, tcp, calibrate)
        return out, dict(tcp=tcp, w=w)

    def forward(self, batch):
        logits, feats = self.parts(batch)
        out, _ = self.fuse_parts(logits, feats, self.calibrate)
        return F.log_softmax(out, dim=1)

    def loss(self, batch, y, epoch):
        logits, feats = self.parts(batch)
        clf = sum(F.cross_entropy(f, y) for f in logits)
        if self.method == "qmf":                         # RGB-D variant: confidences not detached in the fusion
            c = [qmf_confidence(f) for f in logits]
            clf = clf + F.cross_entropy(qmf_fuse(logits, c), y)
            idx = batch["idx"].cpu().numpy()
            rank = sum(qmf_rank_loss(ci, idx, self.hist[m]) for m, ci in zip(self.mods, c))
            for m, f in zip(self.mods, logits):         # History updated after the rank loss (that variant's order)
                self.hist[m].update(idx, F.cross_entropy(f.detach(), y, reduction="none").cpu().numpy())
            return clf + self.lamb * rank
        # PDF (train_pdf.py, 'pdf_train'): weights from detached Co-Belief, no calibration during training
        tcp = self.tcp_hat(feats, detach=True)
        w = pdf_weights(logits, tcp.detach(), calibrate=False).detach()
        fused = sum(w[:, i:i + 1] * f for i, f in enumerate(logits))
        clf = clf + F.cross_entropy(fused, y)
        p_true = torch.stack([f.softmax(1).gather(1, y[:, None])[:, 0] for f in logits], 1).detach()
        mae = sum(F.l1_loss(tcp[:, i], p_true[:, i]) for i in range(len(self.mods)))
        return clf + mae
