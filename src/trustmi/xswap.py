"""IoTJ plan (docs/plan_iotj_2026-12-03.md), Part A.3: cross-person substitution (device sharing / impersonation /
pipeline mis-pairing). New module; trustmi.operators is not changed.

  x_swap        the sensor is replaced by ANOTHER person's recording of a DIFFERENT activity
  x_swap_same   the sensor is replaced by ANOTHER person's recording of the SAME activity

Donor people (plan decision D1):
  UTD-MHAD, MMAct   the fold's validation person (never in training; a training person's recording would be one the
                    models have memorised)
  WearGait-PD       another person of the same test fold (about 18 test people per fold)
Rules, as for the same-person swaps of trustmi.operators: same group (UTD-MHAD placement, MMAct scene, WearGait-PD
cohort); padded time series (MMAct watch / phone) resampled to the target clip's valid length, so the padding cannot
give the swap away; padding stays exactly 0. If no donor meets every rule the clip is reported as unavailable; the
rules are never relaxed. Every draw is keyed on (XSEED, operator, clip id): exactly reproducible.
"""
import numpy as np
from trustmi.operators import _resample

XOPS = ("x_swap", "x_swap_same")
XSEED = 0
SELF_POOL = ("d3",)                 # donors come from the test part itself (other test people)


def donor_part(dname):
    """Which part of the fold the donors come from."""
    return "test" if dname in SELF_POOL else "val"


class CrossPersonBank:
    """target, donor: trustmi.operators.OperatorBank objects for the same dataset and sensor (target = the test part;
    donor = the validation part, or the target itself for WearGait-PD). Only these attributes are used:
    x (N, T, C), shape, lens, y, subject, group, gidx, N, T, C."""

    def __init__(self, target, donor):
        if tuple(target.shape[1:]) != tuple(donor.shape[1:]):
            raise RuntimeError(f"target {target.shape} and donor {donor.shape} differ in shape")
        if donor is not target and set(np.unique(donor.subject)) & set(np.unique(target.subject)):
            raise RuntimeError("donor part shares people with the target part")
        self.t, self.d = target, donor

    def donors(self, i, same_label):
        t, d = self.t, self.d
        ok = (d.subject != t.subject[i]) & (d.group == t.group[i])
        ok &= (d.y == t.y[i]) if same_label else (d.y != t.y[i])
        return np.flatnonzero(ok)

    def apply(self, op):
        """Returns (x_new float32 in the target's original shape, available (N,), donor_y (N,), donor_subject (N,)).
        Unavailable rows keep their clean input and are flagged."""
        if op not in XOPS:
            raise ValueError(f"unknown operator {op!r}; choose from {XOPS}")
        t, d = self.t, self.d
        x_new = t.x.copy()
        avail = np.ones(t.N, bool)
        donor_y = np.full(t.N, -1)
        donor_subject = np.full(t.N, None, dtype=object)
        for i in range(t.N):
            cand = self.donors(i, same_label=(op == "x_swap_same"))
            if len(cand) == 0:
                avail[i] = False
                continue
            rng = np.random.default_rng([XSEED, 100 + XOPS.index(op), int(t.gidx[i])])
            j = int(rng.choice(cand))
            out = np.zeros((t.T, t.C))
            out[:t.lens[i]] = _resample(d.x[j, :d.lens[j]], t.lens[i])
            x_new[i] = out
            donor_y[i], donor_subject[i] = int(d.y[j]), d.subject[j]
        return x_new.reshape(t.N, *t.shape[1:]).astype(np.float32), avail, donor_y, donor_subject
