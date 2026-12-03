"""IoTJ plan (docs/plan_iotj_2026-12-03.md), Part A.4: the adaptive attacker's candidate library. New module;
trustmi.operators is not changed.

For each clip and sensor the attacker holds up to K = 10 candidate recordings that obey exactly the rules of the
stored lie s_swap (same person, same group, DIFFERENT activity; WearGait-PD: never the same labelled segment;
MMAct watch / phone resampled to the target's valid length; padding stays 0). Every candidate is run through the
models (conditions adapt:<sensor>:c<j>); the scorer (scripts/iotj_adapt_score.py) then picks, per clip, the one
the certificate finds least suspicious. Picking happens AFTER the models run, so this module only builds inputs.

  candidate 0      exactly the stored s_swap donor (so c0 reproduces the stored lie bench: a built-in check, and the
                   "random candidate" reference of the plan)
  candidates 1..   drawn without replacement from the remaining allowed donors, keyed on (ASEED, 200, clip id)
Fewer than K allowed donors: the missing candidates are flagged unavailable (never relaxed).
"""
import numpy as np
from trustmi.operators import _resample

K = 10
ASEED = 0


def candidates(bank, i, k=K):
    """Donor rows (in `bank`) of the up to k candidates for clip i. bank: trustmi.operators.OperatorBank."""
    cand = bank.donors(i, same_label=False)
    if len(cand) == 0:
        return []
    j0 = int(bank._rng("s_swap", 0, i).choice(cand))          # the stored s_swap donor, drawn as operators.py does
    rest = np.setdiff1d(cand, [j0])
    rng = np.random.default_rng([ASEED, 200, int(bank.gidx[i])])
    return [j0] + [int(j) for j in rng.permutation(rest)[:k - 1]]


def candidate_inputs(bank, k=K):
    """List of k tuples (x_new float32 in the bank's original shape, available (N,), donor_y (N,)), one per candidate
    slot c0..c{k-1}. Unavailable rows keep their clean input and are flagged."""
    lists = [candidates(bank, i, k) for i in range(bank.N)]
    out = []
    for c in range(k):
        x_new = bank.x.copy()
        avail = np.zeros(bank.N, bool)
        donor_y = np.full(bank.N, -1)
        for i, L in enumerate(lists):
            if len(L) > c:
                j = L[c]
                o = np.zeros((bank.T, bank.C))
                o[:bank.lens[i]] = _resample(bank.x[j, :bank.lens[j]], bank.lens[i])
                x_new[i], avail[i], donor_y[i] = o, True, int(bank.y[j])
        out.append((x_new.reshape(bank.N, *bank.shape[1:]).astype(np.float32), avail, donor_y))
    return out
