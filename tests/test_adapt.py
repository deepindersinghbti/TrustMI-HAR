"""Tests for the adaptive attacker's candidate library (docs/plan_iotj_2026-12-03.md, Part A.4 and Checks 3).
Synthetic tests need nothing; the real-data test needs the built datasets and is skipped without them.
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_adapt.py -q
"""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from trustmi.operators import OperatorBank, _resample                          # noqa: E402
from trustmi import adaptive as AD                                             # noqa: E402

T, C = 12, 3


class Stub:
    """Has the attributes OperatorBank's donor rule and random draw use, and borrows those two methods unchanged."""
    donors = OperatorBank.donors
    _rng = OperatorBank._rng
    _swap = OperatorBank._swap

    def __init__(self, seed=0, n=80, segments=False):
        r = np.random.default_rng(seed)
        self.N, self.T, self.C, self.seed = n, T, C, 0
        self.x = r.normal(size=(n, T, C)) + 3.0
        self.lens = r.integers(5, T + 1, n)
        for i, L in enumerate(self.lens):
            self.x[i, L:] = 0.0
        self.shape = self.x.shape
        self.y = r.integers(0, 6, n)
        self.subject = r.choice([1, 2], n)
        self.group = r.choice(["a", "b"], n)
        self.gidx = np.arange(n) * 5 + 11
        self.segment = r.integers(0, 20, n) if segments else None


def test_c0_is_the_stored_swap_and_candidates_obey_the_rules():
    b = Stub(segments=True)
    inputs = AD.candidate_inputs(b)
    assert len(inputs) == AD.K
    for i in range(b.N):                                         # c0 == OperatorBank._swap (the stored s_swap)
        out, info = b._swap(i, "s_swap", same_label=False)
        x0, a0, d0 = inputs[0][0][i], inputs[0][1][i], inputs[0][2][i]
        if out is None:
            assert not a0
        else:
            assert a0 and np.array_equal(x0, out.astype(np.float32)) and d0 == info["donor_y"]
    for i in range(b.N):
        L = AD.candidates(b, i)
        allowed = set(b.donors(i, same_label=False).tolist())
        assert len(L) == len(set(L)) <= AD.K                      # distinct, at most K
        assert set(L) <= allowed                                  # same person, group, other activity, other segment
        assert len(L) == min(AD.K, len(allowed))                  # as many as allowed, never relaxed
        for c in range(AD.K):
            xn, av, dy = (v[i] for v in inputs[c])
            assert av == (c < len(L))
            if av:
                j = L[c]
                exp = np.zeros((T, C)); exp[:b.lens[i]] = _resample(b.x[j, :b.lens[j]], b.lens[i])
                assert np.array_equal(xn, exp.astype(np.float32)) and dy == b.y[j] and dy != b.y[i]
                assert (xn[b.lens[i]:] == 0).all()                # padding stays 0
            else:
                assert np.array_equal(xn, b.x[i].astype(np.float32))


def test_deterministic():
    a, b = AD.candidate_inputs(Stub(3)), AD.candidate_inputs(Stub(3))
    assert all(np.array_equal(u, v) for p, q in zip(a, b) for u, v in zip(p, q))


# ---------------------------------------------------------------- real data, fold 0
def _have(dname):
    p = {"d1v2": "data/processed/utd_mhad_v1.npz", "d2v": "data/processed/mmact_sensor_v1.npz",
         "d3": "data/processed/weargait_v1.npz"}[dname]
    return (ROOT / p).exists()


@pytest.mark.parametrize("dname", ["d1v2", "d2v", "d3"])
def test_real_fold0_c0_equals_stored_lie_inputs(dname):
    if not _have(dname):
        pytest.skip(f"{dname} data not built")
    import cert_conditions as CC
    from cert_signals import CFG
    from eval_operators import dataset_cls
    C_ = CFG[dname]
    attack = C_.get("attack", C_["sensors"])
    DS = dataset_cls(dname)
    tr, te = DS(0, "train"), DS(0, "test")
    lie, g1 = CC.build_conditions(dname, te, tr, 0, attack, C_["sensors"])      # the stored lie bench's inputs
    ad, g2 = CC.build_adapt_conditions(dname, te, tr, 0, attack)
    assert np.array_equal(g1, g2)
    assert set(ad) == {"clean"} | {f"adapt:{s}:c{c}" for s in attack for c in range(AD.K)}
    for s in attack:
        r1, d1, a1, _ = lie[f"s_swap:{s}"]
        r2, d2, a2, att = ad[f"adapt:{s}:c0"]
        assert np.array_equal(r1[s], r2[s]) and np.array_equal(d1, d2) and np.array_equal(a1, a2) and att == s
        n_av = [ad[f"adapt:{s}:c{c}"][2].mean() for c in range(AD.K)]
        assert all(n_av[c] >= n_av[c + 1] for c in range(AD.K - 1))          # later slots never fuller
        print(f"{dname} {s}: share of clips with candidate c0..c9: " + " ".join(f"{v:.2f}" for v in n_av))
