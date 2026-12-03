"""Tests for scripts/iotj_monitor.py (IoTJ amendment 7, item 7). Run: python -m pytest tests/test_monitor.py -q"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import iotj_monitor as M


def slow_online(bag, s, theta):
    """Direct definition, one stream at a time."""
    out = []
    for t in range(len(s)):
        pool = np.r_[bag, s[:t]]
        out.append((np.sum(pool > s[t]) + theta[t] * (np.sum(pool == s[t]) + 1)) / (len(pool) + 1))
    return np.array(out)


def test_online_pvalues_match_definition_with_and_without_ties():
    rng = np.random.default_rng(0)
    for tied in (False, True):
        bag = rng.normal(size=(7, 12))
        S = rng.normal(size=(7, 40))
        if tied:
            bag, S = np.round(bag), np.round(S)                     # many exact ties
        th = 1 - rng.random((7, 40))
        P = M.online_pvalues(bag, S, th)
        for i in range(7):
            assert np.allclose(P[i], slow_online(bag[i], S[i], th[i]), atol=1e-15)
        assert ((P > 0) & (P <= 1)).all()


def test_fixed_pvalues_equal_b1_formula():
    rng = np.random.default_rng(1)
    bag, S = rng.normal(size=(3, 50)), rng.normal(size=(3, 30))
    P = M.fixed_pvalues(bag, S)
    for i in range(3):
        cal = np.sort(bag[i])
        ge = len(cal) - np.searchsorted(cal, S[i], side="left")       # iotj_conformal.pvals
        assert np.array_equal(P[i], (1 + ge) / (len(cal) + 1))


def test_martingale_is_fair_and_alarms_on_small_p():
    P = np.full((1, 200), 0.5)
    f = M.martingale_first(P)
    assert all(v[0] == -1 for v in f.values())                    # p = 0.5 never builds capital to 20
    P = np.full((1, 50), 1e-4)
    f = M.martingale_first(P)
    assert 0 <= f[0.10][0] <= f[0.05][0] < 10                     # tiny p-values alarm within a few clips


def test_median_from_hist():
    h = np.zeros(M.MAXD + 1)
    h[[2, 3, 9]] = [1, 1, 1]
    assert M.median_from_hist(h) == 3.0
    h[0] = 5                                                      # most streams never detected
    assert np.isinf(M.median_from_hist(h))


def test_synthetic_check():
    M.check_synthetic(n_streams=600)


def test_scenarios_of():
    cols = ["clean", "s_swap:imu", "c_swap_same:imu", "x_swap:imu", "x_swap_same:imu", "h_all:jit", "f_drift:L1:imu",
            "f_drift:L1:video", "f_stuck:L3:imu"]
    sc = M.scenarios_of(cols)
    assert set(sc) == {"lie", "cross-person", "f_drift:L1", "f_stuck:L3"}
    assert sc["f_drift:L1"] == {"imu": "f_drift:L1:imu", "video": "f_drift:L1:video"}
