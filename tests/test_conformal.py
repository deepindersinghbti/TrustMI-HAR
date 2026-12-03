"""Tests for the B.1 conformal alarm (docs/plan_iotj_2026-12-03.md Checks 3; amendment 1).
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_conformal.py -q
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import iotj_conformal as CF                                                     # noqa: E402


def test_pvalues_range_and_formula():
    cal = np.sort(np.arange(100.0))
    p = CF.pvals(cal, np.array([-1.0, 50.0, 95.0, 96.0, 99.0, 1e9]))
    assert ((p > 0) & (p <= 1)).all()
    assert np.allclose(p, [101 / 101, 51 / 101, 6 / 101, 5 / 101, 2 / 101, 1 / 101])


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
def test_false_alarms_match_alpha_on_exchangeable_data(alpha):
    r = np.random.default_rng(0)
    fa = []
    for _ in range(400):                        # many calibration / test draws from the same distribution
        cal, test = np.sort(r.normal(size=200)), r.normal(size=200)
        fa.append(np.mean(CF.pvals(cal, test) <= alpha))
    assert abs(np.mean(fa) - alpha) < 0.01   # guarantee: <= alpha, and close to it for continuous scores


def _clean(n_people=3, clips_per=80, seeds=(0, 1)):
    rows = [dict(subject=f"P{p}", clip=1000 * p + c, seed=s, condition="clean")
            for p in range(n_people) for c in range(clips_per) for s in seeds]
    return pd.DataFrame(rows)


def test_enrollment_size_deterministic_and_disjoint():
    tc = _clean(clips_per=80)
    e1, e2 = CF.enrollment(tc), CF.enrollment(tc)
    assert e1 == e2
    for p, s in e1.items():
        assert len(s) == min(CF.N_ENROLL, 80 // 2)
        assert s <= set(tc[tc.subject == p]["clip"])
    small = CF.enrollment(_clean(n_people=1, clips_per=30))
    assert len(small["P0"]) == 15                                  # half when fewer than 100 clips


def test_calib_enroll_and_matched():
    r = np.random.default_rng(1)
    tc = _clean(n_people=2, clips_per=120, seeds=(0,))
    D = r.normal(size=len(tc))
    va = _clean(n_people=1, clips_per=150, seeds=(0,)).assign(subject="V")
    Dv = r.normal(size=len(va))
    cal = CF.Calib(va, tc, Dv, D, CF.enrollment(tc))
    ein = cal.in_enroll(tc)
    assert ein.sum() == 2 * CF.N_ENROLL
    pe = cal.p_enroll(tc, D)
    assert np.isfinite(pe).all() and ((pe > 0) & (pe <= 1)).all()
    for (s, per), c in cal.enr.items():                           # calibration = exactly the enrolled clips
        k = (tc.subject == per).to_numpy() & ein
        assert np.array_equal(np.sort(D[k]), c)
    al = cal.matched(tc, D)
    assert abs(al.mean() - 0.05) < 0.01                          # matched: 5% of the clean clips by construction
    pv = cal.p_val(tc, D)
    assert ((pv > 0) & (pv <= 1)).all()
