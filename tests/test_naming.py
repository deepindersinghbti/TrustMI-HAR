"""Tests for B.2 (docs/plan_iotj_amend3_2026-12-03.md): Holm over sensor pairs and the naming rule.
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_naming.py -q
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import iotj_naming as NM                                                        # noqa: E402

SENS = ["a", "b", "c"]
PRS = [("a", "b"), ("a", "c"), ("b", "c")]


def holm_slow(p, alpha):
    order = np.argsort(p, kind="stable")
    rej = np.zeros(len(p), bool)
    for k, i in enumerate(order):
        if p[i] <= alpha / (len(p) - k):
            rej[i] = True
        else:
            break
    return rej


def test_holm_matches_textbook():
    r = np.random.default_rng(0)
    P = r.uniform(0, 0.2, size=(2000, 3))
    for alpha in (0.05, 0.10, 0.20):
        R = NM.holm(P, alpha)
        for i in range(len(P)):
            assert np.array_equal(R[i], holm_slow(P[i], alpha))


def test_naming_rule_cases():
    R = np.array([[1, 1, 0],      # pairs ab, ac rejected, bc not -> a
                  [1, 0, 1],      # ab, bc -> b
                  [0, 1, 1],      # ac, bc -> c
                  [1, 1, 1],      # all three -> nobody
                  [1, 0, 0],      # one pair -> nobody
                  [0, 0, 0]], bool)
    assert list(NM.name_from(R, PRS, SENS)) == ["a", "b", "c", "", "", ""]
    for row in R:
        assert NM.name_from(row[None], PRS, SENS)[0] == NM.name_direct(row, PRS, SENS)


def test_honest_blame_bounded_by_alpha():
    """Sensor a substituted: pairs ab, ac carry a signal; bc is honest (uniform p). Blaming b or c needs bc rejected."""
    r = np.random.default_rng(1)
    n = 200_000
    for alpha in (0.05, 0.10, 0.20):
        for strength in (0.0, 0.5, 1.0):               # from no signal to a strong one
            sig = r.uniform(size=(n, 2)) ** (1 + 20 * strength)
            P = np.column_stack([sig[:, 0], sig[:, 1], r.uniform(size=n)])
            named = NM.name_from(NM.holm(P, alpha), PRS, SENS)
            blame = np.mean((named == "b") | (named == "c"))
            assert blame <= alpha + 0.003, (alpha, strength, blame)


def test_all_null_naming_rate_bounded():
    r = np.random.default_rng(2)
    P = r.uniform(size=(200_000, 3))
    for alpha in (0.05, 0.10, 0.20):
        named = NM.name_from(NM.holm(P, alpha), PRS, SENS)
        assert np.mean(named != "") <= alpha


def test_unadjusted_rule_blame_and_clean_bounded():
    """Amendment 4 (post hoc): each pair at level alpha. Honest blame and clean naming stay <= alpha."""
    r = np.random.default_rng(3)
    n = 200_000
    old = NM.RULE
    NM.RULE = "unadjusted"
    try:
        for alpha in (0.05, 0.10, 0.20):
            for strength in (0.0, 0.5, 1.0):
                sig = r.uniform(size=(n, 2)) ** (1 + 20 * strength)
                P = np.column_stack([sig[:, 0], sig[:, 1], r.uniform(size=n)])
                named = NM.name_from(NM.reject(P, alpha), PRS, SENS)
                assert np.mean((named == "b") | (named == "c")) <= alpha + 0.003
            clean = NM.name_from(NM.reject(r.uniform(size=(n, 3)), alpha), PRS, SENS)
            assert np.mean(clean != "") <= alpha
            assert np.array_equal(NM.reject(np.array([[0.01, 0.5, alpha]]), alpha), [[True, False, True]])
    finally:
        NM.RULE = old
